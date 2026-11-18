# === IMPORTS ===
"""Federated client for the tabular churn task (PyTorch + SDV TVAE).

--mode fedavg : train on the local shard only.
--mode gen    : local shard + random TVAE rows every round ("DataGen without feedback"), 10 % of the local size.
--mode ours   : local shard only while the server sends no feedback (the model is still improving); in a round
                that carries feedback: sample the generator in the feedback's label ratio, keep for every feedback
                row the generated rows of the same label most cosine-similar on its SHAP-kept features, and train
                on the local shard + those rows (50 % of the local size). The feedback rows are never trained on.

The default --gen-ratio of each mode is the one with the best server validation accuracy in a 10-100 % sweep.

Each round trains on the local shard plus that round's extra rows; extra rows do not pile up across rounds.

--gen-labels cond : sample the generator by label (gen: the local minority label, ours: the feedback labels).
--select topk     : every feedback row gets an equal quota of its most similar generated rows instead of the
                    first rows that pass the filter.

    python client_tabular.py --client-id client1 --train-csv dataset/client/train1.csv --mode ours
"""
import argparse
import json
import logging
import os
import pickle
import warnings
from datetime import datetime

# SDV's TVAE starts one joblib worker per CPU core; several clients on one machine then run out of RAM.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import flwr as fl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sdv.metadata import SingleTableMetadata
from sdv.single_table import TVAESynthesizer
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="FL client (tabular)")
parser.add_argument("--client-id", required=True)
parser.add_argument("--train-csv", required=True)
parser.add_argument("--mode", choices=["fedavg", "gen", "ours"], default="ours")
parser.add_argument("--address", default="127.0.0.1:9000")
parser.add_argument("--log-dir", default="logs/exp")
parser.add_argument("--gen-model", default="models/tvae_gen.pkl")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--restored", action="store_true",
                    help="Also train on the feedback rows with their masked features restored by the generator "
                         "(off by default: feedback only steers which generated rows are kept)")
parser.add_argument("--filter", choices=["orig", "masked", "masked_real"], default="masked",
                    help="orig = original cosine filter against the TVAE-restored rows (all columns); "
                         "masked = cosine on the SHAP-kept real features only, same label required; "
                         "masked_real = masked + keep only rows as close to the real local data as real rows are")
parser.add_argument("--gen-labels", choices=["random", "cond"], default="cond",
                    help="random = sample the generator unconditionally (original); cond = sample by label: "
                         "gen mode draws the local minority label, ours mode draws the feedback labels")
parser.add_argument("--select", choices=["first", "topk"], default="topk",
                    help="first = keep the first rows that pass the filter (original); topk = give every feedback row "
                         "an equal quota of its most similar generated rows")
parser.add_argument("--gen-ratio", type=float, default=None,
                    help="Synthetic rows added per round = ratio x local size (default: 0.5 for ours, 0.1 for gen)")
args = parser.parse_args()
if args.gen_ratio is None:
    args.gen_ratio = 0.5 if args.mode == "ours" else 0.1
if args.select == "topk" and args.filter == "orig":
    parser.error("--select topk compares kept features only; use --filter masked or masked_real")

# === CONFIGURATION ===
CONFIG = {
    "client_id": args.client_id,
    "mode": args.mode,
    "server_address": args.address,
    "train_csv_path": args.train_csv,
    "gen_model_path": args.gen_model,
    "epoch": args.epochs,  # Number of local training epochs per round
    "batch_size": 32,
    "gen_multiplier": 3.0,  # Candidates per generation attempt = multiplier x local size
    "cosine_sim_threshold": 0.9,
    "gen_multiplier_fixed": args.gen_ratio,  # Synthetic rows per round = ratio x local size
    "max_gen_attempts": 10,
    "filter": args.filter,
    "use_restored": args.restored,
    "gen_labels": args.gen_labels,
    "select": args.select,
}
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(2)

log_dir = os.path.join(args.log_dir, "clients", args.client_id)
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(filename=os.path.join(log_dir, f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"),
                    level=logging.INFO, format="%(asctime)s | %(message)s")
logging.getLogger("SingleTableSynthesizer").propagate = False
logging.info(f"CONFIG: {CONFIG}")

# === LOAD LOCAL TRAINING DATA ===
df = pd.read_csv(CONFIG["train_csv_path"])
X = df.drop(columns=["Exited"])


# === MODEL DEFINITION ===
class SimpleNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)


def load_generator(path):
    """tvae_gen.pkl was pickled with numpy >= 2; patch numpy's RNG reconstructors so numpy 1.x can read it."""
    import numpy.random as npr
    import numpy.random._pickle as np_pickle
    from numpy.random import BitGenerator, Generator, RandomState

    def _setstate(self, state):
        self.state = state[0] if isinstance(state, tuple) else state

    def _bit_generator(bit_generator=None, **kwargs):
        if isinstance(bit_generator, BitGenerator):
            return bit_generator
        base = bit_generator if isinstance(bit_generator, type) else getattr(
            npr, bit_generator if isinstance(bit_generator, str) else "MT19937")
        return type(base.__name__, (base,), {"__setstate__": _setstate})()

    saved = (np_pickle.__bit_generator_ctor, np_pickle.__randomstate_ctor, np_pickle.__generator_ctor)
    np_pickle.__bit_generator_ctor = _bit_generator
    np_pickle.__randomstate_ctor = lambda bg=None, *a, **kw: RandomState(_bit_generator(bg))
    np_pickle.__generator_ctor = lambda bg=None, *a, **kw: Generator(_bit_generator(bg))
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    finally:
        np_pickle.__bit_generator_ctor, np_pickle.__randomstate_ctor, np_pickle.__generator_ctor = saved


# === GENERATORS (only the modes that use them) ===
tvae_gen = load_generator(CONFIG["gen_model_path"]) if args.mode in ("gen", "ours") else None
tvae_restore = None
NEEDS_RESTORE = args.mode == "ours" and (args.restored or args.filter == "orig")
if NEEDS_RESTORE:  # the restored rows are only used for training or by the original filter
    metadata_restore = SingleTableMetadata()
    metadata_restore.detect_from_dataframe(df)
    tvae_restore = TVAESynthesizer(metadata_restore)
    tvae_restore.fit(df)  # Restores the features the server masked out


# === COSINE SIMILARITY FILTERING FUNCTION (unchanged) ===
def match_by_masked_features(gen_df, fb_df, cosine_threshold):
    matched_rows = []
    for _, row in fb_df.iterrows():
        mask = ~row.isna()
        if mask.sum() == 0:
            continue
        fb_vec = row[mask].values.reshape(1, -1)
        gen_filtered = gen_df[mask.index[mask]]
        sims = cosine_similarity(gen_filtered.values, fb_vec)[:, 0]
        matched_rows.extend(gen_df[sims >= cosine_threshold].to_dict(orient="records"))
    return pd.DataFrame(matched_rows)


FEATURES = [c for c in df.columns if c != "Exited"]


def match_kept_features(gen_df, fb_df, cosine_threshold):
    """Cosine similarity on each feedback row's kept (non-NaN, real) features only, and the generated row must
    carry the same label as the feedback row. Masked values never take part in the comparison."""
    matched = []
    for _, row in fb_df.iterrows():
        feats = row[FEATURES]
        kept = feats.notna()
        if kept.sum() == 0:
            continue
        cand = gen_df[gen_df["Exited"].astype(int) == int(row["Exited"])]
        if cand.empty:
            continue
        sims = cosine_similarity(cand[feats.index[kept]].values, feats[kept].values.reshape(1, -1))[:, 0]
        matched.append(cand[sims >= cosine_threshold])
    return pd.concat(matched) if matched else gen_df.iloc[:0]


if args.filter == "masked_real":
    from sklearn.neighbors import NearestNeighbors
    # How far a real row typically is from its nearest other real row; generated rows farther than that from
    # every real row are implausible, rows at distance ~0 are copies of a real row.
    _real_nn = NearestNeighbors(n_neighbors=2).fit(df[FEATURES].values)
    REAL_NN_MAX = float(np.quantile(_real_nn.kneighbors(df[FEATURES].values)[0][:, 1], 0.95))
    logging.info(f"masked_real: plausibility radius {REAL_NN_MAX:.3f}")


def keep_realistic(gen_df):
    dist = _real_nn.kneighbors(gen_df[FEATURES].values, n_neighbors=1)[0][:, 0]
    return gen_df[(dist <= REAL_NN_MAX) & (dist > 1e-6)]


def sample_generator(n_by_label):
    """Unconditional sample of sum(n) rows, or (--gen-labels cond) exactly n rows of each label."""
    total = int(sum(n_by_label.values()))
    if CONFIG["gen_labels"] == "random":
        return tvae_gen.sample(total)
    from sdv.sampling import Condition
    conditions = [Condition({"Exited": int(y)}, num_rows=int(n)) for y, n in n_by_label.items() if n > 0]
    out = tvae_gen.sample_from_conditions(conditions)
    return out.sample(frac=1, random_state=np.random.randint(1 << 31)).reset_index(drop=True)


def select_topk(pool, fb_df, required, threshold):
    """Round-robin over feedback rows: each takes its next most cosine-similar, same-label, not yet taken generated
    row (similarity on the row's kept features only, at least `threshold`) until `required` rows are picked, so
    every feedback row gets an equal share."""
    Xp, yp = pool[FEATURES].values.astype(float), pool["Exited"].astype(int).values
    ranked = []
    for _, row in fb_df.iterrows():
        kept = np.flatnonzero(row[FEATURES].notna().values)
        cand = np.flatnonzero(yp == int(row["Exited"]))
        if not len(kept) or not len(cand):
            continue
        fb_vec = row[FEATURES].values[kept].astype(float).reshape(1, -1)
        sims = cosine_similarity(Xp[np.ix_(cand, kept)], fb_vec)[:, 0]
        order = np.argsort(-sims)[:required]
        ranked.append(list(cand[order[sims[order] >= threshold]]))
    used, picks = np.zeros(len(pool), bool), []
    pos = [0] * len(ranked)
    while len(picks) < required:
        progress = False
        for i, lst in enumerate(ranked):
            while pos[i] < len(lst) and used[lst[pos[i]]]:
                pos[i] += 1
            if pos[i] < len(lst):
                used[lst[pos[i]]] = True
                picks.append(lst[pos[i]])
                progress = True
                if len(picks) >= required:
                    break
        if not progress:
            break
    return pool.iloc[picks]


def feedback_rows(shap_feedback):
    """Original algorithm: restore masked features, then generate-and-filter until enough rows match."""
    fb_df = pd.DataFrame([{**x["features"], "Exited": x["label"]} for x in shap_feedback])
    restored_df = fb_df.copy()
    if NEEDS_RESTORE:
        for col in restored_df.columns:
            if restored_df[col].isna().sum() > 0:
                restored_df[col] = restored_df[col].fillna(tvae_restore.sample(len(restored_df))[col])

    required = int(CONFIG["gen_multiplier_fixed"] * len(df))
    n_batch = int(CONFIG["gen_multiplier"] * len(df))
    label_share = fb_df["Exited"].astype(int).value_counts(normalize=True)
    batch_by_label = {y: round(n_batch * p) for y, p in label_share.items()}
    total_selected, pool = pd.DataFrame(), pd.DataFrame()
    n_candidates = 0
    for attempt in range(CONFIG["max_gen_attempts"]):
        gen_batch = sample_generator(batch_by_label)
        n_candidates += len(gen_batch)
        if CONFIG["select"] == "topk":
            if CONFIG["filter"] == "masked_real":
                gen_batch = keep_realistic(gen_batch)
            pool = pd.concat([pool, gen_batch]).drop_duplicates().reset_index(drop=True)
            total_selected = select_topk(pool, fb_df, required, CONFIG["cosine_sim_threshold"])
        else:
            if CONFIG["filter"] == "orig":
                filtered = match_by_masked_features(gen_batch, restored_df, CONFIG["cosine_sim_threshold"])
            else:
                filtered = match_kept_features(gen_batch, fb_df, CONFIG["cosine_sim_threshold"])
                if CONFIG["filter"] == "masked_real" and len(filtered):
                    filtered = keep_realistic(filtered)
            total_selected = pd.concat([total_selected, filtered]).drop_duplicates().reset_index(drop=True)
        if len(total_selected) >= required:
            break
    selected = total_selected.head(required)
    logging.info(f"Feedback {len(fb_df)} rows -> restored {len(restored_df)} | synthetic {len(selected)} "
                 f"(required {required}, labels {selected['Exited'].astype(int).value_counts().to_dict() if len(selected) else {}}) "
                 f"| filter {CONFIG['filter']}/{CONFIG['select']}: {len(total_selected)} passed of {n_candidates} candidates")
    return restored_df, selected


# === FLOWER CLIENT DEFINITION ===
class FLClient(fl.client.NumPyClient):
    def __init__(self, model):
        self.model = model

    def get_parameters(self, config):
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), parameters):
            state_dict[k] = torch.tensor(v)
        self.model.load_state_dict(state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        shap_feedback = json.loads(config.get("feedback", "[]"))
        parts, n_restored, n_synthetic = [df], 0, 0

        if args.mode == "ours" and shap_feedback:
            restored_df, selected = feedback_rows(shap_feedback)
            parts += ([restored_df] if CONFIG["use_restored"] else []) + [selected]
            n_restored, n_synthetic = (len(restored_df) if CONFIG["use_restored"] else 0), len(selected)
        elif args.mode == "gen":
            n_gen = int(CONFIG["gen_multiplier_fixed"] * len(df))
            minority = int(df["Exited"].value_counts().idxmin())
            gen_fixed = sample_generator({minority: n_gen} if CONFIG["gen_labels"] == "cond" else {0: n_gen})
            parts.append(gen_fixed)
            n_synthetic = len(gen_fixed)

        train_data = pd.concat(parts, ignore_index=True)
        logging.info(f"Round {config.get('server_round')}: feedback={bool(shap_feedback)} | Original={len(df)} "
                     f"| Restored={n_restored} | Synthetic={n_synthetic} | Total={len(train_data)}")

        X_tensor = torch.tensor(train_data.drop(columns=["Exited"]).values, dtype=torch.float32)
        y_tensor = torch.tensor(train_data["Exited"].values, dtype=torch.float32).unsqueeze(1)
        train_loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=CONFIG["batch_size"], shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.BCEWithLogitsLoss()
        for epoch in range(CONFIG["epoch"]):
            self.model.train()
            total_loss = 0.0
            for bx, by in train_loader:
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * bx.size(0)
            if epoch == 0 or epoch == CONFIG["epoch"] - 1:
                logging.info(f"Epoch {epoch + 1} / {CONFIG['epoch']} - Loss: {total_loss / len(train_loader.dataset):.4f}")

        return self.get_parameters(config), len(X_tensor), {
            "client_id": args.client_id, "used_feedback": int(bool(shap_feedback)),
            "n_restored": n_restored, "n_synthetic": n_synthetic}

    def evaluate(self, parameters, config):
        return 0.0, len(df), {}  # evaluation is done centrally by the server


# === MAIN ===
if __name__ == "__main__":
    client = FLClient(SimpleNN(X.shape[1]))
    fl.client.start_numpy_client(server_address=CONFIG["server_address"], client=client)
