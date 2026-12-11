"""Federated client for the tabular churn task (PyTorch + SDV TVAE).

--mode fedavg : train on the local shard only.
--mode gen    : local shard + TVAE rows of the local minority label every round ("DataGen without feedback"),
                10 % of the local size.
--mode ours   : Algorithm 2 of the paper. Local shard only while the server sends no feedback; in a round that
                carries feedback, generate N = --gen-ratio x local size rows from it and train on local + generated.
                For each feedback element (x_bar: the top-k feature values, p: their columns, y: the label), taken in
                turn until N rows exist:
                  1. noisy input x_hat: the generator decodes Gaussian noise for label y (TVAE samples of label y);
                     among them the one closest to x_bar on the columns p, i.e. the generator output conditioned on
                     the injected features;
                  2. x_bar is written into x_hat at its columns p;
                  3. the row, labelled y, is added to the generated data.
                SDV's fitted TVAE keeps only its decoder, so x_hat cannot be re-encoded after the overwrite; drawing
                the closest decoded sample first and then overwriting is the equivalent the library allows.
                The feedback rows themselves are never trained on.

Each round trains on the local shard plus that round's generated rows; generated rows do not pile up across rounds.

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
parser.add_argument("--gen-ratio", type=float, default=None,
                    help="Generated rows per round = ratio x local size (default: 1.0 for ours, 0.1 for gen)")
args = parser.parse_args()
if args.gen_ratio is None:
    args.gen_ratio = 1.0 if args.mode == "ours" else 0.1

# === CONFIGURATION ===
CONFIG = {
    "client_id": args.client_id,
    "mode": args.mode,
    "server_address": args.address,
    "train_csv_path": args.train_csv,
    "gen_model_path": args.gen_model,
    "epoch": args.epochs,  # Number of local training epochs per round
    "batch_size": 32,
    "gen_ratio": args.gen_ratio,       # Generated rows per round = ratio x local size
    "candidates_per_row": 3,           # decoded samples drawn per generated row (ours)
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
FEATURES = [c for c in df.columns if c != "Exited"]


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


tvae_gen = load_generator(CONFIG["gen_model_path"]) if args.mode in ("gen", "ours") else None


def sample_by_label(n_by_label):
    """Exactly n rows of each label from the generator."""
    from sdv.sampling import Condition
    conditions = [Condition({"Exited": int(y)}, num_rows=int(n)) for y, n in n_by_label.items() if n > 0]
    out = tvae_gen.sample_from_conditions(conditions)
    return out.sample(frac=1, random_state=np.random.randint(1 << 31)).reset_index(drop=True)


# === ALGORITHM 2: data generation from feedback ===
def generate_from_feedback(feedback):
    n_target = int(CONFIG["gen_ratio"] * len(df))
    fb = [(np.array([e["features"][f] for f in FEATURES], dtype=float), int(e["label"])) for e in feedback]
    order = [fb[i % len(fb)] for i in range(n_target)]                     # feedback elements in turn
    need = pd.Series([y for _, y in order]).value_counts().to_dict()
    pool = sample_by_label({y: n * CONFIG["candidates_per_row"] for y, n in need.items()})
    Xp, yp = pool[FEATURES].values.astype(float), pool["Exited"].astype(int).values
    used = np.zeros(len(pool), bool)

    rows = []
    for x_bar, y in order:
        p = np.flatnonzero(~np.isnan(x_bar))                               # positions of the top-k features
        cand = np.flatnonzero((yp == y) & ~used)
        if not len(cand):
            continue
        best = cand[np.argmin(((Xp[np.ix_(cand, p)] - x_bar[p]) ** 2).sum(axis=1))]
        used[best] = True
        x_hat = Xp[best].copy()
        x_hat[p] = x_bar[p]                                                # overwrite x_bar into x_hat at p
        rows.append(np.append(x_hat, y))
    gen = pd.DataFrame(rows, columns=FEATURES + ["Exited"])
    gen["Exited"] = gen["Exited"].astype(int)
    logging.info(f"Feedback {len(fb)} elements -> generated {len(gen)} rows (target {n_target}, "
                 f"labels {gen['Exited'].value_counts().to_dict()})")
    return gen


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
        feedback = json.loads(config.get("feedback", "[]"))
        parts = [df]

        if args.mode == "ours" and feedback:
            parts.append(generate_from_feedback(feedback))
        elif args.mode == "gen":
            minority = int(df["Exited"].value_counts().idxmin())
            parts.append(sample_by_label({minority: int(CONFIG["gen_ratio"] * len(df))}))
        n_generated = sum(len(p) for p in parts[1:])

        train_data = pd.concat(parts, ignore_index=True)
        logging.info(f"Round {config.get('server_round')}: feedback={bool(feedback)} | Original={len(df)} "
                     f"| Generated={n_generated} | Total={len(train_data)}")

        X_tensor = torch.tensor(train_data[FEATURES].values, dtype=torch.float32)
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
            "client_id": args.client_id, "used_feedback": int(bool(feedback)), "n_generated": n_generated,
            # rows this client generates from feedback (N); the server sends it that many feedback samples (m = N)
            "n_feedback": int(CONFIG["gen_ratio"] * len(df)) if args.mode == "ours" else 0}

    def evaluate(self, parameters, config):
        return 0.0, len(df), {}  # evaluation is done centrally by the server


# === MAIN ===
if __name__ == "__main__":
    client = FLClient(SimpleNN(len(FEATURES)))
    fl.client.start_numpy_client(server_address=CONFIG["server_address"], client=client)
