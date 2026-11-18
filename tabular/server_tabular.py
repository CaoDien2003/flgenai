# === IMPORT LIBRARIES ===
"""Federated server for the tabular churn task (Flower + SHAP feedback).

Flow: rounds 1-2 are plain FedAvg. From round 3 the server checks every round whether the global model is still
improving on the server *validation* split. While it improves, nothing changes. Once the best accuracy of the last
`plateau_window` rounds no longer beats the best accuracy before them by `plateau_delta`, the server builds SHAP
feedback for each client and sends it with the next round (mode "ours" only). If the model starts improving again,
feedback stops until the next plateau.

test_server.csv is split (stratified, by --seed) into a validation half, used for plateau detection and feedback, and
a test half that is only reported.

Every round the decision threshold that maximizes F1 on the validation half is also picked and applied to the test
half (columns test_tuned_*), the same way for every mode, so imbalance handling is not mistaken for a gain.

Privacy: clients never receive server rows. The only server information that leaves the server is the feedback:
rows of the VALIDATION half with only the SHAP key features kept (the rest NaN) plus their label. The test half is
never used for any decision and never sent.

    python server_tabular.py --mode ours --seed 1 --address 127.0.0.1:9000 --log-dir logs/ours_s1
"""
import argparse
import json
import os
import time
import zlib
from collections import Counter

import flwr as fl
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

parser = argparse.ArgumentParser(description="FL server (tabular)")
parser.add_argument("--mode", choices=["fedavg", "gen", "ours"], default="ours",
                    help="ours = build SHAP feedback on plateau; fedavg/gen never send feedback")
parser.add_argument("--address", default="127.0.0.1:9000")
parser.add_argument("--test-csv", default="dataset/server/test_server.csv")
parser.add_argument("--log-dir", default="logs/exp")
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--plateau-delta", type=float, default=0.01)
parser.add_argument("--feedback", choices=["majority", "fixable", "stratified", "weakregion"], default="stratified",
                    help="majority = original rule (errors of the majority error class only); fixable = errors of "
                         "both classes whose nearest validation neighbours mostly share their true label; "
                         "stratified = max_feedback_per_client random validation rows in the validation label ratio; "
                         "weakregion = more rows from the validation regions where this client's model errs most, "
                         "drawn at random inside each region (right and wrong rows, the region's own label ratio)")
parser.add_argument("--keep-constant", action="store_true",
                    help="Always send the features that are constant over the whole server set (e.g. the server's "
                         "country). SHAP against a background of server rows gives them zero attribution, so they "
                         "are otherwise always masked and the client never learns which domain the feedback is from")
parser.add_argument("--group-csv", default=None,
                    help="CSV row-aligned with --test-csv, one column 'group'; test accuracy / F1 are also logged per "
                         "group (test_grp_<group>_accuracy, ...), e.g. the kind of customer no client holds")
args = parser.parse_args()

# === SERVER CONFIGURATION ===
CONFIG = {
    "server_address": args.address,
    "test_csv_path": args.test_csv,
    "target_column": "Exited",
    "max_feedback_per_client": 1000,
    "num_rounds": args.rounds,
    "min_clients": 5,
    "server_log_dir": args.log_dir,
    "plateau_window": 3,
    "plateau_delta": args.plateau_delta,
    "feedback": args.feedback,
    "fixable_k": 10,           # neighbours checked per error (fixable feedback)
    "fixable_min_agree": 0.5,  # share of neighbours that must carry the error's true label
    "min_feedback_round": 3,
    "shap_threshold": 0.05,
    "top_k_features": 10,
    "mode": args.mode,
    "seed": args.seed,
    "keep_constant": args.keep_constant,
}
CONFIG["server_feedback_dir"] = os.path.join(CONFIG["server_log_dir"], "feedback_logs")
os.makedirs(CONFIG["server_feedback_dir"], exist_ok=True)
torch.manual_seed(args.seed)

server_log = []
val_history = []          # one validation accuracy per round (round 0 = initial weights)
feedback_storage = {}
time_log = []

# === DATA: server validation (feedback + plateau) and held-out test (report only) ===
print("[SERVER] Loading test_server and splitting it into validation / test...")
T = CONFIG["target_column"]
full_df = pd.read_csv(CONFIG["test_csv_path"])
test_df, val_df = train_test_split(full_df, test_size=0.5, stratify=full_df[T], random_state=args.seed)
feature_names = full_df.drop(columns=[T]).columns.tolist()


def make_loader(df):
    x = torch.tensor(df.drop(columns=[T]).values, dtype=torch.float32)
    y = torch.tensor(df[T].values, dtype=torch.float32)
    return DataLoader(TensorDataset(x, y), batch_size=32), x.shape[1]


valloader, INPUT_SIZE = make_loader(val_df)
CONSTANT_IDX = [i for i, c in enumerate(feature_names) if full_df[c].nunique() == 1] if args.keep_constant else []
print(f"[SERVER] always-sent constant features: {[feature_names[i] for i in CONSTANT_IDX]}")
from sklearn.neighbors import NearestNeighbors
VAL_NN = NearestNeighbors().fit(val_df.drop(columns=[T]).values)  # neighbourhoods for "fixable" feedback
VAL_Y = val_df[T].values
from sklearn.cluster import KMeans
# regions of the validation half (weakregion feedback); fitted once, on server data only
VAL_REGION = KMeans(n_clusters=20, n_init=10, random_state=args.seed).fit_predict(val_df.drop(columns=[T]).values)
testloader, _ = make_loader(test_df)
TEST_GROUPS = pd.read_csv(args.group_csv)["group"].loc[test_df.index].values if args.group_csv else None
if TEST_GROUPS is not None:
    print(f"[SERVER] test groups: {pd.Series(TEST_GROUPS).value_counts().to_dict()}")
print(f"[SERVER] validation {len(val_df)} rows | test {len(test_df)} rows")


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


def get_parameters(model):
    return [val.cpu().detach().numpy() for val in model.state_dict().values()]


def set_parameters(model, parameters):
    model.load_state_dict({
        k: torch.tensor(v, dtype=torch.float32)
        for k, v in zip(model.state_dict().keys(), parameters)
    })


def compute_shap_feedback(model, x_tensor, feature_names, threshold=0.05):
    model.eval()
    background = x_tensor[:100] if len(x_tensor) >= 100 else x_tensor
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(x_tensor, check_additivity=False)
    shap_values = shap_values[0] if isinstance(shap_values, list) else shap_values
    x_numpy = x_tensor.detach().cpu().numpy()

    feedback_list = []
    for shap_vec, real_vec in zip(shap_values, x_numpy):
        abs_shap = np.abs(shap_vec)
        passed_threshold_idx = [i for i, val in enumerate(abs_shap) if val >= threshold]
        sorted_idx = sorted(passed_threshold_idx, key=lambda i: abs_shap[i], reverse=True)
        selected_idx = sorted_idx[:CONFIG["top_k_features"]] + CONSTANT_IDX
        feedback_list.append({
            name: float(real_val) if idx in selected_idx else np.nan
            for idx, (name, real_val) in enumerate(zip(feature_names, real_vec))
        })
    return feedback_list


def stratified_feedback(client_id, model, round_num):
    """Random validation rows in the validation label ratio (errors appear at the model's own error rate).
    Single-label feedback (the majority rule) only shifts the prior; errors-first feedback is worse still: errors are
    the rows whose label contradicts their features, and a client whose only server-domain rows are errors learns the
    inverted relation (centralised check on s4e1_noniid: AUC 0.29 vs 0.84 for random rows)."""
    x_all = torch.tensor(val_df.drop(columns=[T]).values, dtype=torch.float32)
    y_all = val_df[T].values.astype(int)
    with torch.no_grad():
        pred = (torch.sigmoid(model(x_all).squeeze(1)) > 0.5).int().numpy()
    rng = np.random.default_rng([args.seed, round_num, zlib.crc32(client_id.encode())])  # different rows per client
    picked = []
    for label, share in pd.Series(y_all).value_counts(normalize=True).items():
        quota = int(round(CONFIG["max_feedback_per_client"] * share))
        picked += list(rng.permutation(np.flatnonzero(y_all == label))[:quota])
    picked = rng.permutation(picked)
    n_picked_errors = int((pred[picked] != y_all[picked]).sum())
    filtered = [(x_all[i], int(y_all[i])) for i in picked]
    print(f"[SERVER] {client_id}: {int((pred != y_all).sum())} errors -> {len(filtered)} stratified rows ({n_picked_errors} errors, "
          f"labels {dict(Counter(y for _, y in filtered))})", flush=True)
    return filtered


def weakregion_feedback(client_id, model, round_num):
    """Target the client's weakest regions without errors-only feedback: the validation half is cut into 20 k-means
    regions; each region gets a share of the feedback proportional to the number of rows this client's model gets
    wrong there, and the rows are drawn at random inside the region (right and wrong rows alike), so the feedback
    keeps the region's real label ratio and never teaches the inverted relation errors-only feedback does."""
    x_all = torch.tensor(val_df.drop(columns=[T]).values, dtype=torch.float32)
    y_all = val_df[T].values.astype(int)
    with torch.no_grad():
        pred = (torch.sigmoid(model(x_all).squeeze(1)) > 0.5).int().numpy()
    wrong = pred != y_all
    rng = np.random.default_rng([args.seed, round_num, zlib.crc32(client_id.encode())])
    n_fb = CONFIG["max_feedback_per_client"]
    regions = np.unique(VAL_REGION)
    err = np.array([wrong[VAL_REGION == r].sum() for r in regions], dtype=float)
    share = err / err.sum() if err.sum() > 0 else np.full(len(regions), 1 / len(regions))
    picked = []
    for r, sh in zip(regions, share):
        members = np.flatnonzero(VAL_REGION == r)
        picked += list(rng.permutation(members)[:min(len(members), int(round(n_fb * sh)))])
    rest = np.setdiff1d(np.arange(len(y_all)), picked)        # regions too small for their share: fill at random
    picked = rng.permutation(picked + list(rng.permutation(rest)[:max(0, n_fb - len(picked))]))
    filtered = [(x_all[i], int(y_all[i])) for i in picked]
    top = np.argsort(-share)[:3]
    print(f"[SERVER] {client_id}: {int(wrong.sum())} errors -> {len(filtered)} weak-region rows "
          f"({int(wrong[picked].sum())} errors, labels {dict(Counter(y for _, y in filtered))}; top regions "
          f"{[(int(regions[i]), round(float(wrong[VAL_REGION == regions[i]].mean()), 2)) for i in top]})", flush=True)
    return filtered


def generate_feedback(client_id, model, round_num):
    """Same rule as the original: the client's misclassified VALIDATION samples of the majority error class."""
    model.eval()
    if CONFIG["feedback"] == "stratified":
        return shap_feedback(client_id, model, round_num, stratified_feedback(client_id, model, round_num))
    if CONFIG["feedback"] == "weakregion":
        return shap_feedback(client_id, model, round_num, weakregion_feedback(client_id, model, round_num))
    inputs_all, targets_all = [], []
    with torch.no_grad():
        for inputs, targets in valloader:
            preds = (torch.sigmoid(model(inputs).squeeze(1)) > 0.5).int()
            for x, y_true, y_pred in zip(inputs, targets.int(), preds):
                if y_true.item() != y_pred.item():
                    inputs_all.append(x)
                    targets_all.append(int(y_true.item()))
    if not inputs_all:
        feedback_storage[client_id] = []
        return 0.0

    if CONFIG["feedback"] == "fixable":
        # Keep errors in a region where the true label is the local majority: those the model can learn to fix.
        # Errors surrounded by the other class are class overlap; generating around them teaches the wrong
        # label for their neighbours. Uses the server's own validation data only.
        x_err = torch.stack(inputs_all).numpy()
        _, idx = VAL_NN.kneighbors(x_err, n_neighbors=CONFIG["fixable_k"] + 1)
        agree = [(VAL_Y[i[1:]] == y).mean() for i, y in zip(idx, targets_all)]
        filtered = [(x, y) for x, y, a in zip(inputs_all, targets_all, agree) if a >= CONFIG["fixable_min_agree"]]
        print(f"[SERVER] {client_id}: {len(inputs_all)} errors -> {len(filtered)} fixable "
              f"(labels {dict(Counter(y for _, y in filtered))})", flush=True)
        if not filtered:
            feedback_storage[client_id] = []
            return 0.0
    else:
        most_common_label, _ = Counter(targets_all).most_common(1)[0]
        filtered = [(x, y) for x, y in zip(inputs_all, targets_all) if y == most_common_label]
    return shap_feedback(client_id, model, round_num, filtered)


def shap_feedback(client_id, model, round_num, filtered):
    """Mask each selected row down to its SHAP-important features and store it as the client's next feedback."""
    x_tensor = torch.stack([s[0] for s in filtered])
    start_fb = time.time()
    shap_feedbacks = compute_shap_feedback(model, x_tensor, feature_names, CONFIG["shap_threshold"])
    fb_time = time.time() - start_fb

    entries = [{"features": f, "label": y} for f, (_, y) in zip(shap_feedbacks, filtered)]
    feedback_storage[client_id] = entries[:CONFIG["max_feedback_per_client"]]
    with open(os.path.join(CONFIG["server_feedback_dir"], f"feedback_round_{round_num}_client_{client_id}.json"), "w") as f:
        json.dump(feedback_storage[client_id], f)
    return fb_time


def predict(parameters, loader):
    model = SimpleNN(INPUT_SIZE)
    set_parameters(model, parameters)
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    loss_total, probs, targets = 0.0, [], []
    with torch.no_grad():
        for inputs, y in loader:
            logits = model(inputs).squeeze(1)
            loss_total += criterion(logits, y).item()
            probs.extend(torch.sigmoid(logits).tolist())
            targets.extend(y.int().tolist())
    targets = np.array(targets)
    return np.array(probs), targets, loss_total / len(targets)


def metrics(probs, targets, threshold=0.5):
    preds = (probs > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    return {"accuracy": float((preds == targets).mean()),
            "balanced_accuracy": balanced_accuracy_score(targets, preds),
            "precision": precision_score(targets, preds, zero_division=0),
            "recall": recall_score(targets, preds, zero_division=0),
            "f1_score": f1_score(targets, preds, zero_division=0), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def record_round(server_round, parameters):
    """The single place a round is recorded: validation drives decisions, test is only logged."""
    val_p, val_y, val_loss = predict(parameters, valloader)
    test_p, test_y, test_loss = predict(parameters, testloader)
    val = {**metrics(val_p, val_y), "loss": val_loss, "auc": roc_auc_score(val_y, val_p)}
    test = {**metrics(test_p, test_y), "loss": test_loss, "auc": roc_auc_score(test_y, test_p)}
    # Candidates follow the score distribution: under domain shift all scores can sit far below 0.05.
    candidates = np.unique(np.append(np.quantile(val_p, np.linspace(0.01, 0.99, 197)), 0.5))
    threshold = max(candidates, key=lambda t: f1_score(val_y, (val_p > t).astype(int), zero_division=0))
    tuned = metrics(test_p, test_y, threshold)
    val_history.append(val["accuracy"])
    row = {"round": server_round}
    row.update({f"val_{k}": v for k, v in val.items()})
    row.update({f"test_{k}": v for k, v in test.items()})
    row["val_threshold"] = float(threshold)
    row.update({f"test_tuned_{k}": v for k, v in tuned.items()})
    if TEST_GROUPS is not None:  # testloader keeps test_df's row order
        for g in np.unique(TEST_GROUPS):
            m = TEST_GROUPS == g
            row.update({f"test_grp_{g}_{k}": v for k, v in metrics(test_p[m], test_y[m]).items()
                        if k in ("accuracy", "recall", "f1_score")})
    server_log.append(row)
    print(f"[SERVER] round {server_round:>2} | val acc {val['accuracy']:.4f} | test acc {test['accuracy']:.4f} "
          f"f1 {test['f1_score']:.4f} | thr {threshold:.4f}: acc {tuned['accuracy']:.4f} f1 {tuned['f1_score']:.4f}",
          flush=True)
    return row


def is_plateau(server_round):
    """From min_feedback_round on: the model is NOT improving any more when the best validation accuracy of the
    last plateau_window rounds does not beat the best accuracy before them by more than plateau_delta."""
    w = CONFIG["plateau_window"]
    if server_round < CONFIG["min_feedback_round"] or len(val_history) < w + 1:
        return False
    best_before = max(val_history[:-w])
    best_recent = max(val_history[-w:])
    return best_recent - best_before < CONFIG["plateau_delta"]


class CustomFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.client_id_map = {}

    def configure_fit(self, server_round, parameters, client_manager):
        self.start_time = time.time()
        fit_ins_list = []
        for client_proxy in client_manager.sample(CONFIG["min_clients"]):
            client_id = self.client_id_map.get(client_proxy.cid, client_proxy.cid)
            config = {"feedback": json.dumps(feedback_storage.get(client_id, [])), "server_round": server_round}
            fit_ins_list.append((client_proxy, fl.common.FitIns(parameters, config)))
        return fit_ins_list

    def aggregate_fit(self, server_round, results, failures):
        start_agg = time.time()
        aggregated_parameters, _ = super().aggregate_fit(server_round, results, failures)
        agg_time = time.time() - start_agg
        weights = fl.common.parameters_to_ndarrays(aggregated_parameters)
        row = record_round(server_round, weights)
        for _, fit_res in results:  # each client's LOCAL model (before averaging) on the test half, log only
            local_p, local_y, _ = predict(fl.common.parameters_to_ndarrays(fit_res.parameters), testloader)
            cid = fit_res.metrics["client_id"]
            row.update({f"local_{cid}_test_{k}": v for k, v in metrics(local_p, local_y).items() if k in ("accuracy", "f1_score")})

        plateau = is_plateau(server_round)
        fb_time, feedback_next = 0.0, False
        if plateau and CONFIG["mode"] == "ours":
            for client_proxy, fit_res in results:
                client_id = fit_res.metrics["client_id"]
                self.client_id_map[client_proxy.cid] = client_id
                client_model = SimpleNN(INPUT_SIZE)
                set_parameters(client_model, fl.common.parameters_to_ndarrays(fit_res.parameters))
                fb_time += generate_feedback(client_id, client_model, server_round)
            feedback_next = True
        else:
            feedback_storage.clear()   # still improving (or not "ours"): next round is plain local training
        row.update({"plateau": int(plateau), "feedback_next_round": int(feedback_next)})
        if feedback_next:
            print(f"[SERVER] round {server_round}: not improving -> SHAP feedback for round {server_round + 1}", flush=True)
        time_log.append({"round": server_round, "round_time_sec": round(time.time() - self.start_time, 2),
                         "aggregate_time_sec": round(agg_time, 2), "feedback_time_sec": round(fb_time, 2)})
        return aggregated_parameters, {}

    def evaluate(self, server_round, parameters):
        if server_round == 0:   # rounds >= 1 are recorded once, in aggregate_fit
            record_round(0, fl.common.parameters_to_ndarrays(parameters))
        return None

    def configure_evaluate(self, server_round, parameters, client_manager):
        return None


def main():
    start_time = time.time()
    model = SimpleNN(INPUT_SIZE)
    strategy = CustomFedAvg(
        min_fit_clients=CONFIG["min_clients"],
        min_available_clients=CONFIG["min_clients"],
        min_evaluate_clients=1,
        initial_parameters=fl.common.ndarrays_to_parameters(get_parameters(model)),
    )
    print("[SERVER] Starting Flower server...", flush=True)
    fl.server.start_server(server_address=CONFIG["server_address"],
                           config=fl.server.ServerConfig(num_rounds=CONFIG["num_rounds"]), strategy=strategy)

    pd.DataFrame(server_log).to_csv(os.path.join(CONFIG["server_log_dir"], "summary_log.csv"), index=False)
    pd.DataFrame(time_log).to_csv(os.path.join(CONFIG["server_log_dir"], "summary_time.csv"), index=False)
    CONFIG["total_time_sec"] = round(time.time() - start_time, 2)
    with open(os.path.join(CONFIG["server_log_dir"], "server_config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    print(f"[SERVER] Done in {CONFIG['total_time_sec']} s, logs in {CONFIG['server_log_dir']}", flush=True)


if __name__ == "__main__":
    main()
