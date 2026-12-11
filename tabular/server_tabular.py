"""Federated server for the tabular churn task (Flower + SHAP feedback), following Algorithm 1 of the paper.

Every round:
1. Aggregate all client models with FedAvg (W^g).
2. Each client is judged on its own (mode "ours"): the server scores the client's LOCAL model (the weights it sent,
   before averaging) on the validation half. From `min_feedback_round` on, a client is no longer improving when the
   best validation accuracy of its last `plateau_window` rounds does not beat its best before them by
   `plateau_delta` (plateau or drop). A client that still improves keeps training on its own data with no feedback;
   only a client that stopped improving gets feedback with the next round, and its feedback stops once it improves
   again. The global model's plateau is only logged.
3. Feedback for those clients (Algorithm 1):
   - every local model and the global model predict every validation sample;
   - for each sample d = (x, y), W_d is the model that predicts the correct label with the highest probability
     (a sample no model gets right has no W_d and cannot be feedback);
   - SHAP (DeepExplainer) of W_d on d gives the top-k most important features; the feedback for d is those k real
     feature values (the rest NaN) plus the label y;
   - for each client c, the samples c misclassifies are sorted by the probability c gave its wrong answer, highest
     first; c receives the feedback of its top-m, where m is the number of rows c generates from feedback
     (N = gen_ratio x its local size, reported by the client), so every feedback sample yields exactly one row.
   W_d is still chosen among all local models and the global model, whether or not their clients get feedback.

D^t in the paper is the server's test set. Here test_server.csv is split (stratified, by --seed) into a validation
half, which plays D^t (trigger and feedback), and a test half that is only reported, never used for a decision and
never sent.

Every round the decision threshold that maximizes F1 on the validation half is also applied to the test half
(columns test_tuned_*), the same way for every mode.

    python server_tabular.py --mode ours --seed 1 --address 127.0.0.1:9000 --log-dir logs/ours_s1
"""
import argparse
import json
import os
import time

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
                    help="ours = SHAP feedback (Algorithm 1) for each client whose own local model stops improving; "
                         "fedavg/gen never send feedback")
parser.add_argument("--address", default="127.0.0.1:9000")
parser.add_argument("--test-csv", default="dataset/server/test_server.csv")
parser.add_argument("--log-dir", default="logs/exp")
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--plateau-delta", type=float, default=0.01)
parser.add_argument("--top-k", type=int, default=10, help="features kept per feedback sample (paper: k)")
parser.add_argument("--group-csv", default=None,
                    help="CSV row-aligned with --test-csv, one column 'group'; test accuracy / F1 are also logged per "
                         "group (test_grp_<group>_accuracy, ...), e.g. the kind of customer no client holds")
args = parser.parse_args()

# === SERVER CONFIGURATION ===
CONFIG = {
    "server_address": args.address,
    "test_csv_path": args.test_csv,
    "target_column": "Exited",
    "num_rounds": args.rounds,
    "min_clients": 5,
    "server_log_dir": args.log_dir,
    "plateau_window": 3,
    "plateau_delta": args.plateau_delta,
    "min_feedback_round": 3,
    "top_k_features": args.top_k,
    "feedback_labels": "top-m split half per label",
    "top_m_samples": "per client: the number of rows it generates from feedback (N = --gen-ratio x local size)",
    "shap_background": 100,
    "mode": args.mode,
    "seed": args.seed,
}
CONFIG["server_feedback_dir"] = os.path.join(CONFIG["server_log_dir"], "feedback_logs")
os.makedirs(CONFIG["server_feedback_dir"], exist_ok=True)
torch.manual_seed(args.seed)

server_log = []
val_history = []          # global model: one validation accuracy per round (round 0 = initial weights), logged only
client_val_history = {}   # client_id -> its local model's validation accuracy, one per round; decides its feedback
feedback_storage = {}     # client_id -> feedback for its next round
time_log = []

# === DATA: server validation (D^t: trigger + feedback) and held-out test (report only) ===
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
testloader, _ = make_loader(test_df)
X_VAL = torch.tensor(val_df.drop(columns=[T]).values, dtype=torch.float32)
Y_VAL = val_df[T].values.astype(int)
_bg = np.random.default_rng(args.seed).choice(len(X_VAL), CONFIG["shap_background"], replace=False)
SHAP_BACKGROUND = X_VAL[_bg]   # SHAP reference rows: server validation rows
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


def to_model(weights):
    model = SimpleNN(INPUT_SIZE)
    set_parameters(model, weights)
    return model.eval()


# === ALGORITHM 1: server-side feedback computation ===
def top_k_features(model, idx):
    """SHAP heatmap of `model` on the validation rows `idx`; per row keep the top-k features by |SHAP|."""
    explainer = shap.DeepExplainer(model, SHAP_BACKGROUND)
    sv = explainer.shap_values(X_VAL[idx], check_additivity=False)
    sv = np.asarray(sv[0] if isinstance(sv, list) else sv).reshape(len(idx), -1)
    keep = np.argsort(-np.abs(sv), axis=1)[:, :CONFIG["top_k_features"]]
    x = X_VAL[idx].numpy()
    out = []
    for row, kept in zip(x, keep):
        kept = set(kept.tolist())
        out.append({name: float(v) if j in kept else np.nan for j, (name, v) in enumerate(zip(feature_names, row))})
    return out


def pick_by_label(ranked, m):
    """ranked: misclassified validation rows, most confident mistake first. Returns the m/2 strongest mistakes of each
    label (repeated if a label has fewer): feedback that follows only the current mistakes, whatever their label,
    flips the global model between the two labels every round."""
    parts = [np.resize(rows, m // 2 + m % 2 * y) for y in (0, 1) if len(rows := ranked[Y_VAL[ranked] == y])]
    return np.concatenate(parts) if parts else ranked[:0]


def build_feedback(client_weights, client_m, targets, global_weights, round_num):
    """client_weights: {client_id: local weights} of every client (all are W_d candidates); client_m: {client_id: m};
    targets: the clients that get feedback. Fills feedback_storage[client_id] for them; returns the SHAP time."""
    names = list(client_weights) + ["global"]
    models = [to_model(w) for w in client_weights.values()] + [to_model(global_weights)]
    with torch.no_grad():
        prob = np.stack([torch.sigmoid(m(X_VAL).squeeze(1)).numpy() for m in models])   # P(y=1), models x samples
    p_true = np.where(Y_VAL == 1, prob, 1 - prob)           # probability each model gives the true label
    correct = p_true > 0.5

    # W_d: the model that predicts the correct label with the biggest probability
    w_d = np.where(correct, p_true, -1.0).argmax(axis=0)
    has_wd = correct.any(axis=0)

    # F_misclassified[c], sorted by the probability of c's (wrong) prediction, top-m
    selected = {}
    for j, cid in enumerate(names[:-1]):
        if cid not in targets:
            continue
        wrong = np.flatnonzero(~correct[j] & has_wd)
        ranked = wrong[np.argsort(-(1 - p_true[j, wrong]))]
        selected[cid] = pick_by_label(ranked, client_m[cid])

    # heatmaps only for the samples some client receives, each with its own W_d
    needed = np.unique(np.concatenate([v for v in selected.values()] + [np.array([], int)])).astype(int)
    start = time.time()
    feedback = {}
    for j in np.unique(w_d[needed]):
        idx = needed[w_d[needed] == j]
        for d, feats in zip(idx, top_k_features(models[j], idx)):
            feedback[int(d)] = {"features": feats, "label": int(Y_VAL[d]), "w_d": names[j]}
    shap_time = time.time() - start

    for cid, idx in selected.items():
        feedback_storage[cid] = [feedback[int(d)] for d in idx]
        with open(os.path.join(CONFIG["server_feedback_dir"], f"feedback_round_{round_num}_client_{cid}.json"), "w") as f:
            json.dump(feedback_storage[cid], f)
        labels = np.bincount(Y_VAL[idx], minlength=2).tolist() if len(idx) else [0, 0]
        n_err = int((~correct[names.index(cid)]).sum())
        print(f"[SERVER] {cid}: {n_err} validation errors -> top-{len(idx)} feedback (labels 0/1: {labels})", flush=True)
    src = pd.Series([names[j] for j in w_d[needed]]).value_counts().to_dict() if len(needed) else {}
    print(f"[SERVER] feedback from W_d: {src} | {len(needed)} samples explained in {shap_time:.1f} s", flush=True)
    return shap_time


def predict(parameters, loader):
    model = to_model(parameters)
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


def is_plateau(server_round, history):
    """From min_feedback_round on: a model is NOT improving any more (plateau or drop) when the best validation
    accuracy of the last plateau_window entries of its history does not beat its best before them by plateau_delta.
    history: one client's local-model history (decides its feedback) or the global model's (logged only)."""
    w = CONFIG["plateau_window"]
    if server_round < CONFIG["min_feedback_round"] or len(history) < w + 1:
        return False
    return max(history[-w:]) - max(history[:-w]) < CONFIG["plateau_delta"]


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
        aggregated_parameters, _ = super().aggregate_fit(server_round, results, failures)   # FedAvg, all clients
        agg_time = time.time() - start_agg
        weights = fl.common.parameters_to_ndarrays(aggregated_parameters)
        row = record_round(server_round, weights)
        client_weights, client_m = {}, {}
        for client_proxy, fit_res in results:  # each client's LOCAL model (before averaging)
            cid = fit_res.metrics["client_id"]
            self.client_id_map[client_proxy.cid] = cid
            client_weights[cid] = fl.common.parameters_to_ndarrays(fit_res.parameters)
            client_m[cid] = int(fit_res.metrics.get("n_feedback", 0))
            local_p, local_y, _ = predict(client_weights[cid], testloader)   # test half: log only
            row.update({f"local_{cid}_test_{k}": v for k, v in metrics(local_p, local_y).items()
                        if k in ("accuracy", "f1_score")})
            val_p, val_y, _ = predict(client_weights[cid], valloader)        # validation half: decides feedback
            val_acc = float(((val_p > 0.5).astype(int) == val_y).mean())
            client_val_history.setdefault(cid, []).append(val_acc)
            row[f"local_{cid}_val_accuracy"] = val_acc

        # each client on its own: feedback only for the clients whose local model stopped improving
        targets = sorted(cid for cid in client_weights
                         if CONFIG["mode"] == "ours" and is_plateau(server_round, client_val_history[cid]))
        for cid in client_weights:
            row[f"fb_next_{cid}"] = int(cid in targets)
            if cid not in targets:
                feedback_storage.pop(cid, None)   # still improving: next round is plain local training
        fb_time = 0.0
        if targets:
            print(f"[SERVER] round {server_round}: {targets} not improving -> feedback for round "
                  f"{server_round + 1}", flush=True)
            fb_time = build_feedback(dict(sorted(client_weights.items())), client_m, set(targets), weights,
                                     server_round)
        plateau = is_plateau(server_round, val_history)   # global model, logged only
        row.update({"plateau": int(plateau), "feedback_next_round": int(bool(targets)),
                    "feedback_clients": ";".join(targets)})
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
