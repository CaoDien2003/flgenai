"""Centralized baseline (the paper's "Centralized Training"), run like the FL runs: the clients' MLP trained on all
client data pooled (dataset/client/train_total.csv) for --rounds rounds of --epochs epochs each (the same local
training a client does per FL round), scored after every round on the same server validation / test halves as
server_tabular.py. The reported model is picked the same way: the round with the best validation accuracy.

    python scripts/centralized.py [--seed 1] [--rounds 30] [--epochs 50] [--log-root logs]
        ->  <log-root>/centralized_s<seed>/summary_log.csv
"""
import argparse
import os

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--epochs", type=int, default=50, help="epochs per round (clients: --epochs 50 per FL round)")
ap.add_argument("--log-root", default="logs")
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = "Exited"
full = pd.read_csv(os.path.join(ROOT, "dataset/server/test_server.csv"))
full["_group"] = pd.read_csv(os.path.join(ROOT, "dataset/server/test_server_groups.csv"))["group"].values
train = pd.read_csv(os.path.join(ROOT, "dataset/client/train_total.csv"))
test_df, val_df = train_test_split(full, test_size=0.5, stratify=full[T], random_state=args.seed)  # as the server
torch.manual_seed(args.seed)
torch.set_num_threads(2)


class SimpleNN(nn.Module):        # same network as client_tabular.py / server_tabular.py
    def __init__(self, n):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(),
                                   nn.Dropout(0.2), nn.Linear(16, 1))

    def forward(self, x):
        return self.model(x)


def xy(df):
    return torch.tensor(df.drop(columns=[c for c in (T, "_group") if c in df]).values, dtype=torch.float32), df[T].values


def scores(model, df, prefix):
    x, t = xy(df)
    with torch.no_grad():
        pred = (torch.sigmoid(model(x)).squeeze(1).numpy() > 0.5).astype(int)
    out = {f"{prefix}_accuracy": accuracy_score(t, pred), f"{prefix}_precision": precision_score(t, pred, zero_division=0),
           f"{prefix}_recall": recall_score(t, pred, zero_division=0), f"{prefix}_f1_score": f1_score(t, pred, zero_division=0)}
    if prefix == "test":
        for g in ("missing", "seen"):
            m = (df["_group"] == g).values
            out[f"test_grp_{g}_accuracy"] = accuracy_score(t[m], pred[m])
    return out


X, Y = xy(train)
Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(1)
model = SimpleNN(X.shape[1])
opt, loss_fn = torch.optim.Adam(model.parameters(), lr=0.001), nn.BCEWithLogitsLoss()
out_dir = os.path.join(args.log_root, f"centralized_s{args.seed}")
os.makedirs(out_dir, exist_ok=True)
rows = []
for rnd in range(1, args.rounds + 1):
    model.train()
    for _ in range(args.epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            loss_fn(model(X[b]), Y[b]).backward()
            opt.step()
    model.eval()
    rows.append({"round": rnd, **scores(model, val_df, "val"), **scores(model, test_df, "test")})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "summary_log.csv"), index=False)
    print(f"round {rnd}: val {rows[-1]['val_accuracy']:.4f} test {rows[-1]['test_accuracy']:.4f}", flush=True)
