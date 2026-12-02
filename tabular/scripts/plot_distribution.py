"""Plot the shard distribution: label counts per shard and the share of low-transaction customers (the kind of
customer no client holds).        python scripts/plot_distribution.py  ->  assets/dataset_distribution.png
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = "Exited"
shards = {"test_server": pd.read_csv(os.path.join(ROOT, "dataset/server/test_server.csv"))}
for i in range(1, 6):
    shards[f"train{i}"] = pd.read_csv(os.path.join(ROOT, f"dataset/client/train{i}.csv"))
groups = pd.read_csv(os.path.join(ROOT, "dataset/server/test_server_groups.csv"))["group"]
# clients hold no customer with Total_Trans_Ct < 50: that is the lowest (standardized) value any client has
cut = pd.read_csv(os.path.join(ROOT, "dataset/client/train_total.csv"))["Total_Trans_Ct"].min() - 1e-6

names = list(shards)
stay = [int((d[T] == 0).sum()) for d in shards.values()]
churn = [int((d[T] == 1).sum()) for d in shards.values()]
low = [float((d["Total_Trans_Ct"] < cut).mean()) for d in shards.values()]
assert abs(low[0] - (groups == "missing").mean()) < 1e-9

fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.7, 1]})
x, w = np.arange(len(names)), 0.4
for off, vals, color, label in [(-w / 2, stay, "skyblue", "0"), (w / 2, churn, "salmon", "1")]:
    bars = a.bar(x + off, vals, w, color=color, label=label)
    for bx, v in zip(bars, vals):
        a.text(bx.get_x() + bx.get_width() / 2, v + 40, str(v), ha="center", fontsize=9)
a.set_xticks(x, [f"{n}\n{s + c} rows\n{c / (s + c):.0%} churn" for n, s, c in zip(names, stay, churn)], fontsize=8.5)
a.set(xlabel="Dataset", ylabel="Count", title='Distribution of "Exited" across datasets')
a.legend(title="Exited (0: No, 1: Yes)")

bars = b.bar(x, [v * 100 for v in low], 0.6, color=["#555"] + ["#999"] * 5)
for bx, v in zip(bars, low):
    b.text(bx.get_x() + bx.get_width() / 2, v * 100 + 0.8, f"{v:.0%}", ha="center", fontsize=9)
b.set_xticks(x, names, fontsize=8.5)
b.set(ylabel="% of rows", ylim=(0, 40), title="Low-transaction customers (Total_Trans_Ct < 50)")
fig.tight_layout()
out = os.path.join(ROOT, "assets", "dataset_distribution.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print("saved", os.path.abspath(out))
