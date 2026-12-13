"""Test accuracy of FedAvg / DataGen / Ours / Centralized: per round (mean ± std over seeds) and the global model of the round with the
best validation accuracy, overall and on the customers no client holds. Centralized comes from
scripts/centralized.py (<log_root>/centralized_s<seed>/, rounds of 50 epochs on the pooled client data).
        python scripts/plot_results.py [log_root]  ->  assets/results_accuracy.png
"""
import glob
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
log_root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "logs")
METHODS = [("fedavg", "FedAvg", "#8a8f98"), ("gen", "DataGen", "#e0a030"), ("ours", "Ours", "#2a6fdb"),
           ("centralized", "Centralized", "#2e9e6b")]

logs = {m: [] for m, _, _ in METHODS}
for path in sorted(glob.glob(os.path.join(log_root, "*_s*", "summary_log.csv"))):
    m = re.fullmatch(r"(fedavg|gen|ours|centralized)_s\d+", os.path.basename(os.path.dirname(path)))
    if m:
        logs[m[1]].append(pd.read_csv(path).query("round > 0").reset_index(drop=True))
if not any(logs.values()):
    sys.exit(f"no runs found under {log_root}/")

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
for m, name, color in METHODS:
    if not logs[m]:
        continue
    n = min(len(l) for l in logs[m])
    acc = np.vstack([l["test_accuracy"].values[:n] for l in logs[m]])
    r = np.arange(1, n + 1)
    a.plot(r, acc.mean(0), color=color, lw=2, label=f"{name} ({len(logs[m])} seeds)")
    a.fill_between(r, acc.mean(0) - acc.std(0), acc.mean(0) + acc.std(0), color=color, alpha=0.15, lw=0)
first = next(l for ls in logs.values() for l in ls)
majority = (first["test_tn"] + first["test_fp"]).iloc[0] / first[["test_tp", "test_fn", "test_tn", "test_fp"]].sum(axis=1).iloc[0]
a.axhline(majority, color="#444", ls="--", lw=1)
a.text(a.get_xlim()[1], majority + 0.002, "always predict 'stay'", ha="right", va="bottom", fontsize=9, color="#444")
a.set(xlabel="round (centralized: 50 epochs per round)", ylabel="test accuracy", title="Server test accuracy per round (mean ± std)")
a.set_ylim(top=a.get_ylim()[1] + 0.006)
a.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)
a.grid(alpha=0.25)

groups = [("all test customers", "test_accuracy"), ("customers no client holds\n(Total_Trans_Ct < 50)", "test_grp_missing_accuracy")]
bar_sets = []
for m, name, color in METHODS:
    if not logs[m] or "test_grp_missing_accuracy" not in logs[m][0]:
        continue
    # global model of the round with the best validation accuracy (picked without the test half)
    bar_sets.append((name, color, np.array([[l[k].iloc[l["val_accuracy"].idxmax()] for l in logs[m]] for _, k in groups])))
w, x = 0.8 / len(bar_sets), np.arange(len(groups))
for i, (name, color, vals) in enumerate(bar_sets):
    bars = b.bar(x + (i - (len(bar_sets) - 1) / 2) * w, vals.mean(1), w * 0.92, yerr=vals.std(1), color=color,
                 label=name, capsize=3)
    for bx, v, e in zip(bars, vals.mean(1), vals.std(1)):
        b.text(bx.get_x() + bx.get_width() / 2, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=8)
b.set_xticks(x, [g for g, _ in groups], fontsize=9)
b.set_ylim(0.6, 0.95)
b.set(ylabel="test accuracy (best-validation global model)", title="Where the gain comes from (y axis starts at 0.6)")
b.legend(frameon=False, loc="upper right", fontsize=8)
b.grid(axis="y", alpha=0.25)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = os.path.join(ROOT, "assets", "results_accuracy.png")
fig.savefig(out, dpi=200)
print("saved", os.path.abspath(out))
