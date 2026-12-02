"""Test accuracy of FedAvg / DataGen / Ours: mean of the last 10 rounds on the server's test half, per seed and
averaged, plus a paired t-test across seeds.

    python scripts/summarize.py [log_root]
"""
import glob
import os
import re
import sys

import pandas as pd
from scipy import stats

root = sys.argv[1] if len(sys.argv) > 1 else "logs"
NAMES = {"fedavg": "FedAvg", "gen": "DataGen", "ours": "Ours"}
rows = []
for path in glob.glob(os.path.join(root, "*_s*", "summary_log.csv")):
    m = re.fullmatch(r"(fedavg|gen|ours)_s(\d+)", os.path.basename(os.path.dirname(path)))
    log = pd.read_csv(path).query("round > 0")
    if not m or not len(log):
        continue
    last = log.tail(10)
    row = {"method": NAMES[m[1]], "seed": int(m[2]), "test_accuracy": last["test_accuracy"].mean()}
    for g in ("missing", "seen"):   # customers no client holds / customers clients hold (--group-csv)
        if f"test_grp_{g}_accuracy" in last:
            row[f"test_accuracy_{g}"] = last[f"test_grp_{g}_accuracy"].mean()
    rows.append(row)
if not rows:
    sys.exit(f"no runs found under {root}/")

df = pd.DataFrame(rows)
order = [n for n in NAMES.values() if n in set(df["method"])]
acc = df.pivot(index="seed", columns="method", values="test_accuracy")[order]
print("Test accuracy per seed (last 10 rounds):")
print(acc.round(4).to_string(), "\n")
print("Mean over seeds:")
print(df.groupby("method").mean(numeric_only=True).drop(columns="seed").reindex(order).round(4).to_string(), "\n")
acc = acc.dropna()
for a, b in [("Ours", "FedAvg"), ("Ours", "DataGen"), ("DataGen", "FedAvg")]:
    if {a, b} <= set(acc.columns) and len(acc) >= 2:
        d = acc[a] - acc[b]
        print(f"{a} - {b}: {d.mean():+.4f}  (paired t-test p={stats.ttest_rel(acc[a], acc[b]).pvalue:.3f}, "
              f"{int((d > 0).sum())}/{len(acc)} seeds better)")
