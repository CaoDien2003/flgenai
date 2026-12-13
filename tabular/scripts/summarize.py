"""Test accuracy of FedAvg / DataGen / Ours / Centralized per seed and averaged, plus a paired t-test across seeds.

Which global model is reported (--pick):
  final    : the last round's global model
  best-val : the round whose global model has the best VALIDATION accuracy (model selection without the test half)
  best-test: the round with the best TEST accuracy (reference only: picked on the test half itself, so optimistic)

    python scripts/summarize.py [log_root] [--pick final|best-val|best-test]
"""
import argparse
import glob
import os
import re

import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="logs")
ap.add_argument("--pick", choices=["final", "best-val", "best-test"], default="best-val")
a = ap.parse_args()

NAMES = {"fedavg": "FedAvg", "gen": "DataGen", "ours": "Ours", "centralized": "Centralized"}
rows = []
for path in glob.glob(os.path.join(a.root, "*_s*", "summary_log.csv")):
    m = re.fullmatch(r"(fedavg|gen|ours|centralized)_s(\d+)", os.path.basename(os.path.dirname(path)))
    log = pd.read_csv(path).query("round > 0").reset_index(drop=True)
    if not m or not len(log):
        continue
    i = {"final": len(log) - 1, "best-val": log["val_accuracy"].idxmax(), "best-test": log["test_accuracy"].idxmax()}[a.pick]
    r = log.loc[i]
    row = {"method": NAMES[m[1]], "seed": int(m[2]), "round": int(r["round"]), "test_accuracy": r["test_accuracy"]}
    for g in ("missing", "seen"):   # customers no client holds / customers clients hold (--group-csv)
        if f"test_grp_{g}_accuracy" in r:
            row[f"test_accuracy_{g}"] = r[f"test_grp_{g}_accuracy"]
    rows.append(row)
if not rows:
    raise SystemExit(f"no runs found under {a.root}/")

df = pd.DataFrame(rows)
order = [n for n in NAMES.values() if n in set(df["method"])]
acc = df.pivot(index="seed", columns="method", values="test_accuracy")[order]
print(f"Test accuracy per seed (global model: {a.pick}; round picked in brackets):")
rnd = df.pivot(index="seed", columns="method", values="round")[order]
print(acc.round(4).astype(str).add(" (r").add(rnd.astype(str)).add(")").to_string(), "\n")
print("Mean over seeds:")
print(df.groupby("method").mean(numeric_only=True).drop(columns=["seed", "round"]).reindex(order).round(4).to_string(), "\n")
acc = acc.dropna()
for x, y in [("Ours", "FedAvg"), ("Ours", "DataGen"), ("Ours", "Centralized"), ("DataGen", "FedAvg")]:
    if {x, y} <= set(acc.columns) and len(acc) >= 2:
        d = acc[x] - acc[y]
        print(f"{x} - {y}: {d.mean():+.4f}  (paired t-test p={stats.ttest_rel(acc[x], acc[y]).pvalue:.3f}, "
              f"{int((d > 0).sum())}/{len(acc)} seeds better)")
