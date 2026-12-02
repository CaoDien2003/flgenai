#!/bin/bash
# FedAvg vs DataGen (random generated rows) vs Ours (SHAP feedback): every seed, 30 rounds x 50 local epochs.
# Each run gets its own port; runs go in parallel. Results: logs/<mode>_s<seed>/summary_log.csv
# Usage: scripts/run_experiments.sh [parallel_runs] [seeds]      then: python scripts/summarize.py
cd "$(dirname "$0")/.."
PAR=${1:-3}; SEEDS=${2:-"1 2 3"}
for s in $SEEDS; do
  echo "fedavg $s $((9000 + s * 10 + 1))"
  echo "gen $s $((9000 + s * 10 + 2))"
  echo "ours $s $((9000 + s * 10 + 3))"
done | xargs -P "$PAR" -n 3 bash -c 'scripts/run_one.sh "$1" "$2" "$3" 30 50 && echo "$(date +%T) done $1 seed $2"' _
