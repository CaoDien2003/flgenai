#!/bin/bash
# One FL run = 1 server + 5 clients on this machine. Run from tabular/.
# Usage: scripts/run_one.sh <fedavg|gen|ours> <seed> <port> [rounds] [local_epochs]
#   env: PYTHON (default: python), GEN_MODEL (default: models/tvae_gen.pkl), LOG_ROOT (default: logs),
#        GEN_RATIO (default: the client's own default, 1.0 ours / 0.1 gen)
cd "$(dirname "$0")/.."
MODE=$1; SEED=$2; PORT=$3; ROUNDS=${4:-30}; EPOCHS=${5:-50}
P=${PYTHON:-python}; GEN=${GEN_MODEL:-models/tvae_gen.pkl}
OUT=${LOG_ROOT:-logs}/${MODE}_s${SEED}; rm -rf "$OUT"; mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="" LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=2
$P server_tabular.py --mode "$MODE" --seed "$SEED" --address "127.0.0.1:$PORT" --rounds "$ROUNDS" --log-dir "$OUT" \
   --group-csv dataset/server/test_server_groups.csv > "$OUT/server.txt" 2>&1 &
SERVER=$!
# wait until the server listens (loading data, k-means and SHAP can take well over 10 s)
for _ in $(seq 1 120); do grep -q "server running" "$OUT/server.txt" 2>/dev/null && break; sleep 1; done
sleep 2
for i in 1 2 3 4 5; do
  $P client_tabular.py --client-id "client$i" --train-csv "dataset/client/train$i.csv" --mode "$MODE" \
     --seed $((SEED * 10 + i)) --address "127.0.0.1:$PORT" --log-dir "$OUT" --epochs "$EPOCHS" --gen-model "$GEN" ${GEN_RATIO:+--gen-ratio "$GEN_RATIO"} \
     > "$OUT/client$i.txt" 2>&1 &
done
wait $SERVER
sleep 5; pkill -P $$ 2>/dev/null; wait
