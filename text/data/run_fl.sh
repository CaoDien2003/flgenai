#!/usr/bin/env bash
# Start 1 server + 5 clients in the background (nohup) on the split_noniid dataset.
#
#   ./run_fl.sh                         # 100 rounds, 400 local steps per round
#   ROUNDS=50 MAX_STEPS=300 ./run_fl.sh
#   SERVER_ARGS="--eval_locals always" CLIENT_ARGS="--unguided" ./run_fl.sh
#
# Stop everything with ./stop_fl.sh. Follow the logs with:
#   tail -f ~/kt/split_noniid/logs/server_latest.log ~/kt/split_noniid/logs/clients_latest.log
set -euo pipefail

KT="$HOME/kt"
DATA="${DATA:-$KT/split_noniid}"
N_CLIENTS="${N_CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
MAX_STEPS="${MAX_STEPS:-400}"
PORT="${PORT:-8080}"
SERVER_ARGS="${SERVER_ARGS:-}"
CLIENT_ARGS="${CLIENT_ARGS:-}"

LOG="$DATA/logs"
mkdir -p "$LOG"
TS="$(date +%Y%m%d_%H%M%S)"

if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    echo "Port $PORT is already in use (an old server.py?):"
    pgrep -af "server.py" || true
    echo "Stop it first (./stop_fl.sh or kill <pid>)."
    exit 1
fi

CSVS=()
for i in $(seq 0 $((N_CLIENTS - 1))); do CSVS+=("$DATA/client$i.csv"); done

cd "$KT"
nohup python3 -u server.py --root "$DATA" --n_clients "$N_CLIENTS" --rounds "$ROUNDS" \
      --address "0.0.0.0:$PORT" $SERVER_ARGS > "$LOG/server_$TS.log" 2>&1 &
echo $! > "$LOG/server.pid"
ln -sf "server_$TS.log" "$LOG/server_latest.log"
echo "server  pid $(cat "$LOG/server.pid")  log $LOG/server_$TS.log"

echo -n "waiting for the server to listen on :$PORT "
for _ in $(seq 1 120); do
    if ss -ltn 2>/dev/null | grep -q ":$PORT "; then break; fi
    if ! kill -0 "$(cat "$LOG/server.pid")" 2>/dev/null; then
        echo; echo "server.py exited, see $LOG/server_$TS.log"; tail -20 "$LOG/server_$TS.log"; exit 1
    fi
    echo -n "."; sleep 5
done
echo " ok"

nohup python3 -u client.py --n_clients "$N_CLIENTS" --root "$DATA" --csv "${CSVS[@]}" \
      --server "127.0.0.1:$PORT" --max_steps "$MAX_STEPS" $CLIENT_ARGS > "$LOG/clients_$TS.log" 2>&1 &
echo $! > "$LOG/clients.pid"
ln -sf "clients_$TS.log" "$LOG/clients_latest.log"
echo "clients pid $(cat "$LOG/clients.pid")  log $LOG/clients_$TS.log"
echo
echo "metrics per round : $DATA/server_history.csv"
echo "per-class metrics : $DATA/metrics/per_class_round_<r>.csv"
echo "server feedback   : $DATA/server_feedback/feedback_round_<r>.json"
echo "synthetic data    : $DATA/synthetic_data/ and $DATA/datagen_feedback_c<i>/round_<r>/class_<c>/"
echo "best global model : $DATA/server_model/best/"
