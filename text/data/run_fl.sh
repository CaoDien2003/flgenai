#!/usr/bin/env bash
set -euo pipefail

# Folder of this script: server.py, client.py, finetune_gen.py and lora.pt are looked up here first.
SRC="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
KT="$HOME/kt"
CODE="$KT"
[ -f "$SRC/server.py" ] && CODE="$SRC"
if [ -z "${DATA:-}" ]; then
    if [ -f "$SRC/test.csv" ]; then DATA="$SRC"; else DATA="$KT/split_noniid"; fi
fi
N_CLIENTS="${N_CLIENTS:-5}"
PORT="${PORT:-8080}"
RESUME="${RESUME:-0}"

ROUNDS="${ROUNDS:-100}"
MAX_STEPS="${MAX_STEPS:-400}"

# Generator: the fine-tuned model by default, merged from lora.pt when needed.
# Baseline run with the original model:  GEN_MODEL=Qwen/Qwen2.5-3B-Instruct ./run_fl.sh
LORA="${LORA:-$CODE/lora.pt}"
GEN_FT="${GEN_FT:-$KT/gen_ft}"
MERGE=0
if [ -z "${GEN_MODEL:-}" ]; then
    GEN_MODEL="$GEN_FT"
    # ".merged" is written only after a successful merge, so an interrupted merge is done again
    if [ ! -f "$GEN_FT/.merged" ] || { [ -f "$LORA" ] && [ "$LORA" -nt "$GEN_FT/.merged" ]; }; then MERGE=1; fi
fi

GEN_SPEED="${GEN_SPEED:---max_tries 5 --heats_per_batch 8}"
if [ "${PAPER:-0}" = "1" ]; then    # paper criteria (only deviation: the generator)
    SERVER_ARGS="${SERVER_ARGS:---top_classes 3 --class_rank rate --lowest_k 5 --top_m 40 --cooldown 6}"
    CLIENT_ARGS="${CLIENT_ARGS:---gen_model $GEN_MODEL --gen_dtype bf16 --n_per_class 60 --lr 2e-5 \
--pred_match strict --syn_ratio 0 $GEN_SPEED}"
else                                # v1_extended without prior matching (extensions, NOT in the paper)
    LATE_AFTER="${LATE_AFTER:-10}"
    SERVER_ARGS="${SERVER_ARGS:---top_classes 12 --class_rank count --lowest_k 5 --top_m 40 --cooldown 6 \
--fallback_trusted}"
    CLIENT_ARGS="${CLIENT_ARGS:---gen_model $GEN_MODEL --gen_dtype bf16 --n_per_class 60 --lr 2e-5 \
--pred_match topk --syn_ratio 0.10 --late_after $LATE_AFTER --lr_late 1e-5 --steps_late 200 $GEN_SPEED}"
fi

LOG="$DATA/logs"
mkdir -p "$LOG"
TS="$(date +%Y%m%d_%H%M%S)"

if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    echo "Port $PORT is already in use (an old server.py?):"
    pgrep -af "server.py" || true
    echo "Stop it first (./stop_fl.sh or kill <pid>)."
    exit 1
fi

# Merge the adapter (CPU). Done before the old outputs are moved: a failed merge changes nothing else.
if [ "$MERGE" = "1" ]; then
    if [ ! -f "$LORA" ]; then echo "adapter not found: $LORA"; exit 1; fi
    echo "merging $LORA -> $GEN_FT"
    rm -f "$GEN_FT/.merged"
    python3 -u "$CODE/finetune_gen.py" --merge_only "$LORA" --out "$GEN_FT"
    touch "$GEN_FT/.merged"
fi

# New run: move the outputs of the previous run out of the way (nothing is deleted).
OUTPUTS=(server_ckpt server_feedback server_model metrics synthetic_data server_history.csv)
for i in $(seq 0 $((N_CLIENTS - 1))); do OUTPUTS+=("client_ckpt_c$i" "datagen_feedback_c$i" "datagen_local_c$i"); done
if [ "$RESUME" != "1" ]; then
    BK="$DATA/backup_runs/run_before_$TS"
    moved=0
    for o in "${OUTPUTS[@]}"; do
        if [ -e "$DATA/$o" ]; then mkdir -p "$BK"; mv "$DATA/$o" "$BK/"; moved=1; fi
    done
    [ "$moved" = "1" ] && echo "previous run moved to $BK (delete it yourself when no longer needed)"
fi

CSVS=()
for i in $(seq 0 $((N_CLIENTS - 1))); do CSVS+=("$DATA/client$i.csv"); done

echo "code: $CODE   data: $DATA   generator: $GEN_MODEL"
echo "server args: --rounds $ROUNDS $SERVER_ARGS"
echo "client args: --max_steps $MAX_STEPS $CLIENT_ARGS"

cd "$CODE"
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

nohup python3 -u client.py --n_clients "$N_CLIENTS" --root "$DATA" --data_dir "$DATA" --csv "${CSVS[@]}" \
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