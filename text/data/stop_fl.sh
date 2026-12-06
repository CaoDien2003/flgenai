#!/usr/bin/env bash
# Stop the server and the clients started by run_fl.sh (checkpoints stay; run_fl.sh resumes from them).
LOG="${DATA:-$HOME/kt/split_noniid}/logs"
for name in clients server; do
    f="$LOG/$name.pid"
    if [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; then
        kill "$(cat "$f")" && echo "stopped $name (pid $(cat "$f"))"
    else
        echo "$name: not running"
    fi
    rm -f "$f"
done
