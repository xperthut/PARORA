#!/usr/bin/env bash
# S19: run train.py until it finishes, restarting it after a crash.
#
#   bash evals/finetune/train_loop.sh [train.py flags...]
#
# macOS's GPU watchdog kills a long Metal command buffer while the machine is
# in use ("Impacting Interactivity"); train.py saves a resume point every 16
# iters, so a restart loses at most that. Gives up after 2 crashes in a row
# with no progress (resume iter unchanged) or after 60 restarts. Detached:
#
#   nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' caffeinate -i \
#       bash evals/finetune/train_loop.sh > evals/finetune/work/train_run1.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY="${PARORA_FT_PYTHON:-$HOME/miniconda3/envs/parora-ft/bin/python}"
MAX_RESTARTS="${PARORA_FT_MAX_RESTARTS:-60}"
MAX_STALLS="${PARORA_FT_MAX_STALLS:-2}"
WAIT="${PARORA_FT_RESTART_WAIT:-20}"

# Adapter dir: --adapter-path if given, else the config's adapter_path.
CONFIG=evals/finetune/lora.yaml
ADAPTER=""
prev=""
for a in "$@"; do
    case "$prev" in
        --adapter-path) ADAPTER="$a" ;;
        -c|--config) CONFIG="$a" ;;
    esac
    prev="$a"
done
if [ -z "$ADAPTER" ]; then
    ADAPTER=$(sed -n 's/^adapter_path:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$CONFIG" | head -1)
fi
META="$ADAPTER/resume/meta.json"

resume_it() {
    "$PY" -c 'import json,sys
try: print(json.load(open(sys.argv[1])).get("it", 0))
except Exception: print(0)' "$META"
}

restarts=0
stalls=0
while :; do
    before=$(resume_it)
    echo "=== $(date '+%F %T') train.py start (resume point: iter $before, restarts $restarts)"
    "$PY" evals/finetune/train.py "$@"
    rc=$?
    if [ $rc -eq 0 ]; then
        echo "=== $(date '+%F %T') train.py finished"
        exit 0
    fi
    after=$(resume_it)
    echo "=== $(date '+%F %T') train.py exit $rc (resume point: iter $after)"
    if [ "$after" = "$before" ]; then
        stalls=$((stalls + 1))
    else
        stalls=0
    fi
    if [ $stalls -ge "$MAX_STALLS" ]; then
        echo "=== giving up: $MAX_STALLS crashes in a row with no progress"
        exit 1
    fi
    restarts=$((restarts + 1))
    if [ $restarts -gt "$MAX_RESTARTS" ]; then
        echo "=== giving up: $MAX_RESTARTS restarts"
        exit 1
    fi
    sleep "$WAIT"
done
