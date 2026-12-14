#!/usr/bin/env bash
# S19: capture fine-tuning traces — the full eval, once per model, with every
# model call written to evals/reports/<stamp>/calls.jsonl (run.py --capture).
# Sequential on purpose: two eval runs at once clash on protein-viz-agent/
# output files. Each run's report is also that model's S1 score.
#
#   bash evals/finetune/collect.sh                       # 7b, 32b, 14b
#   bash evals/finetune/collect.sh qwen2.5:32b           # one model
#   TEMP=0.7 REPEAT=2 bash evals/finetune/collect.sh qwen2.5:32b   # variety
#   CASES=train TEMP=0.3 REPEAT=2 bash evals/finetune/collect.sh qwen2.5:14b   # skip held-out cases
#
# Progress: evals/finetune/work/collect.log
cd "$(dirname "$0")/../.." || exit 1
PY="$HOME/miniconda3/envs/parora/bin/python"
LOG=evals/finetune/work/collect.log
mkdir -p evals/finetune/work
models=("$@")
[ ${#models[@]} -eq 0 ] && models=(qwen2.5:7b qwen2.5:32b qwen2.5:14b)
only=()
if [ "${CASES:-all}" = train ]; then
    ids=$("$PY" -c "
import json, sys
sys.path.insert(0, 'evals')
import run
held = set(json.load(open('evals/finetune/split.json'))['heldout'])
print(','.join(c['id'] for c in run.load_cases(run.CASES) if c['id'] not in held))") || exit 1
    only=(--only "$ids")
fi
for m in "${models[@]}"; do
    echo "=== $(date '+%F %T') $m temp=${TEMP:-config} repeat=${REPEAT:-1}" >> "$LOG"
    if [ -n "${TEMP:-}" ]; then export PARORA_TEMPERATURE="$TEMP"; fi
    "$PY" evals/run.py --model "$m" --capture --repeat "${REPEAT:-1}" ${only[@]+"${only[@]}"} >> "$LOG" 2>&1
    rc=$?
    echo "=== $(date '+%F %T') $m exit $rc" >> "$LOG"
done
