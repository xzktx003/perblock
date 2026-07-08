#!/usr/bin/env bash
# Probe degradation: evaluate FP and W4-MSE on candidate high-degradation tasks
# GPU 7, calib_bench env
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
FP_MODEL=/data01/datasets/Qwen3-8B
W4_MSE_MODEL="$WORKSPACE/research_rkd/research_0609/results/qwen3_8b/bit4/models/mse"
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results"
mkdir -p "$RESULTS_DIR"

PROBE_TASKS="hellaswag,winogrande,boolq"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

export CUDA_VISIBLE_DEVICES=$GPU

# Evaluate FP on probe tasks
if [[ ! -f "$RESULTS_DIR/fp_probe.json" ]]; then
    log "Evaluating FP on probe tasks: $PROBE_TASKS"
    $PY "$EVAL_SCRIPT" \
        --model-spec "fp=$FP_MODEL" \
        --tasks "$PROBE_TASKS" \
        --out-file "$RESULTS_DIR/fp_probe.json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --allow-missing-fp
else
    log "FP probe already done"
fi

# Evaluate W4-MSE on probe tasks
if [[ ! -f "$RESULTS_DIR/w4_mse_probe.json" ]]; then
    log "Evaluating W4-MSE on probe tasks: $PROBE_TASKS"
    $PY "$EVAL_SCRIPT" \
        --model-spec "w4_mse=$W4_MSE_MODEL" \
        --reuse-fp-results-file "$RESULTS_DIR/fp_probe.json" \
        --tasks "$PROBE_TASKS" \
        --out-file "$RESULTS_DIR/w4_mse_probe.json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task
else
    log "W4-MSE probe already done"
fi

# Report gaps
log "=== Degradation Summary ==="
$PY -c "
import json, sys

fp_path = '$RESULTS_DIR/fp_probe.json'
w4_path = '$RESULTS_DIR/w4_mse_probe.json'

try:
    fp = json.load(open(fp_path))
    w4 = json.load(open(w4_path))
except Exception as e:
    print(f'Error loading results: {e}')
    sys.exit(0)

fp_m = fp['results'].get('fp', {}).get('task_metrics', {})
w4_key = [k for k in w4['results'].keys() if k != 'fp'][0] if len(w4['results']) > 1 else list(w4['results'].keys())[0]
w4_m = w4['results'].get(w4_key, {}).get('task_metrics', {})

print(f\"{'Task':25s} | {'FP':>6s} | {'W4-MSE':>6s} | {'Gap':>7s} | {'Gap%':>6s}\")
print('-' * 60)
for task in sorted(set(fp_m.keys()) | set(w4_m.keys())):
    fp_s = fp_m.get(task, {}).get('primary_score')
    w4_s = w4_m.get(task, {}).get('primary_score')
    if fp_s is not None and w4_s is not None:
        gap = fp_s - w4_s
        print(f'{task:25s} | {fp_s:.4f} | {w4_s:.4f} | {gap:+.4f} | {gap*100:+.2f}%')
    elif fp_s is not None:
        print(f'{task:25s} | {fp_s:.4f} | —      |        |')
    elif w4_s is not None:
        print(f'{task:25s} | —      | {w4_s:.4f} |        |')
"
