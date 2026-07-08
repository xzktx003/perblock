#!/usr/bin/env bash
# Evaluate simselect_gsm8k on GPU 7 AFTER simselect_arabic finishes (research_0626).
# This avoids colliding with the GPU-0 simselect_pile eval and the GPU-7 arabic eval.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"
RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
LOGS_DIR="$ROOT/logs"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Wait for the arabic eval (pid file) to finish before starting gsm8k on GPU 7.
AR_PID_FILE="$LOGS_DIR/pid.simselect_arabic_eval"
if [[ -f "$AR_PID_FILE" ]]; then
    AR_PID=$(cat "$AR_PID_FILE")
    log "Waiting for simselect_arabic eval (pid=$AR_PID) on GPU 7..."
    while kill -0 "$AR_PID" 2>/dev/null; do sleep 30; done
    log "simselect_arabic eval finished."
fi

name="simselect_gsm8k"
model_dir="$RESULTS_DIR/models/$name"
out_json="$RESULTS_DIR/eval.${name}.json"
log_file="$LOGS_DIR/eval.${name}.log"
if [[ -f "$out_json" ]]; then
    log "SKIP eval $name (already exists)"
    exit 0
fi
log "Evaluating: $name on [$TASKS] (GPU=$GPU)"
CUDA_VISIBLE_DEVICES=$GPU $PY "$EVAL_SCRIPT" \
    --model-spec "${name}=${model_dir}" \
    --tasks "$TASKS" \
    --out-file "$out_json" \
    --batch-size 16 --device cuda:0 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --trust-remote-code --task-by-task \
    > "$log_file" 2>&1
log "=== gsm8k eval DONE ==="
