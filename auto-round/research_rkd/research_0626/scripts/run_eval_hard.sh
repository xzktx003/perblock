#!/usr/bin/env bash
# Evaluate SimSelect-LOQ + baselines on hard tasks: ifeval, humaneval_plus (research_0626).
#
# Reuses W4-MSE / LOQ / LALW+ALS hard-task results from research_0612; only
# SimSelect-LOQ models (pile / arabic / gsm8k) are freshly evaluated here.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=${1:-7}
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
MODELS_DIR="$RESULTS_DIR/models"
LOGS_DIR="$ROOT/logs"
mkdir -p "$LOGS_DIR"

HARD_TASKS="ifeval,humaneval_plus"
# NOTE: no --reuse-fp-results-file (0609 fp_eval task list mismatch); FP values
# are hardcoded in collect_results.py from the 0612 report.

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

export CUDA_VISIBLE_DEVICES=$GPU
export HF_ALLOW_CODE_EVAL=1

evaluate_one() {
    local name="$1"
    local model_dir="$MODELS_DIR/$name"
    local out_json="$RESULTS_DIR/eval.hard.${name}.json"
    local log_file="$LOGS_DIR/eval.hard.${name}.log"
    if [[ -f "$out_json" ]]; then
        log "SKIP hard eval $name (already exists: $out_json)"
        return 0
    fi
    if [[ ! -d "$model_dir" ]]; then
        log "ERROR: model dir not found: $model_dir"
        return 1
    fi
    log "Hard-evaluating: $name on [$HARD_TASKS] (GPU=$GPU) -> log $log_file"
    $PY "$EVAL_SCRIPT" \
        --model-spec "${name}=${model_dir}" \
        --tasks "$HARD_TASKS" \
        --out-file "$out_json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --gen-kwargs "max_gen_toks=512" \
        --allow-missing-fp \
        > "$log_file" 2>&1
}

for name in simselect_pile simselect_arabic simselect_gsm8k; do
    evaluate_one "$name" || true
done
log "=== HARD EVAL DONE ==="
