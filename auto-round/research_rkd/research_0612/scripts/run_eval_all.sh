#!/usr/bin/env bash
# Evaluate all quantized models (research_0612) — GPU 7 only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
MODELS_DIR="$RESULTS_DIR/models"

EVAL_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

export CUDA_VISIBLE_DEVICES=$GPU

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

evaluate() {
    local name="$1"
    local model_dir="$MODELS_DIR/$name"
    local out_json="$RESULTS_DIR/eval.${name}.json"
    if [[ -f "$out_json" ]]; then
        log "SKIP eval $name (exists)"
        return 0
    fi
    if [[ ! -d "$model_dir" ]]; then
        log "ERROR: model not found $model_dir"
        return 1
    fi
    log "START eval: $name"
    $PY "$EVAL_SCRIPT" \
        --model-spec "${name}=${model_dir}" \
        --tasks "$EVAL_TASKS" \
        --out-file "$out_json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --allow-missing-fp
    log "DONE eval: $name"
}

for name in lalw_pile als_pile lalw_als_pile \
            lalw_arabic als_arabic lalw_als_arabic \
            lalw_gsm8k lalw_als_gsm8k; do
    evaluate "$name" || log "FAILED: $name"
done

log "=== ALL EVALUATIONS DONE ==="
