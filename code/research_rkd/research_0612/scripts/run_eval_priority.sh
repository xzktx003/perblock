#!/usr/bin/env bash
# Priority evaluation: Run only high-degradation tasks for Arabic models first
# This gives us the key data-shift comparison results faster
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

# Priority tasks: those showing >2% degradation under Arabic calibration
PRIORITY_TASKS="agieval,bbh,arc_challenge"
# Full tasks for completion
FULL_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

export CUDA_VISIBLE_DEVICES=$GPU

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

evaluate() {
    local name="$1"
    local tasks="$2"
    local suffix="${3:-}"
    local model_dir="$MODELS_DIR/$name"
    local out_json="$RESULTS_DIR/eval.${name}${suffix}.json"
    if [[ -f "$out_json" ]]; then
        log "SKIP eval $name (exists: $out_json)"
        return 0
    fi
    if [[ ! -d "$model_dir" ]]; then
        log "ERROR: model not found $model_dir"
        return 1
    fi
    log "START eval: $name [tasks=$tasks]"
    $PY "$EVAL_SCRIPT" \
        --model-spec "${name}=${model_dir}" \
        --tasks "$tasks" \
        --out-file "$out_json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --allow-missing-fp
    log "DONE eval: $name"
}

# Phase 1: Priority Arabic evaluations (key degradation tasks)
log "=== Priority: Arabic models on degradation tasks ==="
for name in lalw_arabic als_arabic lalw_als_arabic; do
    evaluate "$name" "$PRIORITY_TASKS" ".priority" || log "FAILED: $name"
done

# Phase 2: Priority pile evaluations
log "=== Priority: Pile models on degradation tasks ==="
for name in als_pile lalw_als_pile; do
    evaluate "$name" "$PRIORITY_TASKS" ".priority" || log "FAILED: $name"
done

# Phase 3: Full evaluations for remaining models
log "=== Full: Remaining models ==="
for name in lalw_pile als_pile lalw_als_pile \
            lalw_arabic als_arabic lalw_als_arabic \
            lalw_gsm8k lalw_als_gsm8k; do
    evaluate "$name" "$FULL_TASKS" || log "FAILED: $name"
done

log "=== ALL PRIORITY EVALUATIONS DONE ==="
