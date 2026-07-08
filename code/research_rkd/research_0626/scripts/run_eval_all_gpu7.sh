#!/usr/bin/env bash
# Sequentially evaluate all SimSelect-LOQ models on GPU 7 only (research_0626).
#
# Runs the 7 standard tasks then the 2 hard tasks for each of pile/arabic/gsm8k,
# in order, on GPU 7. Uses --allow-missing-fp so per-task checkpoints are written
# (the eval script otherwise skips checkpointing when no fp model is present).
# Re-runnable: pending_tasks_for_model skips already-completed tasks.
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

STANDARD_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"
HARD_TASKS="ifeval,humaneval_plus"

export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

eval_model() {
    local name="$1" tasks="$2" out_suffix="$3"
    local model_dir="$MODELS_DIR/$name"
    local out_json="$RESULTS_DIR/eval.${out_suffix}.${name}.json"
    local log_file="$LOGS_DIR/eval.${out_suffix}.${name}.log"
    if [[ ! -d "$model_dir" ]]; then
        log "ERROR: model dir not found: $model_dir"
        return 1
    fi
    log "Evaluating: $name on [$tasks] (GPU=$GPU) -> $out_json"
    CUDA_VISIBLE_DEVICES=$GPU $PY "$EVAL_SCRIPT" \
        --model-spec "${name}=${model_dir}" \
        --tasks "$tasks" \
        --out-file "$out_json" \
        --batch-size 16 --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code --task-by-task \
        --allow-missing-fp \
        --gen-kwargs "max_gen_toks=512" \
        > "$log_file" 2>&1
    log "Done: $name [$tasks]"
}

# Standard 7 tasks for all three calib sets
for name in simselect_pile simselect_arabic simselect_gsm8k; do
    eval_model "$name" "$STANDARD_TASKS" "std" || log "WARN: $name standard eval failed"
done

# Hard tasks for all three calib sets
for name in simselect_pile simselect_arabic simselect_gsm8k; do
    eval_model "$name" "$HARD_TASKS" "hard" || log "WARN: $name hard eval failed"
done

log "=== ALL EVALS DONE (GPU $GPU) ==="
