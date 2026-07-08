#!/usr/bin/env bash
# Evaluate a single SimSelect-LOQ model (std + hard) on a given GPU.
# Usage: run_eval_one.sh <model_name> <gpu>
# e.g.   run_eval_one.sh simselect_pile 7
set -euo pipefail

NAME="${1:?model name required}"
GPU="${2:?gpu index required}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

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
        log "ERROR: model dir not found: $model_dir"; return 1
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

eval_model "$NAME" "$STANDARD_TASKS" "std" || log "WARN: $NAME standard eval failed"
eval_model "$NAME" "$HARD_TASKS" "hard" || log "WARN: $NAME hard eval failed"
log "=== $NAME ALL EVALS DONE (GPU $GPU) ==="
