#!/usr/bin/env bash
# Evaluate all Qwen3.5-9B quantized models on standard 7 tasks + 3 hard tasks
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

MODEL_FP=/data01/datasets/Qwen3.5-9B
RESULTS_DIR="$ROOT/results/qwen3.5_9b/bit4"
MODELS_DIR="$RESULTS_DIR/models"

STANDARD_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"
HARD_TASKS="drop,ifeval,humaneval_plus"

export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

eval_group() {
    local gpu=$1 out_file=$2 tasks=$3
    shift 3
    local model_specs=("$@")

    log "START eval group: $out_file (GPU $gpu, tasks: $tasks)"
    local cmd_args=""
    for spec in "${model_specs[@]}"; do
        cmd_args="$cmd_args --model-spec $spec"
    done

    CUDA_VISIBLE_DEVICES=$gpu $PY "$EVAL_SCRIPT" \
        $cmd_args \
        --tasks "$tasks" \
        --out-file "$out_file" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --gen-kwargs "max_gen_toks=512" \
        --allow-missing-fp
    log "DONE eval group: $out_file"
}

# Standard 7 tasks - GPU 0: FP + MSE (3 calib)
eval_standard_g1() {
    eval_group 0 "$RESULTS_DIR/eval.standard_g1.json" "$STANDARD_TASKS" \
        "fp=$MODEL_FP" \
        "mse_pile=$MODELS_DIR/mse_pile" \
        "mse_arabic=$MODELS_DIR/mse_arabic" \
        "mse_gsm8k=$MODELS_DIR/mse_gsm8k"
}

# Standard 7 tasks - GPU 7: LOQ (3 calib) + LALW+ALS (3 calib)
eval_standard_g2() {
    eval_group 7 "$RESULTS_DIR/eval.standard_g2.json" "$STANDARD_TASKS" \
        "loq_pile=$MODELS_DIR/loq_pile" \
        "loq_arabic=$MODELS_DIR/loq_arabic" \
        "loq_gsm8k=$MODELS_DIR/loq_gsm8k" \
        "lalw_als_pile=$MODELS_DIR/lalw_als_pile" \
        "lalw_als_arabic=$MODELS_DIR/lalw_als_arabic" \
        "lalw_als_gsm8k=$MODELS_DIR/lalw_als_gsm8k"
}

# Hard 3 tasks - GPU 0: FP + MSE (3 calib) + LALW+ALS (3 calib) = 7 models
# Rebalanced: GPU 0 gets more models because it finishes standard eval ~22h sooner
eval_hard_g1() {
    eval_group 0 "$RESULTS_DIR/eval.hard_g1.json" "$HARD_TASKS" \
        "fp=$MODEL_FP" \
        "mse_pile=$MODELS_DIR/mse_pile" \
        "mse_arabic=$MODELS_DIR/mse_arabic" \
        "mse_gsm8k=$MODELS_DIR/mse_gsm8k" \
        "lalw_als_pile=$MODELS_DIR/lalw_als_pile" \
        "lalw_als_arabic=$MODELS_DIR/lalw_als_arabic" \
        "lalw_als_gsm8k=$MODELS_DIR/lalw_als_gsm8k"
}

# Hard 3 tasks - GPU 7: LOQ (3 calib) = 3 models
# Rebalanced: GPU 7 finishes standard eval much later, so gets fewer hard models
eval_hard_g2() {
    eval_group 7 "$RESULTS_DIR/eval.hard_g2.json" "$HARD_TASKS" \
        "loq_pile=$MODELS_DIR/loq_pile" \
        "loq_arabic=$MODELS_DIR/loq_arabic" \
        "loq_gsm8k=$MODELS_DIR/loq_gsm8k"
}

"$@"
