#!/usr/bin/env bash
# Evaluate hard tasks (drop, ifeval, humaneval_plus) on FP + 9 quantized models
# Purpose: test whether W4-MSE degrades more than LALW+ALS under distribution shift
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
OUT_FILE="$RESULTS_DIR/eval.hard_tasks.json"

# Models from research_0609
R0609="$WORKSPACE/research_rkd/research_0609/results/qwen3_8b/bit4"
# Models from research_0612
R0612="$RESULTS_DIR/models"

HARD_TASKS="drop,ifeval,humaneval_plus"

export CUDA_VISIBLE_DEVICES=$GPU
export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== Hard Tasks Evaluation Pipeline ==="
log "Tasks: $HARD_TASKS"
log "Output: $OUT_FILE"

$PY "$EVAL_SCRIPT" \
    --model-spec "fp=/data01/datasets/Qwen3-8B" \
    --model-spec "w4_mse_pile=${R0609}/models/mse" \
    --model-spec "w4_mse_arabic=${R0609}/models_calib_arabic/mse" \
    --model-spec "w4_mse_gsm8k=${R0609}/models_calib_gsm8k_math/mse" \
    --model-spec "loq_pile=${R0609}/models/loq_huber_last_band" \
    --model-spec "loq_arabic=${R0609}/models_calib_arabic/loq_huber_last_band" \
    --model-spec "loq_gsm8k=${R0609}/models_calib_gsm8k_math/loq_huber_last_band" \
    --model-spec "lalw_als_pile=${R0612}/lalw_als_pile" \
    --model-spec "lalw_als_arabic=${R0612}/lalw_als_arabic" \
    --model-spec "lalw_als_gsm8k=${R0612}/lalw_als_gsm8k" \
    --tasks "$HARD_TASKS" \
    --out-file "$OUT_FILE" \
    --batch-size 16 \
    --device cuda:0 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --trust-remote-code \
    --task-by-task \
    --interleave-models-by-task \
    --gen-kwargs "max_gen_toks=512" \
    --allow-missing-fp

log "=== ALL HARD TASK EVALUATIONS DONE ==="
