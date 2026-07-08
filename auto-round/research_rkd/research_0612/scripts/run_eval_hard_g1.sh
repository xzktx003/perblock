#!/usr/bin/env bash
# Group 1: FP + w4_mse (3 calib sets)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
R0609="$WORKSPACE/research_rkd/research_0609/results/qwen3_8b/bit4"

HARD_TASKS="drop,ifeval,humaneval_plus"

export CUDA_VISIBLE_DEVICES=$GPU
export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [G1] $*"; }
log "=== Group 1: FP + W4-MSE ==="

$PY "$EVAL_SCRIPT" \
    --model-spec "fp=/data01/datasets/Qwen3-8B" \
    --model-spec "w4_mse_pile=${R0609}/models/mse" \
    --model-spec "w4_mse_arabic=${R0609}/models_calib_arabic/mse" \
    --model-spec "w4_mse_gsm8k=${R0609}/models_calib_gsm8k_math/mse" \
    --tasks "$HARD_TASKS" \
    --out-file "$RESULTS_DIR/eval.hard_tasks_g1.json" \
    --batch-size 8 \
    --device cuda:0 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --trust-remote-code \
    --task-by-task \
    --interleave-models-by-task \
    --gen-kwargs "max_gen_toks=512" \
    --allow-missing-fp

log "=== Group 1 DONE ==="
