#!/usr/bin/env bash
# Group 2 remainder: LOQ on ifeval + humaneval_plus (drop already done)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=0
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
R0609="$WORKSPACE/research_rkd/research_0609/results/qwen3_8b/bit4"

# Only ifeval and humaneval_plus (drop already checkpointed in g2)
TASKS="ifeval,humaneval_plus"

export CUDA_VISIBLE_DEVICES=$GPU
export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [G2-rem] $*"; }
log "=== Group 2 remainder: LOQ ifeval+humaneval_plus on GPU $GPU ==="

$PY "$EVAL_SCRIPT" \
    --model-spec "loq_pile=${R0609}/models/loq_huber_last_band" \
    --model-spec "loq_arabic=${R0609}/models_calib_arabic/loq_huber_last_band" \
    --model-spec "loq_gsm8k=${R0609}/models_calib_gsm8k_math/loq_huber_last_band" \
    --tasks "$TASKS" \
    --out-file "$RESULTS_DIR/eval.hard_tasks_g2_rem.json" \
    --batch-size 16 \
    --device cuda:0 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --trust-remote-code \
    --task-by-task \
    --interleave-models-by-task \
    --gen-kwargs "max_gen_toks=512" \
    --allow-missing-fp

log "=== Group 2 remainder DONE ==="
