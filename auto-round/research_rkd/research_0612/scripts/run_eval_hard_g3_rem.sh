#!/usr/bin/env bash
# Group 3 remainder: LALW+ALS on ifeval + humaneval_plus (drop already done)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=0
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
R0612="$RESULTS_DIR/models"

# Only ifeval and humaneval_plus (drop already checkpointed in g3)
TASKS="ifeval,humaneval_plus"

export CUDA_VISIBLE_DEVICES=$GPU
export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [G3-rem] $*"; }
log "=== Group 3 remainder: LALW+ALS ifeval+humaneval_plus on GPU $GPU ==="

$PY "$EVAL_SCRIPT" \
    --model-spec "lalw_als_pile=${R0612}/lalw_als_pile" \
    --model-spec "lalw_als_arabic=${R0612}/lalw_als_arabic" \
    --model-spec "lalw_als_gsm8k=${R0612}/lalw_als_gsm8k" \
    --tasks "$TASKS" \
    --out-file "$RESULTS_DIR/eval.hard_tasks_g3_rem.json" \
    --batch-size 16 \
    --device cuda:0 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --trust-remote-code \
    --task-by-task \
    --interleave-models-by-task \
    --gen-kwargs "max_gen_toks=512" \
    --allow-missing-fp

log "=== Group 3 remainder DONE ==="
