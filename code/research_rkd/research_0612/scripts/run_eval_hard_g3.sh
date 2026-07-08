#!/usr/bin/env bash
# Group 3: LALW+ALS (3 calib sets)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
R0612="$RESULTS_DIR/models"

HARD_TASKS="drop,ifeval,humaneval_plus"

export CUDA_VISIBLE_DEVICES=$GPU
export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [G3] $*"; }
log "=== Group 3: LALW+ALS ==="

$PY "$EVAL_SCRIPT" \
    --model-spec "lalw_als_pile=${R0612}/lalw_als_pile" \
    --model-spec "lalw_als_arabic=${R0612}/lalw_als_arabic" \
    --model-spec "lalw_als_gsm8k=${R0612}/lalw_als_gsm8k" \
    --tasks "$HARD_TASKS" \
    --out-file "$RESULTS_DIR/eval.hard_tasks_g3.json" \
    --batch-size 8 \
    --device cuda:0 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --trust-remote-code \
    --task-by-task \
    --interleave-models-by-task \
    --gen-kwargs "max_gen_toks=512" \
    --allow-missing-fp

log "=== Group 3 DONE ==="
