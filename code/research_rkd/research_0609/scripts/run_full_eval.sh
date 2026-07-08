#!/usr/bin/env bash
set -euo pipefail

NAME="${1:?variant name}"
GPU="${2:-0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODEL_PATH="$ROOT/results/qwen3_8b/bit4/models/${NAME}"
EVAL_KEY="w4_loq_${NAME}"
PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.${EVAL_KEY}.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval.json"
MSE_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
LOG="$ROOT/logs/full_eval_${NAME}_gpu${GPU}.log"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"
TASKS="$EVAL_TASKS"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"

FP_SRC="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/fp_eval.json"
PREP_DIR="$ROOT/results/qwen3_8b/bit4/eval_prep"
mkdir -p "$PREP_DIR"
FP_TRIM="$PREP_DIR/fp_eval_${TASKS//,/_}.json"
MSE_TRIM="$PREP_DIR/mse_eval_${TASKS//,/_}.json"
"$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" --in-file "$FP_SRC" --out-file "$FP_TRIM"
"$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" --in-file "$MSE_EVAL" --out-file "$MSE_TRIM"

EARLY="$ROOT/results/qwen3_8b/bit4/eval.partial.early.${EVAL_KEY}.json"
if [[ ! -f "$PARTIAL" && -f "$EARLY" ]]; then
  cp "$EARLY" "$PARTIAL"
fi
# Normalize on-disk partial to seven-task list (evaluator reloads --out-file if present).
if [[ -f "$PARTIAL" ]]; then
  "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" --in-file "$PARTIAL" --out-file "$PARTIAL"
fi

REUSE_ARGS=(--reuse-fp-results-file "$FP_TRIM")
REUSE_ARGS+=(--reuse-results-file "$MSE_TRIM")

"$PY" "$EVAL" \
  --out-file "$PARTIAL" \
  "${REUSE_ARGS[@]}" \
  --tasks "$TASKS" \
  --device cuda:0 --dtype bfloat16 --batch-size "$BATCH_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "${EVAL_KEY}=${MODEL_PATH}" \
  2>&1 | tee "$LOG"
