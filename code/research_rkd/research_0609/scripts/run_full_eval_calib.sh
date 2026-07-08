#!/usr/bin/env bash
# Seven-task downstream eval for a calib-robustness checkpoint.
# Usage: run_full_eval_calib.sh <calib_suffix> <variant_name> [gpu]
#   calib_suffix: gsm8k_math | arabic
#   variant_name: mse | abl_tail_a2_mse_last_band_fkl | abl_mid_h3_huber | loq_huber_last_band
set -euo pipefail

CALIB_SUFFIX="${1:?calib suffix}"
NAME="${2:?variant name}"
GPU="${3:-0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
# Downstream eval needs lm_eval (available in calib_bench, not xhquant_22).
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODELS_DIR="$ROOT/results/qwen3_8b/bit4/models_calib_${CALIB_SUFFIX}"
MODEL_PATH="$MODELS_DIR/${NAME}"

if [[ "$NAME" == "mse" ]]; then
  EVAL_KEY="w4_mse_${CALIB_SUFFIX}"
else
  EVAL_KEY="w4_loq_${CALIB_SUFFIX}_${NAME}"
fi

PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.${EVAL_KEY}.json"
LOG="$ROOT/logs/full_eval_${CALIB_SUFFIX}_${NAME}_gpu${GPU}.log"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"
TASKS="$EVAL_TASKS"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"

FP_SRC="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/fp_eval.json"
PREP_DIR="$ROOT/results/qwen3_8b/bit4/eval_prep"
mkdir -p "$PREP_DIR"
FP_TRIM="$PREP_DIR/fp_eval_${TASKS//,/_}.json"
"$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" --in-file "$FP_SRC" --out-file "$FP_TRIM"

# Reuse pile-10k MSE only for the first variant eval in a calib group if partial empty.
MSE_PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.w4_mse_${CALIB_SUFFIX}.json"
if [[ -f "$MSE_PARTIAL" ]]; then
  MSE_TRIM="$PREP_DIR/mse_eval_${CALIB_SUFFIX}_${TASKS//,/_}.json"
  "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" --in-file "$MSE_PARTIAL" --out-file "$MSE_TRIM"
else
  MSE_TRIM=""
fi

if [[ -f "$PARTIAL" ]]; then
  "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" --in-file "$PARTIAL" --out-file "$PARTIAL"
fi

REUSE_ARGS=(--reuse-fp-results-file "$FP_TRIM")
if [[ -n "$MSE_TRIM" && "$NAME" != "mse" ]]; then
  REUSE_ARGS+=(--reuse-results-file "$MSE_TRIM")
fi

"$PY" "$EVAL" \
  --out-file "$PARTIAL" \
  "${REUSE_ARGS[@]}" \
  --tasks "$TASKS" \
  --device cuda:0 --dtype bfloat16 --batch-size "$BATCH_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "${EVAL_KEY}=${MODEL_PATH}" \
  2>&1 | tee "$LOG"
