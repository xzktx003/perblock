#!/usr/bin/env bash
# Parallel seven-task eval for pile or calib checkpoints.
# Usage: run_parallel_eval_model.sh <model_id> <scope> [gpu]
#   scope: pile | calib
set -euo pipefail

MODEL_ID="${1:?model_id}"
SCOPE="${2:?pile|calib}"
GPU="${3:-0}"
MAX_JOBS="${MAX_EVAL_JOBS:-2}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
# shellcheck source=gpu_utils.sh
source "$ROOT/scripts/gpu_utils.sh"
resolve_model "$MODEL_ID"

export CUDA_VISIBLE_DEVICES="$GPU"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
PY="$PY_EVAL"
LOG="$ROOT/logs/parallel_eval_${MODEL_ID}_${SCOPE}_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG" >&2; }

PREP_DIR="$BIT4_DIR/eval_prep"
mkdir -p "$PREP_DIR" "$ROOT/logs"
FP_TRIM="$PREP_DIR/fp_eval_${EVAL_TASKS//,/_}.json"
"$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$EVAL_TASKS" --in-file "$FP_EVAL_SRC" --out-file "$FP_TRIM"

running_evals() {
  running_evals_on_gpu "$GPU" "evaluate_full_tasks.py.*${MODEL_ID}"
}

LAST_LAUNCH_PID=""
launch_eval() {
  local eval_key="$1" model_path="$2" partial="$3" logf="$4" reuse_mse="${5:-}"
  LAST_LAUNCH_PID=""
  if pgrep -f "evaluate_full_tasks.py.*model-spec ${eval_key}=" >/dev/null 2>&1; then
    return 1
  fi
  local reuse_args=(--reuse-fp-results-file "$FP_TRIM")
  if [[ -n "$reuse_mse" && -f "$reuse_mse" ]]; then
    reuse_args+=(--reuse-results-file "$reuse_mse")
  fi
  log "launch $eval_key"
  "$PY" "$EVAL_SCRIPT" --out-file "$partial" "${reuse_args[@]}" --tasks "$EVAL_TASKS" \
    --device cuda:0 --dtype bfloat16 --batch-size "$BATCH_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
    --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" --task-by-task \
    --model-spec "${eval_key}=${model_path}" >> "$logf" 2>&1 &
  LAST_LAUNCH_PID=$!
  return 0
}

PIDS=()
if [[ "$SCOPE" == "pile" ]]; then
  MSE_TRIM="$PREP_DIR/mse_eval_pile_${EVAL_TASKS//,/_}.json"
  MSE_PARTIAL="$BIT4_DIR/eval.partial.w4_mse.json"
  [[ -f "$MSE_PARTIAL" ]] && "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$EVAL_TASKS" --in-file "$MSE_PARTIAL" --out-file "$MSE_TRIM" || true
  JOBS=(
    "w4_loq_abl_tail_a2_mse_last_band_fkl|$MODELS_DIR/abl_tail_a2_mse_last_band_fkl|$BIT4_DIR/eval.partial.w4_loq_abl_tail_a2_mse_last_band_fkl.json|$ROOT/logs/full_eval_${MODEL_ID}_pile_tail_gpu${GPU}.log|$MSE_TRIM"
    "w4_loq_abl_mid_h3_huber|$MODELS_DIR/abl_mid_h3_huber|$BIT4_DIR/eval.partial.w4_loq_abl_mid_h3_huber.json|$ROOT/logs/full_eval_${MODEL_ID}_pile_mid_gpu${GPU}.log|$MSE_TRIM"
    "w4_loq_loq_huber_last_band|$MODELS_DIR/loq_huber_last_band|$BIT4_DIR/eval.partial.w4_loq_loq_huber_last_band.json|$ROOT/logs/full_eval_${MODEL_ID}_pile_loq_gpu${GPU}.log|$MSE_TRIM"
  )
  [[ -f "$MODELS_DIR/mse/config.json" ]] && JOBS=(
    "w4_mse|$MODELS_DIR/mse|$BIT4_DIR/eval.partial.w4_mse.json|$ROOT/logs/full_eval_${MODEL_ID}_pile_mse_gpu${GPU}.log|"
    "${JOBS[@]}"
  )
else
  JOBS=()
  for suffix in gsm8k_math arabic; do
    for variant in mse abl_tail_a2_mse_last_band_fkl abl_mid_h3_huber loq_huber_last_band; do
      if [[ "${SKIP_CALIB_MSE_EVAL:-0}" == "1" && "$variant" == "mse" ]]; then
        continue
      fi
      if [[ "$variant" == "mse" ]]; then
        key="w4_mse_${suffix}"
      else
        key="w4_loq_${suffix}_${variant}"
      fi
      mp="$BIT4_DIR/models_calib_${suffix}/${variant}"
      [[ -f "$mp/config.json" ]] || continue
      partial="$BIT4_DIR/eval.partial.${key}.json"
      logf="$ROOT/logs/full_eval_${MODEL_ID}_${suffix}_${variant}_gpu${GPU}.log"
      mse_partial="$BIT4_DIR/eval.partial.w4_mse_${suffix}.json"
      mse_trim=""
      if [[ -f "$mse_partial" && "$variant" != "mse" ]]; then
        mse_trim="$PREP_DIR/mse_eval_${suffix}_${EVAL_TASKS//,/_}.json"
        "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$EVAL_TASKS" --in-file "$mse_partial" --out-file "$mse_trim" || true
      fi
      JOBS+=("${key}|${mp}|${partial}|${logf}|${mse_trim}")
    done
  done
fi

for entry in "${JOBS[@]}"; do
  IFS='|' read -r key mp partial logf mse_trim <<<"$entry"
  [[ -f "$mp/config.json" ]] || continue
  ne="$(running_evals)"; ne="${ne:-0}"
  while [[ "$ne" -ge "$MAX_JOBS" ]]; do
    sleep 20
    ne="$(running_evals)"; ne="${ne:-0}"
  done
  if launch_eval "$key" "$mp" "$partial" "$logf" "$mse_trim"; then
    PIDS+=("$LAST_LAUNCH_PID")
  fi
done

log "waiting ${#PIDS[@]} eval jobs"
while true; do
  alive=0
  for pid in "${PIDS[@]}"; do
    [[ -z "$pid" ]] && continue
    kill -0 "$pid" 2>/dev/null && alive=$((alive + 1))
  done
  [[ "$alive" -eq 0 ]] && break
  sleep 30
done
log "eval done scope=$SCOPE model=$MODEL_ID"
