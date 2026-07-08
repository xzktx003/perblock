#!/usr/bin/env bash
# Run calib seven-task eval one checkpoint at a time (GPU0). Skips ② MSE (0528 ref).
# Usage: run_calib_eval_sequential.sh [gpu]
set -euo pipefail

GPU="${1:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES="$GPU"
export SKIP_CALIB_MSE_EVAL=1
export MAX_EVAL_JOBS=1

# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"
resolve_model qwen3_8b

LOG="$ROOT/logs/calib_eval_sequential_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
trap '' HUP
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# GPU0: all remaining calib eval (skip if 7/7).
QUEUE=(
  "arabic|abl_mid_h3_huber|w4_loq_arabic_abl_mid_h3_huber"
  "arabic|loq_huber_last_band|w4_loq_arabic_loq_huber_last_band"
)

PREP_DIR="$BIT4_DIR/eval_prep"
mkdir -p "$PREP_DIR"
FP_TRIM="$PREP_DIR/fp_eval_${EVAL_TASKS//,/_}.json"
[[ -f "$FP_TRIM" ]] || "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$EVAL_TASKS" \
  --in-file "$FP_EVAL_SRC" --out-file "$FP_TRIM"

is_complete() {
  local key="$1" partial="$2"
  [[ -f "$partial" ]] || return 1
  "$PY" - <<PY
import json, sys
from pathlib import Path
tasks = "${EVAL_TASKS}".split(",")
d = json.loads(Path("$partial").read_text())
tm = d.get("results", {}).get("$key", {}).get("task_metrics", {})
sys.exit(0 if all(t in tm for t in tasks) else 1)
PY
}

run_one() {
  local suffix="$1" variant="$2" key="$3"
  local mp="$BIT4_DIR/models_calib_${suffix}/${variant}"
  local partial="$BIT4_DIR/eval.partial.${key}.json"
  local logf="$ROOT/logs/full_eval_${MODEL_ID}_${suffix}_${variant}_gpu${GPU}.log"
  [[ -f "$mp/config.json" ]] || { log "skip $key (no ckpt)"; return 0; }
  if is_complete "$key" "$partial"; then
    log "skip $key (7/7)"
    return 0
  fi
  local reuse_args=(--reuse-fp-results-file "$FP_TRIM")
  log "eval $key -> $mp"
  "$PY" "$EVAL_SCRIPT" --out-file "$partial" "${reuse_args[@]}" --tasks "$EVAL_TASKS" \
    --device cuda:0 --dtype bfloat16 --batch-size "${BATCH_SIZE:-16}" \
    --max-batch-size "${MAX_BATCH_SIZE:-32}" --trust-remote-code \
    --transformers-src "$TRANSFORMERS_SRC" --task-by-task \
    --model-spec "${key}=${mp}" >> "$logf" 2>&1
  log "done $key"
}

log "calib sequential eval start gpu=$GPU (skip MSE)"
for entry in "${QUEUE[@]}"; do
  IFS='|' read -r suffix variant key <<<"$entry"
  run_one "$suffix" "$variant" "$key"
done
log "calib sequential eval finished"
