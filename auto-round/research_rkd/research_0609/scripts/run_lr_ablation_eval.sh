#!/usr/bin/env bash
# LR ablation downstream eval (4 representative tasks by default).
# Usage: run_lr_ablation_eval.sh [gpu] [middle_peak]
#   LR_CALIB_SET=pile|arabic  (default pile)
set -euo pipefail

GPU="${1:-0}"
FILTER_MIDDLE="${2:-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
# shellcheck source=lib_lr_ablation.sh
source "$ROOT/scripts/lib_lr_ablation.sh"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"
resolve_model qwen3_8b

CALIB_SET="${LR_CALIB_SET:-pile}"
TASKS="${LR_EVAL_TASKS:-agieval,mmlu,gsm8k,bbh}"

export CUDA_VISIBLE_DEVICES="$GPU"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
LOG="$ROOT/logs/lr_ablation_eval_${CALIB_SET}_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

eval_one() {
  local middle="$1" variant="$2" key="$3" models="$4"
  local bit4 partial logf
  bit4="$(lr_ablation_bit4 "$middle")"
  partial="$bit4/eval.partial.${key}.json"
  logf="$ROOT/logs/lr_ablation_eval_${CALIB_SET}_${middle}_${variant}_gpu${GPU}.log"
  [[ -f "$models/$variant/config.json" ]] || { log "skip $key (no ckpt)"; return 0; }
  if [[ -f "$partial" ]]; then
    if "$PY" - <<PY
import json, sys
from pathlib import Path
tasks = "${TASKS}".split(",")
d = json.loads(Path("$partial").read_text())
tm = d.get("results", {}).get("$key", {}).get("task_metrics", {})
sys.exit(0 if all(t in tm for t in tasks) else 1)
PY
    then
      log "skip $key (tasks done)"
      return 0
    fi
  fi
  local fp_trim="$bit4/eval_prep/fp_eval_${TASKS//,/_}.json"
  mkdir -p "$bit4/eval_prep"
  [[ -f "$fp_trim" ]] || "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" \
    --in-file "$FP_EVAL_SRC" --out-file "$fp_trim"
  log "eval $key calib=$CALIB_SET middle_lr=$middle tasks=$TASKS"
  "$PY" "$EVAL_SCRIPT" --out-file "$partial" --reuse-fp-results-file "$fp_trim" \
    --tasks "$TASKS" --device cuda:0 --dtype bfloat16 \
    --batch-size "$BATCH_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
    --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" --task-by-task \
    --model-spec "${key}=${models}/${variant}" >> "$logf" 2>&1
}

run_middle() {
  local middle="$1" models key tag
  tag="$(lr_ablation_tag "$middle")"
  if [[ "$CALIB_SET" == "arabic" ]]; then
    models="$(lr_ablation_models_arabic "$middle")"
    key="w4_loq_arabic_${tag}"
  else
    models="$(lr_ablation_models "$middle")"
    key="w4_loq_${tag}"
  fi
  if [[ "${LR_LOQ_ONLY:-0}" == "1" ]]; then
    eval_one "$middle" loq_huber_last_band "$key" "$models"
    return 0
  fi
  eval_one "$middle" mse "w4_mse_${tag}" "$models"
  eval_one "$middle" loq_huber_last_band "w4_loq_${tag}" "$models"
}

PEAKS=("${LR_MIDDLE_PEAKS[@]}")
[[ -n "$FILTER_MIDDLE" ]] && PEAKS=("$FILTER_MIDDLE")

if [[ "${SKIP_ARABIC_MAIN_EVAL:-0}" != "1" && "$CALIB_SET" == "pile" ]]; then
  if pgrep -f 'evaluate_full_tasks.py.*w4_loq_arabic_loq_huber_last_band=' >/dev/null 2>&1; then
    log "skip Arabic ⑤ main eval (already running elsewhere)"
  else
    log "Arabic ⑤ main calib eval (7 tasks) before LR ablation eval"
    bash "$ROOT/scripts/run_calib_eval_one.sh" "$GPU" arabic loq_huber_last_band \
      w4_loq_arabic_loq_huber_last_band >> "$LOG" 2>&1 || log "WARN arabic main loq eval"
  fi
fi

log "LR ablation eval calib=$CALIB_SET gpu=$GPU tasks=$TASKS"
for middle in "${PEAKS[@]}"; do
  run_middle "$middle"
done
log "LR ablation eval done calib=$CALIB_SET"
