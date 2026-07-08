#!/usr/bin/env bash
# Parallel LR ablation eval on one GPU (pile + arabic, 4 tasks each).
# Keeps up to MAX_EVAL_JOBS eval processes running until all peaks done.
# Usage: MAX_EVAL_JOBS=3 bash scripts/run_lr_ablation_eval_parallel.sh [gpu]
set -euo pipefail

GPU="${1:-0}"
MAX_JOBS="${MAX_EVAL_JOBS:-3}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
# shellcheck source=lib_lr_ablation.sh
source "$ROOT/scripts/lib_lr_ablation.sh"
# shellcheck source=gpu_utils.sh
source "$ROOT/scripts/gpu_utils.sh"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"
resolve_model qwen3_8b

export CUDA_VISIBLE_DEVICES="$GPU"
export LR_LOQ_ONLY=1
export BATCH_SIZE="${BATCH_SIZE:-12}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-24}"
TASKS="${LR_EVAL_TASKS:-agieval,mmlu,gsm8k,bbh}"
LOG="$ROOT/logs/lr_ablation_eval_parallel_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
LOCKFILE="$ROOT/logs/lr_ablation_eval_parallel.lock"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG" >&2; }

running_evals() {
  running_evals_on_gpu "$GPU" "evaluate_full_tasks.py"
}

pending_tasks() {
  local partial="$1" key="$2"
  [[ -f "$partial" ]] || { echo "$TASKS"; return; }
  "$PY" - <<PY
import json
from pathlib import Path
tasks = "${TASKS}".split(",")
d = json.loads(Path("$partial").read_text())
tm = d.get("results", {}).get("$key", {}).get("task_metrics", {})
missing = [t for t in tasks if t not in tm]
print(",".join(missing) if missing else "")
PY
}

job_done() {
  local partial="$1" key="$2"
  [[ -n "$(pending_tasks "$partial" "$key")" ]] && return 1
  return 0
}

LAST_LAUNCH_PID=""
launch_one() {
  local calib_set="$1" middle="$2" key="$3" models="$4"
  local bit4 partial logf remain
  LAST_LAUNCH_PID=""
  bit4="$(lr_ablation_bit4 "$middle")"
  partial="$bit4/eval.partial.${key}.json"
  logf="$ROOT/logs/lr_ablation_eval_${calib_set}_${middle}_parallel_gpu${GPU}.log"
  [[ -f "$models/loq_huber_last_band/config.json" ]] || return 1
  job_done "$partial" "$key" && { log "skip $key (4/4)"; return 1; }
  if pgrep -f "evaluate_full_tasks.py.*model-spec ${key}=" >/dev/null 2>&1; then
    return 1
  fi
  remain="$(pending_tasks "$partial" "$key")"
  [[ -n "$remain" ]] || return 1
  local fp_trim="$bit4/eval_prep/fp_eval_${TASKS//,/_}.json"
  mkdir -p "$bit4/eval_prep"
  [[ -f "$fp_trim" ]] || "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$TASKS" \
    --in-file "$FP_EVAL_SRC" --out-file "$fp_trim"
  log "launch $key calib=$calib_set middle=$middle remain=$remain"
  "$PY" "$EVAL_SCRIPT" --out-file "$partial" --reuse-fp-results-file "$fp_trim" \
    --tasks "$remain" --device cuda:0 --dtype bfloat16 \
    --batch-size "$BATCH_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
    --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" --task-by-task \
    --model-spec "${key}=${models}/loq_huber_last_band" >> "$logf" 2>&1 &
  LAST_LAUNCH_PID=$!
  return 0
}

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  log "parallel LR eval lock held — exit"
  exit 0
fi

PENDING=()
for middle in "${LR_MIDDLE_PEAKS[@]}"; do
  tag="$(lr_ablation_tag "$middle")"
  PENDING+=("pile|${middle}|w4_loq_${tag}|$(lr_ablation_models "$middle")")
  PENDING+=("arabic|${middle}|w4_loq_arabic_${tag}|$(lr_ablation_models_arabic "$middle")")
done

declare -A PID_LABEL=()
log "parallel LR eval gpu=$GPU max_jobs=$MAX_JOBS tasks=$TASKS pending=${#PENDING[@]}"

while [[ ${#PENDING[@]} -gt 0 || ${#PID_LABEL[@]} -gt 0 ]]; do
  for pid in "${!PID_LABEL[@]}"; do
    kill -0 "$pid" 2>/dev/null && continue
    if wait "$pid" 2>/dev/null; then
      log "OK ${PID_LABEL[$pid]}"
    else
      log "FAILED ${PID_LABEL[$pid]}"
    fi
    unset 'PID_LABEL[$pid]'
  done

  ne="$(running_evals)"; ne="${ne:-0}"
  launched=0
  NEXT=()
  for entry in "${PENDING[@]}"; do
    [[ "$ne" -lt "$MAX_JOBS" && "$launched" -eq 0 ]] || { NEXT+=("$entry"); continue; }
    IFS='|' read -r calib_set middle key models <<<"$entry"
    bit4="$(lr_ablation_bit4 "$middle")"
    partial="$bit4/eval.partial.${key}.json"
    if job_done "$partial" "$key"; then
      continue
    fi
    if launch_one "$calib_set" "$middle" "$key" "$models"; then
      PID_LABEL["$LAST_LAUNCH_PID"]="$key"
      ne=$((ne + 1))
      launched=1
    else
      NEXT+=("$entry")
    fi
  done
  PENDING=("${NEXT[@]}")
  [[ ${#PENDING[@]} -eq 0 && ${#PID_LABEL[@]} -eq 0 ]] && break
  sleep 20
done

"$PY" "$ROOT/scripts/build_lr_ablation_table.py" >> "$LOG" 2>&1 || true
log "parallel LR eval done"
