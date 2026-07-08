#!/usr/bin/env bash
# Run multiple variant evals concurrently on one GPU (default GPU0).
# Tuned for A100-80GB: ~3× Qwen3-8B eval jobs with large lm-eval batches.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${1:-0}"
LOG="$ROOT/logs/parallel_eval_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Variants with incomplete seven-task downstream (skip if already 7/7).
VARIANTS=(
  abl_tail_a2_mse_last_band_fkl
  abl_mid_h3_huber
  loq_huber_last_band
)

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
pending_count() {
  local name="$1"
  local key="w4_loq_${name}"
  local partial="$ROOT/results/qwen3_8b/bit4/eval.partial.${key}.json"
  [[ -f "$partial" ]] || { echo 7; return; }
  "$PY" - <<PY
import json
from pathlib import Path
tasks = "agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa".split(",")
d = json.loads(Path("$partial").read_text())
tm = d.get("results", {}).get("$key", {}).get("task_metrics", {})
print(len([t for t in tasks if t not in tm]))
PY
}

PIDS=()
NAMES=()
for name in "${VARIANTS[@]}"; do
  [[ -f "$ROOT/results/qwen3_8b/bit4/models/${name}/config.json" ]] || continue
  n_pending="$(pending_count "$name")"
  if [[ "$n_pending" == "0" ]]; then
    log "skip $name (7/7 done)"
    continue
  fi
  if pgrep -f "model-spec w4_loq_${name}=" >/dev/null 2>&1; then
    log "skip $name (already running)"
    continue
  fi
  log "launch $name ($n_pending pending) batch=$BATCH_SIZE max_batch=$MAX_BATCH_SIZE"
  bash "$ROOT/scripts/run_full_eval.sh" "$name" "$GPU" >> "$ROOT/logs/full_eval_${name}_gpu${GPU}.log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("$name")
done

if [[ ${#PIDS[@]} -eq 0 ]]; then
  log "nothing to launch"
else
  log "waiting for ${NAMES[*]} (pids ${PIDS[*]})"
  FAIL=0
  for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
      log "FAILED ${NAMES[$i]}"
      FAIL=1
    else
      log "OK ${NAMES[$i]}"
    fi
  done
  [[ "$FAIL" -eq 0 ]] || log "some jobs failed — check logs/full_eval_*_gpu${GPU}.log"
fi

"$PY" "$ROOT/scripts/build_downstream_table.py" | tee -a "$LOG"
log "parallel eval done"
