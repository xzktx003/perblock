#!/usr/bin/env bash
# Launch pending calib downstream evals concurrently on one GPU (default GPU0).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${1:-0}"
MAX_JOBS="${MAX_EVAL_JOBS:-2}"
LOG="$ROOT/logs/parallel_eval_calib_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
LOCKFILE="$ROOT/logs/parallel_eval_calib_gpu${GPU}.lock"
# shellcheck source=gpu_utils.sh
source "$ROOT/scripts/gpu_utils.sh"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
CALIB_SETS=(gsm8k_math arabic)
VARIANTS=(mse abl_tail_a2_mse_last_band_fkl abl_mid_h3_huber loq_huber_last_band)
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG" >&2; }

pending_count() {
  local suffix="$1"
  local name="$2"
  local key
  if [[ "$name" == "mse" ]]; then
    key="w4_mse_${suffix}"
  else
    key="w4_loq_${suffix}_${name}"
  fi
  local partial="$ROOT/results/qwen3_8b/bit4/eval.partial.${key}.json"
  local model="$ROOT/results/qwen3_8b/bit4/models_calib_${suffix}/${name}/config.json"
  [[ -f "$model" ]] || { echo -1; return; }
  [[ -f "$partial" ]] || { echo 7; return; }
  "$PY" - <<PY
import json
from pathlib import Path
tasks = "$TASKS".split(",")
d = json.loads(Path("$partial").read_text())
tm = d.get("results", {}).get("$key", {}).get("task_metrics", {})
print(len([t for t in tasks if t not in tm]))
PY
}

running_evals() {
  running_evals_on_gpu "$GPU" "evaluate_full_tasks.py.*models_calib_"
}

LAST_LAUNCH_PID=""

launch_one() {
  local suffix="$1"
  local name="$2"
  local key
  LAST_LAUNCH_PID=""
  if [[ "$name" == "mse" ]]; then
    key="w4_mse_${suffix}"
  else
    key="w4_loq_${suffix}_${name}"
  fi
  if pgrep -f "evaluate_full_tasks.py.*model-spec ${key}=" >/dev/null 2>&1; then
    return 1
  fi
  log "launch eval ${suffix}/${name}"
  bash "$ROOT/scripts/run_full_eval_calib.sh" "$suffix" "$name" "$GPU" \
    >> "$ROOT/logs/full_eval_${suffix}_${name}_gpu${GPU}.log" 2>&1 &
  LAST_LAUNCH_PID=$!
  return 0
}

exec 8>"$LOCKFILE"
if ! flock -n 8; then
  log "another calib eval round active on gpu=$GPU — exit"
  exit 0
fi

PIDS=()
LABELS=()

for suffix in "${CALIB_SETS[@]}"; do
  for name in "${VARIANTS[@]}"; do
    n="$(pending_count "$suffix" "$name")"
    [[ "$n" == "-1" ]] && continue
    [[ "$n" == "0" ]] && { log "skip ${suffix}/${name} (7/7)"; continue; }

    ne="$(running_evals)"; ne="${ne:-0}"
    if [[ "$ne" -ge "$MAX_JOBS" ]]; then
      continue
    fi

    if launch_one "$suffix" "$name"; then
      PIDS+=("$LAST_LAUNCH_PID")
      LABELS+=("${suffix}/${name}")
    fi
  done
done

if [[ ${#PIDS[@]} -eq 0 ]]; then
  log "nothing to launch"
else
  log "waiting for ${#PIDS[@]} jobs (pids ${PIDS[*]})"
  FAIL=0
  while true; do
    alive=0
    for i in "${!PIDS[@]}"; do
      pid="${PIDS[$i]}"
      [[ -z "$pid" ]] && continue
      if kill -0 "$pid" 2>/dev/null; then
        alive=$((alive + 1))
      else
        if wait "$pid" 2>/dev/null; then
          log "OK ${LABELS[$i]}"
        else
          log "FAILED ${LABELS[$i]} pid=${pid}"
          FAIL=1
        fi
        unset 'PIDS[i]'
      fi
    done
    [[ "$alive" -eq 0 ]] && break
    sleep 20
  done
  [[ "$FAIL" -eq 0 ]] || log "some eval jobs failed"
fi

"$PY" "$ROOT/scripts/build_downstream_table.py" | tee -a "$LOG"
log "parallel calib eval done"
