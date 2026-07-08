#!/usr/bin/env bash
# Phase-2 follow-up: seven-task downstream eval for incomplete LOQ variants.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${1:-0}"
LOG="$ROOT/logs/phase2_followup_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Wait until no other full eval is using this GPU.
wait_gpu() {
  while pgrep -f "evaluate_full_tasks.py.*cuda:0" >/dev/null 2>&1; do
    log "waiting for running eval on GPU $GPU"
    sleep 120
  done
}

VARIANTS=(
  abl_tail_a2_mse_last_band_fkl
  abl_mid_h3_huber
  loq_huber_last_band
)

log "Phase-2 follow-up GPU=$GPU variants=${VARIANTS[*]}"

FAILED=()
run_one() {
  local name="$1"
  wait_gpu
  log "Full eval $name"
  if bash "$ROOT/scripts/run_full_eval.sh" "$name" "$GPU" 2>&1 | tee -a "$LOG"; then
    log "OK $name"
  else
    log "FAILED $name"
    FAILED+=("$name")
  fi
}

for name in "${VARIANTS[@]}"; do
  model="$ROOT/results/qwen3_8b/bit4/models/${name}/config.json"
  if [[ ! -f "$model" ]]; then
    log "skip $name (no checkpoint)"
    continue
  fi
  run_one "$name"
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
  log "retry failed: ${FAILED[*]}"
  for name in "${FAILED[@]}"; do
    run_one "$name"
  done
fi

/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python "$ROOT/scripts/build_downstream_table.py" | tee -a "$LOG"
log "follow-up done"
