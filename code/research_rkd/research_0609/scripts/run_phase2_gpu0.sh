#!/usr/bin/env bash
# Phase-2: L35 gate summary -> early eval -> full eval on GPU0.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU="${1:-0}"
LOG="$ROOT/logs/phase2_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "Phase-2 start GPU=$GPU"
"$PY" "$ROOT/scripts/collect_results.py" | tee -a "$LOG"

# Priority queue: Round-A winner, best merged, best tail/mid surprises
CANDIDATES=(
  abl_tail_a2_mse_last_band_fkl
  loq_b2_h4_last_band
  abl_tail_a1_mse_last_band
  abl_mid_h3_huber
)

PASSED=()
for name in "${CANDIDATES[@]}"; do
  model="$ROOT/results/qwen3_8b/bit4/models/${name}/config.json"
  if [[ ! -f "$model" ]]; then
    log "skip $name (no checkpoint)"
    continue
  fi
  log "Early eval $name"
  if bash "$ROOT/scripts/run_early_eval.sh" "$name" "$GPU" 0.005; then
    PASSED+=("$name")
    log "Early PASS $name"
  else
    log "Early REJECT $name"
  fi
done

log "Early passed: ${PASSED[*]}"
for name in "${PASSED[@]}"; do
  log "Full eval $name"
  bash "$ROOT/scripts/run_full_eval.sh" "$name" "$GPU" || log "Full eval failed $name"
done

"$PY" "$ROOT/scripts/collect_results.py" | tee -a "$LOG"
log "Phase-2 done"
