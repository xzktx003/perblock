#!/usr/bin/env bash
# Wait for 8B pile-10k checkpoints then refresh §3+§4 figures (GPU7 by default).
# Launch alongside master rerun: setsid -f bash scripts/run_figures_watchdog_iters200.sh >> logs/figures_watchdog.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${FIGURES_GPU:-7}"
POLL=120
LOG="$ROOT/logs/figures_watchdog_iters200.log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

need=(
  "results/qwen3_8b/bit4/models/mse/config.json"
  "results/qwen3_8b/bit4/models/abl_tail_a2_mse_last_band_fkl/config.json"
  "results/qwen3_8b/bit4/models/abl_mid_h3_huber/config.json"
  "results/qwen3_8b/bit4/models/loq_huber_last_band/config.json"
)

cd "$ROOT"
log "watchdog started gpu=$GPU"
while true; do
  ok=1
  for f in "${need[@]}"; do
    [[ -f "$f" ]] || { ok=0; break; }
  done
  if [[ "$ok" -eq 1 ]]; then
    break
  fi
  log "waiting pile checkpoints..."
  sleep "$POLL"
done

log "pile checkpoints ready — blockwise §3"
bash "$ROOT/scripts/run_blockwise_overlap_section3.sh" "$GPU" || log "WARN blockwise"

log "L35 §4 curves"
bash "$ROOT/scripts/run_update_distribution_figures.sh" "$GPU" || log "WARN l35"

log "watchdog finished"
