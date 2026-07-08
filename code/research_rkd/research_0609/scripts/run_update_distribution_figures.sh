#!/usr/bin/env bash
# Regenerate L35 distribution figures from current pile-10k checkpoints (iters=200).
# Usage: run_update_distribution_figures.sh [gpu]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${1:-7}"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
FIG="$ROOT/results/figures"
LOG="$ROOT/logs/update_distribution_figures_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

need=(
  "$ROOT/results/qwen3_8b/bit4/models/mse/config.json"
  "$ROOT/results/qwen3_8b/bit4/models/abl_tail_a2_mse_last_band_fkl/config.json"
  "$ROOT/results/qwen3_8b/bit4/models/abl_mid_h3_huber/config.json"
  "$ROOT/results/qwen3_8b/bit4/models/loq_huber_last_band/config.json"
)
for f in "${need[@]}"; do
  [[ -f "$f" ]] || { log "missing $f"; exit 1; }
done

mkdir -p "$FIG" "$ROOT/logs"
if [[ -f "$FIG/l35_output_curves_summary.json" ]]; then
  mv "$FIG/l35_output_curves_summary.json" "$FIG/l35_output_curves_summary.json.bak.$(date +%s)"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
log "L35 inference gpu=$GPU"
"$PY" "$ROOT/scripts/plot_distribution_curves.py" --device cuda:0 2>&1 | tee -a "$LOG"
"$PY" "$ROOT/scripts/update_report_figures.py" 2>&1 | tee -a "$LOG"
log "distribution figures done"
