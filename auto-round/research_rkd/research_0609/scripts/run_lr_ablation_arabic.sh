#!/usr/bin/env bash
# LR ablation on Arabic calib: LOQ e2e @ multiple middle peak lr.
# Usage: run_lr_ablation_arabic.sh [gpu] [middle_peak]
set -euo pipefail

GPU="${1:-0}"
FILTER_MIDDLE="${2:-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
# shellcheck source=lib_lr_ablation.sh
source "$ROOT/scripts/lib_lr_ablation.sh"
resolve_model qwen3_8b

export CUDA_VISIBLE_DEVICES="$GPU"
ARABIC_DS="$(lr_ablation_arabic_dataset)"
LOG="$ROOT/logs/lr_ablation_arabic_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

quant_loq_e2e_at() {
  local middle="$1"
  local last
  last="$(lr_last_peak "$middle")"
  local out
  out="$(lr_ablation_models_arabic "$middle")/loq_huber_last_band"
  link_baseline_lr_checkpoints_arabic "$middle"
  [[ -f "$out/config.json" ]] && { log "skip LOQ e2e arabic middle=$middle"; return 0; }
  log "quant LOQ e2e arabic middle_lr=$middle last_lr=$last"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out" --dataset "$ARABIC_DS" \
    --middle-objective H3_huber --last-objective band_rkl_kl_joint \
    --middle-lr "$middle" --last-lr "$last" \
    --lambda-fwd-kl 0.1 --huber-delta 1.0 \
    --experiment-name "loq_e2e_arabic_$(lr_ablation_tag "$middle")" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/lr_ablation_loq_e2e_arabic_${middle}_gpu${GPU}.log" 2>&1
}

log "LR ablation arabic quant gpu=$GPU filter=${FILTER_MIDDLE:-all}"
PEAKS=("${LR_MIDDLE_PEAKS[@]}")
[[ -n "$FILTER_MIDDLE" ]] && PEAKS=("$FILTER_MIDDLE")
for middle in "${PEAKS[@]}"; do
  mkdir -p "$(lr_ablation_models_arabic "$middle")" "$ROOT/logs"
  quant_loq_e2e_at "$middle"
done
log "LR ablation arabic quant done"
