#!/usr/bin/env bash
# LR ablation on Qwen3-8B pile-10k: ② W4-MSE + ⑤ LOQ @ multiple middle peak lr.
# Usage: run_lr_ablation_pile.sh [gpu] [middle_peak]
#   middle_peak optional (e.g. 0.01); default runs all presets in lib_lr_ablation.sh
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
QUANT_MSE="$ROOT/scripts/quantize_mse_scheduled.py"
LOG="$ROOT/logs/lr_ablation_pile_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

quant_mse_at() {
  local middle="$1"
  local out
  out="$(lr_ablation_models "$middle")/mse"
  link_baseline_lr_checkpoints "$middle"
  [[ -f "$out/config.json" ]] && { log "skip mse middle=$middle"; return 0; }
  log "quant MSE middle_lr=$middle"
  "$PY_QUANT" "$QUANT_MSE" --output-dir "$out" --dataset NeelNanda/pile-10k \
    --lr "$middle" --lr-scheduler cosine --eta-min-ratio 0.05 \
    --experiment-name "mse_$(lr_ablation_tag "$middle")" \
    "${COMMON_QUANT[@]}" >> "$ROOT/logs/lr_ablation_mse_${middle}_gpu${GPU}.log" 2>&1
}

quant_tail_at() {
  local middle="$1"
  local last
  last="$(lr_last_peak "$middle")"
  local out
  out="$(lr_ablation_models "$middle")/abl_tail_a2_mse_last_band_fkl"
  link_baseline_lr_checkpoints "$middle"
  [[ -f "$out/config.json" ]] && { log "skip tail middle=$middle"; return 0; }
  log "quant ③ middle_lr=$middle last_lr=$last"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out" --dataset NeelNanda/pile-10k \
    --middle-objective H0_mse --last-objective band_rkl_kl_joint \
    --middle-lr "$middle" --last-lr "$last" \
    --lambda-fwd-kl 0.1 --experiment-name "tail_$(lr_ablation_tag "$middle")" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/lr_ablation_tail_${middle}_gpu${GPU}.log" 2>&1
}

quant_mid_at() {
  local middle="$1"
  local last
  last="$(lr_last_peak "$middle")"
  local out
  out="$(lr_ablation_models "$middle")/abl_mid_h3_huber"
  link_baseline_lr_checkpoints "$middle"
  [[ -f "$out/config.json" ]] && { log "skip mid middle=$middle"; return 0; }
  log "quant ④ middle_lr=$middle last_lr=$last"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out" --dataset NeelNanda/pile-10k \
    --middle-objective H3_huber --last-objective mse \
    --middle-lr "$middle" --last-lr "$last" \
    --huber-delta 1.0 --experiment-name "mid_$(lr_ablation_tag "$middle")" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/lr_ablation_mid_${middle}_gpu${GPU}.log" 2>&1
}

merge_loq_at() {
  local middle="$1"
  local models
  models="$(lr_ablation_models "$middle")"
  link_baseline_lr_checkpoints "$middle"
  [[ -f "$models/loq_huber_last_band/config.json" ]] && return 0
  [[ -f "$models/abl_mid_h3_huber/config.json" && -f "$models/abl_tail_a2_mse_last_band_fkl/config.json" ]] || return 0
  log "merge ⑤ middle_lr=$middle"
  "$PY_QUANT" "$MERGE" --middle "$models/abl_mid_h3_huber" \
    --last "$models/abl_tail_a2_mse_last_band_fkl" --out "$models/loq_huber_last_band" \
    --last-block "$LAST_BLOCK" >> "$LOG" 2>&1
}

quant_loq_e2e_at() {
  local middle="$1"
  local last
  last="$(lr_last_peak "$middle")"
  local out
  out="$(lr_ablation_models "$middle")/loq_huber_last_band"
  link_baseline_lr_checkpoints "$middle"
  [[ -f "$out/config.json" ]] && { log "skip LOQ e2e middle=$middle"; return 0; }
  log "quant LOQ e2e (Huber mid + Band-RKL last) middle_lr=$middle last_lr=$last"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out" --dataset NeelNanda/pile-10k \
    --middle-objective H3_huber --last-objective band_rkl_kl_joint \
    --middle-lr "$middle" --last-lr "$last" \
    --lambda-fwd-kl 0.1 --huber-delta 1.0 \
    --experiment-name "loq_e2e_$(lr_ablation_tag "$middle")" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/lr_ablation_loq_e2e_${middle}_gpu${GPU}.log" 2>&1
}

run_lr_point() {
  local middle="$1"
  mkdir -p "$(lr_ablation_models "$middle")" "$ROOT/logs"
  if [[ "${LR_LOQ_ONLY:-0}" == "1" ]]; then
    quant_loq_e2e_at "$middle"
    return 0
  fi
  quant_mse_at "$middle"
  if [[ "${LR_SERIAL_QUANT:-0}" == "1" ]]; then
    quant_tail_at "$middle"
    quant_mid_at "$middle"
  else
    quant_tail_at "$middle" &
    local p1=$!
    quant_mid_at "$middle" &
    local p2=$!
    wait "$p1" "$p2"
  fi
  merge_loq_at "$middle"
}

log "LR ablation pile quant gpu=$GPU filter=${FILTER_MIDDLE:-all}"
PEAKS=("${LR_MIDDLE_PEAKS[@]}")
if [[ -n "$FILTER_MIDDLE" ]]; then
  PEAKS=("$FILTER_MIDDLE")
fi
for middle in "${PEAKS[@]}"; do
  run_lr_point "$middle"
done
log "LR ablation pile quant done"
