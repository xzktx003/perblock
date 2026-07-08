#!/usr/bin/env bash
# Quant pile-10k ②③④⑤ for a model. Usage: run_loq_pile_pipeline.sh <model_id> [gpu]
set -euo pipefail

MODEL_ID="${1:?model_id}"
GPU="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
resolve_model "$MODEL_ID"

export CUDA_VISIBLE_DEVICES="$GPU"
LOG="$ROOT/logs/quant_pile_${MODEL_ID}_gpu${GPU}.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

mkdir -p "$MODELS_DIR" "$ROOT/logs"

quant_mse() {
  [[ -f "$MODELS_DIR/mse/config.json" ]] && { log "skip mse"; return 0; }
  log "quant W4-MSE pile"
  "$PY_QUANT" "$QUANT_MSE" --output-dir "$MODELS_DIR/mse" --dataset NeelNanda/pile-10k \
    --objective mse "${COMMON_QUANT[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_pile_mse_gpu${GPU}.log" 2>&1
}

quant_tail() {
  [[ -f "$MODELS_DIR/abl_tail_a2_mse_last_band_fkl/config.json" ]] && { log "skip tail"; return 0; }
  log "quant ③ pile"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$MODELS_DIR/abl_tail_a2_mse_last_band_fkl" \
    --dataset NeelNanda/pile-10k --middle-objective H0_mse --last-objective band_rkl_kl_joint \
    --last-lr-alpha 0.5 --lambda-fwd-kl 0.1 --experiment-name "abl_tail_a2_${MODEL_ID}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_pile_tail_gpu${GPU}.log" 2>&1
}

quant_mid() {
  [[ -f "$MODELS_DIR/abl_mid_h3_huber/config.json" ]] && { log "skip mid"; return 0; }
  log "quant ④ pile"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$MODELS_DIR/abl_mid_h3_huber" \
    --dataset NeelNanda/pile-10k --middle-objective H3_huber --last-objective mse \
    --last-lr-alpha 0.5 --huber-delta 1.0 --experiment-name "abl_mid_h3_${MODEL_ID}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_pile_mid_gpu${GPU}.log" 2>&1
}

do_merge() {
  [[ -f "$MODELS_DIR/loq_huber_last_band/config.json" ]] && return 0
  [[ -f "$MODELS_DIR/abl_mid_h3_huber/config.json" && -f "$MODELS_DIR/abl_tail_a2_mse_last_band_fkl/config.json" ]] || return 0
  log "merge ⑤ pile"
  "$PY_QUANT" "$MERGE" --middle "$MODELS_DIR/abl_mid_h3_huber" \
    --last "$MODELS_DIR/abl_tail_a2_mse_last_band_fkl" --out "$MODELS_DIR/loq_huber_last_band" \
    --last-block "$LAST_BLOCK" >> "$LOG" 2>&1
}

log "pile quant pipeline model=$MODEL_ID gpu=$GPU"
MAX_QUANT="${MAX_QUANT_JOBS:-2}"
JOBS=(quant_mse quant_tail quant_mid)
IDX=0
RUNNING=0
while [[ "$IDX" -lt "${#JOBS[@]}" || "$RUNNING" -gt 0 ]]; do
  while [[ "$RUNNING" -lt "$MAX_QUANT" && "$IDX" -lt "${#JOBS[@]}" ]]; do
    "${JOBS[$IDX]}" &
    IDX=$((IDX + 1))
    RUNNING=$((RUNNING + 1))
  done
  [[ "$RUNNING" -eq 0 ]] && break
  wait -n || true
  RUNNING=$((RUNNING - 1))
done
do_merge
log "pile quant done model=$MODEL_ID"
