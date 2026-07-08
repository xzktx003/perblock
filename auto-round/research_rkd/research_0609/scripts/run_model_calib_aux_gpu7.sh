#!/usr/bin/env bash
# GPU7 aux: arabic ③④ quant + merge (GPU0 handles gsm8k + arabic mse).
set -euo pipefail

MODEL_ID="${1:?model_id}"
GPU=7
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
resolve_model "$MODEL_ID"

export CUDA_VISIBLE_DEVICES="$GPU"
suffix=arabic
dataset="$CALIB_DATA/arabic_calib.jsonl"
out="$BIT4_DIR/models_calib_${suffix}"
LOG="$ROOT/logs/calib_quant_${MODEL_ID}_${suffix}_aux_gpu${GPU}.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

mkdir -p "$out" "$ROOT/logs"

if [[ ! -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]]; then
  log "quant tail ${suffix} gpu=$GPU"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out/abl_tail_a2_mse_last_band_fkl" \
    --dataset "${dataset}:concat=True" --middle-objective H0_mse --last-objective band_rkl_kl_joint \
    --last-lr-alpha 0.5 --lambda-fwd-kl 0.1 --experiment-name "abl_tail_a2_${suffix}_${MODEL_ID}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_${suffix}_tail_gpu${GPU}.log" 2>&1
fi

if [[ ! -f "$out/abl_mid_h3_huber/config.json" ]]; then
  log "quant mid ${suffix} gpu=$GPU"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out/abl_mid_h3_huber" \
    --dataset "${dataset}:concat=True" --middle-objective H3_huber --last-objective mse \
    --last-lr-alpha 0.5 --huber-delta 1.0 --experiment-name "abl_mid_h3_${suffix}_${MODEL_ID}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_${suffix}_mid_gpu${GPU}.log" 2>&1
fi

if [[ ! -f "$out/loq_huber_last_band/config.json" ]]; then
  if [[ -f "$out/abl_mid_h3_huber/config.json" && -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]]; then
    log "merge loq ${suffix}"
    "$PY_QUANT" "$MERGE" --middle "$out/abl_mid_h3_huber" --last "$out/abl_tail_a2_mse_last_band_fkl" \
      --out "$out/loq_huber_last_band" --last-block "$LAST_BLOCK" >> "$LOG" 2>&1
  fi
fi
log "arabic aux quant done gpu=$GPU"
