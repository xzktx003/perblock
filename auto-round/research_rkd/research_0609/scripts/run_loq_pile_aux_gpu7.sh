#!/usr/bin/env bash
# GPU7 aux: pile ④ mid quant (+ merge ⑤ when ③ ready on any GPU).
set -euo pipefail

MODEL_ID="${1:?model_id}"
GPU=7
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
resolve_model "$MODEL_ID"

export CUDA_VISIBLE_DEVICES="$GPU"
LOG="$ROOT/logs/quant_pile_${MODEL_ID}_aux_gpu${GPU}.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

mkdir -p "$MODELS_DIR" "$ROOT/logs"

if [[ ! -f "$MODELS_DIR/abl_mid_h3_huber/config.json" ]]; then
  log "quant ④ mid on gpu=$GPU"
  "$PY_QUANT" "$QUANT_LOQ" --output-dir "$MODELS_DIR/abl_mid_h3_huber" \
    --dataset NeelNanda/pile-10k --middle-objective H3_huber --last-objective mse \
    --last-lr-alpha 0.5 --huber-delta 1.0 --experiment-name "abl_mid_h3_${MODEL_ID}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_pile_mid_gpu${GPU}.log" 2>&1
else
  log "skip mid (exists)"
fi

for _ in $(seq 1 360); do
  [[ -f "$MODELS_DIR/loq_huber_last_band/config.json" ]] && { log "merge exists"; exit 0; }
  if [[ -f "$MODELS_DIR/abl_mid_h3_huber/config.json" && -f "$MODELS_DIR/abl_tail_a2_mse_last_band_fkl/config.json" ]]; then
    log "merge ⑤"
    "$PY_QUANT" "$MERGE" --middle "$MODELS_DIR/abl_mid_h3_huber" \
      --last "$MODELS_DIR/abl_tail_a2_mse_last_band_fkl" --out "$MODELS_DIR/loq_huber_last_band" \
      --last-block "$LAST_BLOCK" >> "$LOG" 2>&1
    exit 0
  fi
  sleep 60
done
log "WARN merge timeout — tail checkpoint may still be quanting on GPU0"
