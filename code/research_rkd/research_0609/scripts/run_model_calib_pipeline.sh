#!/usr/bin/env bash
# Quant ②③④⑤ for gsm8k + arabic calib. Usage: run_model_calib_pipeline.sh <model_id> [gpu]
set -euo pipefail

MODEL_ID="${1:?model_id}"
GPU="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
resolve_model "$MODEL_ID"

export CUDA_VISIBLE_DEVICES="$GPU"
MAX_QUANT="${MAX_QUANT_JOBS:-2}"
LOG="$ROOT/logs/calib_quant_${MODEL_ID}_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

quant_job() {
  local suffix="$1" dataset="$2" stage="$3"
  local out="$BIT4_DIR/models_calib_${suffix}"
  mkdir -p "$out"
  case "$stage" in
    mse)
      [[ -f "$out/mse/config.json" ]] && return 0
      log "quant mse ${suffix}"
      "$PY_QUANT" "$QUANT_MSE" --output-dir "$out/mse" --dataset "${dataset}:concat=True" \
        --objective mse "${COMMON_QUANT[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_${suffix}_mse_gpu${GPU}.log" 2>&1
      ;;
    tail)
      [[ -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]] && return 0
      log "quant tail ${suffix}"
      "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out/abl_tail_a2_mse_last_band_fkl" \
        --dataset "${dataset}:concat=True" --middle-objective H0_mse --last-objective band_rkl_kl_joint \
        --last-lr-alpha 0.5 --lambda-fwd-kl 0.1 --experiment-name "abl_tail_a2_${suffix}_${MODEL_ID}" \
        "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_${suffix}_tail_gpu${GPU}.log" 2>&1
      ;;
    mid)
      [[ -f "$out/abl_mid_h3_huber/config.json" ]] && return 0
      log "quant mid ${suffix}"
      "$PY_QUANT" "$QUANT_LOQ" --output-dir "$out/abl_mid_h3_huber" \
        --dataset "${dataset}:concat=True" --middle-objective H3_huber --last-objective mse \
        --last-lr-alpha 0.5 --huber-delta 1.0 --experiment-name "abl_mid_h3_${suffix}_${MODEL_ID}" \
        "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${MODEL_ID}_${suffix}_mid_gpu${GPU}.log" 2>&1
      ;;
    merge)
      [[ -f "$out/loq_huber_last_band/config.json" ]] && return 0
      [[ -f "$out/abl_mid_h3_huber/config.json" && -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]] || return 0
      log "merge loq ${suffix}"
      "$PY_QUANT" "$MERGE" --middle "$out/abl_mid_h3_huber" --last "$out/abl_tail_a2_mse_last_band_fkl" \
        --out "$out/loq_huber_last_band" --last-block "$LAST_BLOCK" >> "$LOG" 2>&1
      ;;
  esac
}

QUEUE=()
for stage in mse tail mid; do
  for suffix in gsm8k_math arabic; do
    if [[ "$suffix" == "arabic" && "${SKIP_ARABIC_LOQ_ON_MAIN:-0}" == "1" && "$stage" != "mse" ]]; then
      continue
    fi
    ds="$CALIB_DATA/${suffix/_math/}_calib.jsonl"
    [[ "$suffix" == "gsm8k_math" ]] && ds="$CALIB_DATA/gsm8k_math_calib.jsonl"
    [[ "$suffix" == "arabic" ]] && ds="$CALIB_DATA/arabic_calib.jsonl"
    out="$BIT4_DIR/models_calib_${suffix}"
    case "$stage" in
      mse) [[ -f "$out/mse/config.json" ]] || QUEUE+=("${suffix}|${ds}|mse") ;;
      tail) [[ -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]] || QUEUE+=("${suffix}|${ds}|tail") ;;
      mid) [[ -f "$out/abl_mid_h3_huber/config.json" ]] || QUEUE+=("${suffix}|${ds}|mid") ;;
    esac
  done
done

log "calib quant model=$MODEL_ID jobs=${#QUEUE[@]}"
IDX=0
RUNNING=0
while [[ "$IDX" -lt "${#QUEUE[@]}" || "$RUNNING" -gt 0 ]]; do
  while [[ "$RUNNING" -lt "$MAX_QUANT" && "$IDX" -lt "${#QUEUE[@]}" ]]; do
    IFS='|' read -r suffix dataset stage <<<"${QUEUE[$IDX]}"
    IDX=$((IDX + 1))
    quant_job "$suffix" "$dataset" "$stage" &
    RUNNING=$((RUNNING + 1))
  done
  [[ "$RUNNING" -eq 0 ]] && break
  wait -n || true
  RUNNING=$((RUNNING - 1))
done

for suffix in gsm8k_math arabic; do
  [[ "$suffix" == "arabic" && "${SKIP_ARABIC_LOQ_ON_MAIN:-0}" == "1" ]] && continue
  quant_job "$suffix" "_" merge
done
log "calib quant done model=$MODEL_ID"
