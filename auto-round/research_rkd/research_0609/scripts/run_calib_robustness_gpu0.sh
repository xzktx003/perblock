#!/usr/bin/env bash
# Re-quantize + eval §5 ablations (②③④⑤) with gsm8k / arabic calibration on GPU0.
# Environment: xhquant_22. Detached via run_calib_daemon_gpu0.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/xhquant_22/bin/python
GPU="${1:-0}"
LOG="$ROOT/logs/calib_robustness_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

export CUDA_VISIBLE_DEVICES="$GPU"

CALIB_DATA="$WORKSPACE_ROOT/research/research_0528/exp1_biased_calib/data"
QUANT_MSE="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/quantize_with_objective.py"
QUANT_LOQ="$ROOT/scripts/quantize_loq.py"
MERGE="$ROOT/scripts/merge_last_block.py"

COMMON_QUANT=(
  --model /data01/datasets/Qwen3-8B
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200
  --batch-size 8 --device-map 0 --trust-remote-code --force-llm-mode
)

COMMON_LOQ=(
  "${COMMON_QUANT[@]}"
  --topk 64 --num-positions 32
  --lr-scheduler cosine --eta-min-ratio 0.05 --gamma-cos 0.1
)

run_calib_set() {
  local suffix="$1"
  local dataset_path="$2"
  local dataset_arg="${dataset_path}:concat=True"
  local out="$ROOT/results/qwen3_8b/bit4/models_calib_${suffix}"
  mkdir -p "$out"

  log "=== calib=${suffix} dataset=${dataset_path} ==="

  if [[ ! -f "$out/mse/config.json" ]]; then
    log "quant W4-MSE (${suffix})"
    "$PY" "$QUANT_MSE" \
      --output-dir "$out/mse" \
      --dataset "$dataset_arg" \
      --objective mse \
      "${COMMON_QUANT[@]}" \
      2>&1 | tee -a "$ROOT/logs/quant_${suffix}_mse_gpu${GPU}.log"
  else
    log "skip quant mse (${suffix}, exists)"
  fi

  if [[ ! -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]]; then
    log "quant ③ last RKL (${suffix})"
    "$PY" "$QUANT_LOQ" \
      --output-dir "$out/abl_tail_a2_mse_last_band_fkl" \
      --dataset "$dataset_arg" \
      --middle-objective H0_mse --last-objective band_rkl_kl_joint \
      --last-lr-alpha 0.5 --lambda-fwd-kl 0.1 \
      --experiment-name "abl_tail_a2_${suffix}" \
      "${COMMON_LOQ[@]}" \
      2>&1 | tee -a "$ROOT/logs/quant_${suffix}_tail_a2_gpu${GPU}.log"
  else
    log "skip quant tail_a2 (${suffix}, exists)"
  fi

  if [[ ! -f "$out/abl_mid_h3_huber/config.json" ]]; then
    log "quant ④ mid Huber (${suffix})"
    "$PY" "$QUANT_LOQ" \
      --output-dir "$out/abl_mid_h3_huber" \
      --dataset "$dataset_arg" \
      --middle-objective H3_huber --last-objective mse \
      --last-lr-alpha 0.5 --huber-delta 1.0 \
      --experiment-name "abl_mid_h3_${suffix}" \
      "${COMMON_LOQ[@]}" \
      2>&1 | tee -a "$ROOT/logs/quant_${suffix}_mid_h3_gpu${GPU}.log"
  else
    log "skip quant mid_h3 (${suffix}, exists)"
  fi

  if [[ ! -f "$out/loq_huber_last_band/config.json" ]]; then
    log "merge ⑤ LOQ (${suffix})"
    "$PY" "$MERGE" \
      --middle "$out/abl_mid_h3_huber" \
      --last "$out/abl_tail_a2_mse_last_band_fkl" \
      --out "$out/loq_huber_last_band" \
      2>&1 | tee -a "$LOG"
  else
    log "skip merge loq (${suffix}, exists)"
  fi

  for variant in mse abl_tail_a2_mse_last_band_fkl abl_mid_h3_huber loq_huber_last_band; do
    log "eval ${variant} (${suffix})"
    bash "$ROOT/scripts/run_full_eval_calib.sh" "$suffix" "$variant" "$GPU" \
      2>&1 | tee -a "$LOG" || log "FAILED eval ${variant} ${suffix}"
  done
}

log "calib robustness pipeline gpu=$GPU env=xhquant_22"

run_calib_set "gsm8k_math" "$CALIB_DATA/gsm8k_math_calib.jsonl"
run_calib_set "arabic" "$CALIB_DATA/arabic_calib.jsonl"

"$PY" "$ROOT/scripts/build_downstream_table.py" | tee -a "$LOG"
"$PY" "$ROOT/scripts/update_report_downstream.py" 2>&1 | tee -a "$LOG" || true

log "calib robustness done"
