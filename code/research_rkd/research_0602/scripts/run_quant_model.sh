#!/usr/bin/env bash
# Quantize one model on a single GPU. Usage: run_quant_model.sh <gpu_id> <model_id>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU_ID=${1:?gpu id required}
MODEL_ID=${2:?model id required}
export CUDA_VISIBLE_DEVICES="$GPU_ID"

QUANT="$ROOT/scripts/quantize_advanced.py"
MSE_REUSE="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results"

declare -A MODEL_PATHS=(
  [qwen3_8b]="/data01/datasets/Qwen3-8B"
  [qwen35_9b]="/data01/datasets/Qwen3.5-9B"
)
OBJECTIVES=(trunc_rkl chrkl mse_chrkl mse_rca)

log() { echo "[GPU${GPU_ID} $(date '+%H:%M:%S')] $*"; }

model_path="${MODEL_PATHS[$MODEL_ID]:-}"
if [ -z "$model_path" ]; then
  echo "unknown model_id: $MODEL_ID" >&2
  exit 1
fi

mkdir -p "$ROOT/results/$MODEL_ID/bit4/models"
mse_dir="$ROOT/results/$MODEL_ID/bit4/models/mse"
if [ ! -e "$mse_dir/config.json" ] && [ -f "$MSE_REUSE/$MODEL_ID/bit4/models/mse/config.json" ]; then
  log "link MSE from exp2"
  ln -sfn "$MSE_REUSE/$MODEL_ID/bit4/models/mse" "$mse_dir"
fi

for obj in "${OBJECTIVES[@]}"; do
  out_dir="$ROOT/results/$MODEL_ID/bit4/models/$obj"
  if [ -f "$out_dir/config.json" ]; then
    log "skip $MODEL_ID/$obj"
    continue
  fi
  log "quant $MODEL_ID/$obj"
  "$PY" "$QUANT" \
    --model "$model_path" \
    --output-dir "$out_dir" \
    --objective "$obj" \
    --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
    --batch-size 8 --device-map 0 --topk 64 --temperature 0.65 \
    --rel-p-floor 0.001 --log-cap 4.0 --lambda-chrkl 0.05 --lambda-rca 0.08 \
    --num-positions 32 --trust-remote-code --force-llm-mode \
    2>&1 | tee "$ROOT/logs/${MODEL_ID}_${obj}_gpu${GPU_ID}_quant.log"
done

log "quant done $MODEL_ID"
