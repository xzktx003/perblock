#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}
QUANT="$ROOT/scripts/quantize_advanced.py"

MODELS=(
  "qwen3_8b=/data01/datasets/Qwen3-8B"
  "qwen35_9b=/data01/datasets/Qwen3.5-9B"
)
OBJECTIVES=(trunc_rkl chrkl mse_chrkl mse_rca)

log() { echo "[$(date '+%H:%M:%S')] $*"; }

for model_entry in "${MODELS[@]}"; do
  model_id="${model_entry%%=*}"
  model_path="${model_entry#*=}"
  for obj in "${OBJECTIVES[@]}"; do
    out_dir="$ROOT/results/$model_id/bit4/models/$obj"
    if [ -f "$out_dir/config.json" ] || [ -L "$out_dir" ] && [ -f "$out_dir/config.json" ]; then
      log "skip $model_id/$obj"
      continue
    fi
    log "quant $model_id $obj"
    "$PY" "$QUANT" \
      --model "$model_path" \
      --output-dir "$out_dir" \
      --objective "$obj" \
      --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
      --batch-size 8 --device-map 0 --topk 64 --temperature 0.65 \
      --rel-p-floor 0.001 --log-cap 4.0 --lambda-chrkl 0.05 --lambda-rca 0.08 \
      --num-positions 32 --trust-remote-code --force-llm-mode \
      2>&1 | tee "$ROOT/logs/${model_id}_${obj}_quant.log"
  done
done

log "quant-only done"
