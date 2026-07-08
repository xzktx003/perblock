#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}

QUANT="$ROOT/scripts/quantize_proper_rkl.py"
MODEL=/data01/datasets/Qwen3-8B
MODEL_ID=qwen3_8b

OBJECTIVES=(band_rkl_lr025 band_rkl_rel mse_band_rkl)

log() { echo "[$(date '+%H:%M:%S')] $*"; }

for obj in "${OBJECTIVES[@]}"; do
  out_dir="$ROOT/results/$MODEL_ID/bit4/models/$obj"
  if [ -f "$out_dir/config.json" ]; then
    log "skip $obj"
    continue
  fi
  log "quantize $obj"
  "$PY" "$QUANT" \
    --model "$MODEL" \
    --output-dir "$out_dir" \
    --objective "$obj" \
    --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
    --batch-size 8 --device-map 0 --topk 64 --temperature 0.65 \
    --rel-p-floor 0.001 --lambda-mse-rkl 0.05 --num-positions 32 \
    --trust-remote-code --force-llm-mode \
    2>&1 | tee "$ROOT/logs/${MODEL_ID}_${obj}_quant.log"
done

log "parse logs"
"$PY" "$ROOT/scripts/parse_quant_logs.py" \
  --logs-dir "$ROOT/logs" \
  --out "$ROOT/results/loss_dynamics.json"

log "quant remaining done"
