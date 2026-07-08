#!/usr/bin/env bash
set -euo pipefail

ROOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0525
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=0

mkdir -p "$ROOT/logs"

run_model() {
  local model_id="$1"
  local model_path="$2"
  local log_file="$ROOT/logs/${model_id}_w4_$(date +%Y%m%d_%H%M%S).log"
  echo "starting ${model_id} -> ${log_file}"
  "$PY" "$ROOT/scripts/run_one_model.py" \
    --model-id "$model_id" \
    --model "$model_path" \
    --config "$ROOT/EXPERIMENT_CONFIG.json" \
    --device cuda:0 \
    --quant-device-map 0 \
    --trust-remote-code \
    --force-llm-mode \
    --skip-existing \
    2>&1 | tee "$log_file"
}

run_model qwen3_8b /data01/datasets/Qwen3-8B
run_model qwen35_9b /data01/datasets/Qwen3.5-9B

"$PY" "$ROOT/scripts/build_report.py" --research-root "$ROOT"
echo "done -> $ROOT/report.md"
