#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_sliderquant_bf2641e
EXPECTED_COMMIT=bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf
ENV_ROOT=/data01/home/xuzk/anaconda3/envs/qtip_qwen
MODEL=/data01/datasets/Qwen3-0.6B
CONFIG="$SCRIPT_DIR/sliderquant_qwen3_06b_w3_smoke_20260905.yaml"
DATA_ROOT="$SCRIPT_DIR/d2quant_data"
PATCH_FILE="$SCRIPT_DIR/patches/sliderquant_qwen3_transformers452_localdata.patch"
RESULT_ROOT="$SCRIPT_DIR/results/sliderquant_qwen3_06b_w3_smoke_20260905"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/training"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export SLIDERQUANT_DATA_ROOT="$DATA_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code:$EXTERNAL_ROOT"

"$ENV_ROOT/bin/torchrun" --nproc-per-node=1 --master-port=29537 \
  "$EXTERNAL_ROOT/main.py" \
  --config "$CONFIG" \
  --output_dir "$RESULT_ROOT/training" \
  --use_ddp \
  >"$RESULT_ROOT/training.log" 2>&1

"$ENV_ROOT/bin/python" "$SCRIPT_DIR/run_sliderquant_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --expected-commit "$EXPECTED_COMMIT" \
  --compatibility-patch "$PATCH_FILE" \
  --config "$CONFIG" \
  --model "$MODEL" \
  --model-key qwen3_06b_w3_sliderquant_smoke \
  --data-root "$DATA_ROOT" \
  --training-output-dir "$RESULT_ROOT/training" \
  --output-dir "$RESULT_ROOT/eval" \
  --task-batch-size 1 \
  --ppl-fail-threshold 100 \
  --eval-calibration-samples 2 \
  --skip-tasks \
  >"$RESULT_ROOT/eval.log" 2>&1

tail -n 80 "$RESULT_ROOT/training.log"
tail -n 80 "$RESULT_ROOT/eval.log"
