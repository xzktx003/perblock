#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 {bf16|autoround|qdq} PHYSICAL_GPU_ID" >&2
  exit 2
fi

METHOD=$1
GPU_ID=$2
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
CONDA_ROOT=/data01/home/zukang.xu/anaconda3
RUN_STAMP=${RUN_STAMP:-$(date +%Y%m%d-%H%M)}

case "$METHOD" in
  bf16)
    MODEL_ID=qwen35_9b_bf16_reference
    MODEL_PATH=/data01/home/zukang.xu/.cache/huggingface/perblock_models/qwen35_9b_20261011
    OUTPUT_DIR="$SCRIPT_DIR/results/qwen35_9b_bf16_moeprune_evalscope_$RUN_STAMP"
    ;;
  autoround)
    MODEL_ID=qwen35_9b_autoround_w3g128
    MODEL_PATH="$SCRIPT_DIR/results/qwen35_9b_autoround_w3g128_20261001-2200/model"
    OUTPUT_DIR="$SCRIPT_DIR/results/qwen35_9b_autoround_w3g128_moeprune_evalscope_$RUN_STAMP"
    ;;
  qdq)
    MODEL_ID=qwen35_9b_qdq_w3g128
    MODEL_PATH="$SCRIPT_DIR/results/qwen35_9b_qdq_w3g128_20261002-011000/model"
    OUTPUT_DIR="$SCRIPT_DIR/results/qwen35_9b_qdq_w3g128_moeprune_evalscope_$RUN_STAMP"
    ;;
  *)
    echo "unsupported method: $METHOD" >&2
    exit 2
    ;;
esac

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "model config is missing: $MODEL_PATH/config.json" >&2
  exit 1
fi
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "refusing to overwrite existing output: $OUTPUT_DIR" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SCRIPT_DIR:$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate xh2
set -u

python "$SCRIPT_DIR/run_evalscope_qwen35.py" \
  --model "$MODEL_PATH" \
  --model-id "$MODEL_ID" \
  --output-dir "$OUTPUT_DIR" \
  --datasets openbookqa \
  --max-tokens 2048 \
  --eval-batch-size 1 \
  --dataset-hub huggingface \
  2>&1 | tee "$OUTPUT_DIR.run.log"
