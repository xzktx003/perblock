#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 MODEL_ID MODEL_PATH PHYSICAL_GPU_ID OUTPUT_DIR [--limit N]" >&2
  exit 2
fi

MODEL_ID=$1
MODEL_PATH=$2
GPU_ID=$3
OUTPUT_DIR=$4
shift 4
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
CONDA_ENV=${PERBLOCK_EVALSCOPE_ENV:-xh2}
CONDA_ROOT=${PERBLOCK_CONDA_ROOT:-/data01/home/zukang.xu/anaconda3}

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "refusing to overwrite existing output directory: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ ! -d "$MODEL_PATH" ]]; then
  echo "model directory is missing: $MODEL_PATH" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
# The local Conda activation hooks expect unset optional compiler variables.
set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
set -u

python "$SCRIPT_DIR/run_evalscope_qwen35.py" \
  --model "$MODEL_PATH" \
  --model-id "$MODEL_ID" \
  --output-dir "$OUTPUT_DIR" \
  "$@" 2>&1 | tee "$OUTPUT_DIR/run.log"
