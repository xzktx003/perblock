#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 7 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_KEY GPU_ID RUN_ID [BATCH_SIZE] [LOADER] [GPTQ_BACKEND]" >&2
  exit 2
fi

MODEL_PATH=$1
MODEL_KEY=$2
GPU_ID=$3
RUN_ID=$4
BATCH_SIZE=${5:-8}
LOADER=${6:-transformers}
GPTQ_BACKEND=${7:-torch}

if [[ "$LOADER" != "transformers" && "$LOADER" != "gptqmodel" ]]; then
  echo "LOADER must be transformers or gptqmodel, got: $LOADER" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_DIR="$SCRIPT_DIR/results/six_task_${RUN_ID}"
RESULT_FILE="$RESULT_DIR/${MODEL_KEY}.json"
LOG_FILE="$RESULT_DIR/${MODEL_KEY}.log"
mkdir -p "$RESULT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_PATH" \
  --model-key "$MODEL_KEY" \
  --output "$RESULT_FILE" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size "$BATCH_SIZE" \
  --loader "$LOADER" \
  --gptq-backend "$GPTQ_BACKEND" \
  --trust-remote-code \
  2>&1 | tee -a "$LOG_FILE"

echo "native six-task evaluation written to $RESULT_FILE"
