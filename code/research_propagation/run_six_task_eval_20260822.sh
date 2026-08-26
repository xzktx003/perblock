#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_KEY GPU_ID RUN_ID [BATCH_SIZE]" >&2
  exit 2
fi

MODEL_PATH="$1"
MODEL_KEY="$2"
GPU_ID="$3"
RUN_ID="$4"
BATCH_SIZE="${5:-8}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
EVALUATOR="$REPO_ROOT/code/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
RESULT_DIR="$SCRIPT_DIR/results/six_task_${RUN_ID}"
RESULT_FILE="$RESULT_DIR/${MODEL_KEY}.json"
LOG_FILE="$RESULT_DIR/${MODEL_KEY}.log"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"

mkdir -p "$RESULT_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

python "$EVALUATOR" \
  --out-file "$RESULT_FILE" \
  --tasks "$TASKS" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size "$BATCH_SIZE" \
  --max-batch-size "$BATCH_SIZE" \
  --trust-remote-code \
  --task-by-task \
  --allow-missing-fp \
  --model-spec "${MODEL_KEY}=${MODEL_PATH}" \
  2>&1 | tee -a "$LOG_FILE"

echo "six-task evaluation written to $RESULT_FILE"
