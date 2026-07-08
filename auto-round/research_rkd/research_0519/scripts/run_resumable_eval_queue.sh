#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:?MODEL_ID is required}"
GPU_ID="${2:?GPU_ID is required}"
BATCH_SIZE="${3:-4}"
TASKS="${4:-mmlu,truthfulqa_mc2,arc_challenge,gsm8k,bbh,agieval}"

ROOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL=/data01/home/chenzx/project/auto-round/research_rkd/research_0518/scripts/evaluate_full_tasks.py
TRANSFORMERS_SRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main

case "$MODEL_ID" in
  qwen3_8b)
    MODEL_PATH=/data01/datasets/Qwen3-8B
    ;;
  qwen35_9b)
    MODEL_PATH=/data01/datasets/Qwen3.5-9B
    ;;
  *)
    echo "unsupported model id: $MODEL_ID" >&2
    exit 2
    ;;
esac

mkdir -p "$ROOT/logs"
LOCK_FILE="$ROOT/logs/${MODEL_ID}_gpu${GPU_ID}_resumable.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "$(date -Is) another resumable queue is already active for ${MODEL_ID} on gpu ${GPU_ID}"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_ALLOW_CODE_EVAL=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

wait_for_gpu_idle() {
  while true; do
    local used
    used=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | awk '{print $1}')
    if [[ "${used:-0}" -lt 2000 ]]; then
      break
    fi
    echo "$(date -Is) gpu ${GPU_ID} busy: ${used} MiB used; waiting before resumable queue starts"
    sleep 60
  done
}

run_eval() {
  local out_file="$1"
  shift
  "$PY" "$EVAL" \
    --out-file "$out_file" \
    --tasks "$TASKS" \
    --device cuda:0 \
    --dtype bfloat16 \
    --batch-size "$BATCH_SIZE" \
    --max-batch-size "$BATCH_SIZE" \
    --task-by-task \
    --trust-remote-code \
    --transformers-src "$TRANSFORMERS_SRC" \
    "$@"
}

echo "$(date -Is) W4-only resumable queue armed for ${MODEL_ID} on gpu ${GPU_ID}, tasks=${TASKS}, batch=${BATCH_SIZE}"
wait_for_gpu_idle
echo "$(date -Is) starting W4-only resumable queue for ${MODEL_ID} on gpu ${GPU_ID}"

run_eval "$ROOT/results/$MODEL_ID/fp_eval.json" \
  --model-spec "fp=$MODEL_PATH"

for bit in 4; do
  run_eval "$ROOT/results/$MODEL_ID/bit${bit}/eval.json" \
    --reuse-fp-results-file "$ROOT/results/$MODEL_ID/fp_eval.json" \
    --model-spec "w${bit}_mse=$ROOT/results/$MODEL_ID/bit${bit}/models/mse" \
    --model-spec "w${bit}_overlap_peak=$ROOT/results/$MODEL_ID/bit${bit}/models/weighted_overlap_head_focus_abnormal_peak"
done

"$PY" "$ROOT/scripts/build_report.py"
echo "$(date -Is) W4-only resumable queue finished for ${MODEL_ID} on gpu ${GPU_ID}"