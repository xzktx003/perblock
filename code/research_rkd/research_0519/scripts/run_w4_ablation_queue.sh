#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:-qwen3_8b}"
GPU_ID="${2:-0}"

ROOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
QUANT=/data01/home/chenzx/project/auto-round/research_rkd/research_0518/scripts/quantize_with_objective.py
PLOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0518/scripts/plot_output_distributions.py
REPORT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519/scripts/build_report.py
SUMMARY_PLOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519/scripts/plot_high_bit_overlap_advantage.py
TRANSFORMERS_SRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main
PROMPTS_FILE="$ROOT/data/probe_prompts.json"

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

BIT_ROOT="$ROOT/results/$MODEL_ID/bit4"
MODEL_ROOT="$BIT_ROOT/models"
FIGURE_ROOT="$ROOT/figures/$MODEL_ID/bit4"
BLOCK_WEIGHTS_FILE="$BIT_ROOT/blockwise_overlap_weights.json"
SUMMARY_FILE="$BIT_ROOT/overlap_summary.json"
OVERLAP_MODEL_DIR="$MODEL_ROOT/overlap"
OVERLAP_HEAD_MODEL_DIR="$MODEL_ROOT/overlap_head_focus"
OVERLAP_PEAK_MODEL_DIR="$MODEL_ROOT/weighted_overlap_head_focus_abnormal_peak"
MSE_MODEL_DIR="$MODEL_ROOT/mse"

mkdir -p "$ROOT/logs" "$MODEL_ROOT" "$FIGURE_ROOT"
LOCK_FILE="$ROOT/logs/${MODEL_ID}_gpu${GPU_ID}_w4_ablation.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "$(date -Is) another W4 ablation queue is already active for ${MODEL_ID} on gpu ${GPU_ID}"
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
    echo "$(date -Is) gpu ${GPU_ID} busy: ${used} MiB used; waiting before W4 ablation queue starts"
    sleep 60
  done
}

quantize_overlap_variant() {
  local output_dir="$1"
  shift
  if [[ -f "$output_dir/config.json" ]]; then
    echo "$(date -Is) skip existing -> $output_dir/config.json"
    return 0
  fi

  "$PY" "$QUANT" \
    --output-dir "$output_dir" \
    --objective dist_overlap \
    --output-distribution-block-weights-file "$BLOCK_WEIGHTS_FILE" \
    --model "$MODEL_PATH" \
    --dataset NeelNanda/pile-10k \
    --bits 4 \
    --group-size 128 \
    --seqlen 512 \
    --nsamples 128 \
    --iters 200 \
    --batch-size 8 \
    --device-map 0 \
    --output-distribution-temperature 0.5 \
    --output-distribution-topk 64 \
    --output-distribution-num-positions 32 \
    --force-llm-mode \
    --trust-remote-code \
    --transformers-src "$TRANSFORMERS_SRC" \
    "$@"
}

echo "$(date -Is) W4 ablation queue armed for ${MODEL_ID} on gpu ${GPU_ID}"
wait_for_gpu_idle
echo "$(date -Is) starting W4 ablation queue for ${MODEL_ID} on gpu ${GPU_ID}"

if [[ ! -f "$MSE_MODEL_DIR/config.json" ]]; then
  echo "missing MSE baseline model: $MSE_MODEL_DIR/config.json" >&2
  exit 3
fi
if [[ ! -f "$OVERLAP_PEAK_MODEL_DIR/config.json" ]]; then
  echo "missing overlap+head+peak model: $OVERLAP_PEAK_MODEL_DIR/config.json" >&2
  exit 4
fi
if [[ ! -f "$BLOCK_WEIGHTS_FILE" ]]; then
  echo "missing block weights file: $BLOCK_WEIGHTS_FILE" >&2
  exit 5
fi

echo "$(date -Is) quantizing overlap-only variant"
quantize_overlap_variant "$OVERLAP_MODEL_DIR"

echo "$(date -Is) quantizing overlap+head-focus variant"
quantize_overlap_variant \
  "$OVERLAP_HEAD_MODEL_DIR" \
  --output-distribution-head-focus-regularization 0.2 \
  --output-distribution-head-focus-topk 100 \
  --output-distribution-head-focus-temperature 0.35

echo "$(date -Is) redrawing four-panel output-overlap figures"
"$PY" "$PLOT" \
  --reference-model "fp=$MODEL_PATH" \
  --compare-model "w4_mse=$MSE_MODEL_DIR" \
  --compare-model "w4_overlap=$OVERLAP_MODEL_DIR" \
  --compare-model "w4_overlap_head_focus=$OVERLAP_HEAD_MODEL_DIR" \
  --compare-model "w4_overlap_peak=$OVERLAP_PEAK_MODEL_DIR" \
  --prompts-file "$PROMPTS_FILE" \
  --out-dir "$FIGURE_ROOT" \
  --summary-file "$SUMMARY_FILE" \
  --device cuda:0 \
  --dtype bfloat16 \
  --temperature 0.5 \
  --topk 64 \
  --plot-topk 100 \
  --display-head-topk 100 \
  --display-temperature 0.35 \
  --trust-remote-code \
  --transformers-src "$TRANSFORMERS_SRC"

echo "$(date -Is) refreshing W4 objective summary figure"
"$PY" "$SUMMARY_PLOT" --model-id "$MODEL_ID" --bit 4

echo "$(date -Is) rebuilding report"
"$PY" "$REPORT"

echo "$(date -Is) W4 ablation queue finished for ${MODEL_ID} on gpu ${GPU_ID}"