#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh"
STAMP=$(date +%Y%m%d-%H%M%S)
MANIFEST="$RESULT_ROOT/gpu3_gpu5_beta_refine_${STAMP}.tsv"

mkdir -p "$LOG_ROOT"
: > "$MANIFEST"
for gpu in 3 5; do
  gpu_memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [[ "$gpu_memory" == 0 ]] || { echo "refusing to launch on GPU $gpu with ${gpu_memory} MiB in use" >&2; exit 2; }
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader \
  > "$RESULT_ROOT/gpu3_gpu5_beta_refine_prelaunch_${STAMP}.csv"

launch() {
  local gpu=$1 beta=$2 gamma=$3 label=$4
  nohup bash "$RUNNER" "$gpu" beta "$beta" "$label" 4 "$gamma" \
    > "$LOG_ROOT/$label.launch.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\t%s\t%s\t%s\n' "$gpu" "$label" "$pid" "$LOG_ROOT/$label.launch.log" >> "$MANIFEST"
  printf 'started gpu=%s pid=%s beta=%s gamma=%s label=%s\n' "$gpu" "$pid" "$beta" "$gamma" "$label"
}

launch 3 0.11 0.5 "qwen3_8b_e13_beta011_gamma05_B4_${STAMP}"
launch 5 0.11 1 "qwen3_8b_e13_beta011_gamma1_B4_${STAMP}"
date --iso-8601=seconds > "$RESULT_ROOT/gpu3_gpu5_beta_refine_started_${STAMP}.txt"
printf 'manifest=%s\n' "$MANIFEST"
