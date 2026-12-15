#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh"
GPU=5
BETA=0.11
GAMMA=1
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8b_e13_beta011_gamma1_B4_${STAMP}"
MANIFEST="$RESULT_ROOT/gpu5_beta011_gamma1_${STAMP}.tsv"

mkdir -p "$LOG_ROOT"
[[ -f "$RUNNER" ]] || { echo "missing runner: $RUNNER" >&2; exit 2; }
gpu_memory=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[[ "$gpu_memory" == 0 ]] || { echo "refusing to launch on GPU $GPU with ${gpu_memory} MiB in use" >&2; exit 2; }
[[ ! -e "$RESULT_ROOT/$LABEL" ]] || { echo "refusing to reuse $RESULT_ROOT/$LABEL" >&2; exit 2; }

: > "$MANIFEST"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader \
  > "$RESULT_ROOT/gpu5_beta011_gamma1_prelaunch_${STAMP}.csv"
nohup bash "$RUNNER" "$GPU" beta "$BETA" "$LABEL" 4 "$GAMMA" \
  > "$LOG_ROOT/$LABEL.launch.log" 2>&1 < /dev/null &
pid=$!
printf '%s\t%s\t%s\t%s\n' "$GPU" "$LABEL" "$pid" "$LOG_ROOT/$LABEL.launch.log" >> "$MANIFEST"
date --iso-8601=seconds > "$RESULT_ROOT/gpu5_beta011_gamma1_started_${STAMP}.txt"
printf 'started gpu=%s pid=%s beta=%s gamma=%s label=%s\n' "$GPU" "$pid" "$BETA" "$GAMMA" "$LABEL"
printf 'manifest=%s\n' "$MANIFEST"
