#!/usr/bin/env bash
set -euo pipefail

# Second effect-priority sweep, with the true frozen-queue capacity B=4.
# Args: optional run stamp (YYYYMMDD-HHMMSS)
STAMP=${1:-$(date +%Y%m%d-%H%M%S)}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
RUNNERS="$PROJECT_ROOT/code/research_propagation"
PID_MANIFEST="$RESULT_ROOT/gpu8_beta_sweep2_${STAMP}.tsv"

mkdir -p "$LOG_ROOT"
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[[ "$gpu_count" -eq 8 ]] || { echo "expected 8 visible GPUs, found $gpu_count" >&2; exit 2; }

launch() {
  local gpu=$1 label=$2 beta=$3 gamma=$4
  local out="$RESULT_ROOT/$label"
  [[ ! -e "$out" ]] || { echo "refusing to reuse $out" >&2; exit 2; }
  nohup bash "$RUNNERS/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh" \
    "$gpu" beta "$beta" "$label" 4 "$gamma" \
    > "$LOG_ROOT/$label.launch.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\t%s\t%s\t%s\n' "$gpu" "$label" "$pid" "$LOG_ROOT/$label.launch.log" >> "$PID_MANIFEST"
  printf 'started gpu=%s pid=%s beta=%s gamma=%s B=4 label=%s\n' "$gpu" "$pid" "$beta" "$gamma" "$label"
}

: > "$PID_MANIFEST"
date --iso-8601=seconds > "$RESULT_ROOT/gpu8_beta_sweep2_started_${STAMP}.txt"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader \
  > "$RESULT_ROOT/gpu8_beta_sweep2_prelaunch_${STAMP}.csv"

launch 0 "qwen3_8b_e13_beta009_gamma05_B4_${STAMP}" 0.09 0.5
launch 1 "qwen3_8b_e13_beta010_gamma05_B4_${STAMP}" 0.1 0.5
launch 2 "qwen3_8b_e13_beta0125_gamma05_B4_${STAMP}" 0.125 0.5
launch 3 "qwen3_8b_e13_beta015_gamma05_B4_${STAMP}" 0.15 0.5
launch 4 "qwen3_8b_e13_beta020_gamma05_B4_${STAMP}" 0.20 0.5
launch 5 "qwen3_8b_e13_beta005_gamma025_B4_${STAMP}" 0.05 0.25
launch 6 "qwen3_8b_e13_beta005_gamma075_B4_${STAMP}" 0.05 0.75
launch 7 "qwen3_8b_e13_beta005_gamma1_B4_${STAMP}" 0.05 1

printf 'launch_manifest=%s\n' "$PID_MANIFEST"
