#!/usr/bin/env bash
set -euo pipefail

# Launch one timestamped Feishu-gap experiment on each of server 28's GPUs.
# Args: optional run stamp (YYYYMMDD-HHMMSS)
STAMP=${1:-$(date +%Y%m%d-%H%M%S)}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
RUNNERS="$PROJECT_ROOT/code/research_propagation"
PID_MANIFEST="$RESULT_ROOT/gpu8_launch_pids_${STAMP}.tsv"

mkdir -p "$LOG_ROOT"
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[[ "$gpu_count" -eq 8 ]] || { echo "expected 8 visible GPUs, found $gpu_count" >&2; exit 2; }

launch() {
  local gpu=$1 label=$2
  shift 2
  [[ ! -e "$RESULT_ROOT/$label" ]] || { echo "refusing to reuse $RESULT_ROOT/$label" >&2; exit 2; }
  nohup "$@" > "$LOG_ROOT/$label.launch.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\t%s\t%s\t%s\n' "$gpu" "$label" "$pid" "$LOG_ROOT/$label.launch.log" >> "$PID_MANIFEST"
  echo "started gpu=$gpu pid=$pid label=$label"
}

: > "$PID_MANIFEST"
date --iso-8601=seconds > "$RESULT_ROOT/gpu8_launch_started_${STAMP}.txt"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader > "$RESULT_ROOT/gpu8_prelaunch_gpu_snapshot_${STAMP}.csv"

# Effect-priority sweep around the strongest observed setting (beta=.05,
# gamma=.5, candidate budget=16), followed by a larger-budget check.
launch 0 "qwen3_8b_e13_beta0025_gamma05_budget16_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh" 0 beta 0.025 "qwen3_8b_e13_beta0025_gamma05_budget16_${STAMP}" 16 0.5
launch 1 "qwen3_8b_e13_beta0040_gamma05_budget16_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh" 1 beta 0.04 "qwen3_8b_e13_beta0040_gamma05_budget16_${STAMP}" 16 0.5
launch 2 "qwen3_8b_e13_beta0060_gamma05_budget16_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh" 2 beta 0.06 "qwen3_8b_e13_beta0060_gamma05_budget16_${STAMP}" 16 0.5
launch 3 "qwen3_8b_e13_beta0075_gamma05_budget16_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh" 3 beta 0.075 "qwen3_8b_e13_beta0075_gamma05_budget16_${STAMP}" 16 0.5
launch 4 "qwen3_8b_e13_beta0050_gamma05_budget32_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh" 4 beta 0.05 "qwen3_8b_e13_beta0050_gamma05_budget32_${STAMP}" 32 0.5

# Fill the missing conditional-composition rows using the frozen E13 B=4 library.
LIBRARY_RUN_DIR="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021/qwen3_8b_e13_fixed_library_B4_20261021-1910/run"
LIBRARY_LANE=qwen3_8b_e13_fixed_library_B4_20261021-1910
launch 5 "qwen3_8b_e13_S1_conditional_gateon_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_composition_gate_20261021.sh" 5 sequential on "qwen3_8b_e13_S1_conditional_gateon_${STAMP}" "$LIBRARY_RUN_DIR" "$LIBRARY_LANE"
launch 6 "qwen3_8b_e13_S3_conditional_gateoff_${STAMP}" bash "$RUNNERS/run_feishu_qwen3_8b_e13_composition_gate_20261021.sh" 6 sequential off "qwen3_8b_e13_S3_conditional_gateoff_${STAMP}" "$LIBRARY_RUN_DIR" "$LIBRARY_LANE"

# Refresh the incomplete Llama-2-7B AutoRound main-table baseline record.
launch 7 "llama2_7b_autoround_quality_${STAMP}" bash "$RUNNERS/run_llama2_7b_autoround_quality_20261021.sh" 7 "llama2_7b_autoround_quality_${STAMP}"

echo "launch_manifest=$PID_MANIFEST"
