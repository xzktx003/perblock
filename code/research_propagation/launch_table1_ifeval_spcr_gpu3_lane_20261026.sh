#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
STAMP=${1:-20261026-191901}
DISPATCH_ROOT="$PROJECT_ROOT/code/research_propagation/results/table1_ifeval_spcr_gpu3_lane_$STAMP"
mkdir -p "$DISPATCH_ROOT"
printf 'gpu=3\noutput_alias_gpu=6\nstamp=%s\nstarted_at=%s\n' \
  "$STAMP" "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/dispatch.txt"

run_one() {
  local model_key=$1 condition=$2 model=$3 max_memory=$4
  local output="$RESULT_ROOT/${model_key}_gpu6_dispatch_$STAMP"
  mkdir -p "$output"
  printf 'model_key=%s\nphysical_gpu=3\nstarted_at=%s\n' \
    "$model_key" "$(date --iso-8601=seconds)" >> "$DISPATCH_ROOT/lane.log"
  if bash "$RUNNER" 3 "$model_key" "$condition" "$model" "$output" "$max_memory" \
      > "$output/launcher_gpu3.log" 2>&1; then
    printf 'model_key=%s\nstatus=complete\n' "$model_key" >> "$DISPATCH_ROOT/lane.log"
  else
    status=$?
    printf 'model_key=%s\nstatus=failed\nexit_code=%s\n' "$model_key" "$status" \
      >> "$DISPATCH_ROOT/lane.log"
  fi
}

SPCR8_OUT="$RESULT_ROOT/qwen3_8b_spcr_ifeval_gpu6_dispatch_$STAMP"
while [[ ! -s "$SPCR8_OUT/COMPLETED.txt" && ! -s "$SPCR8_OUT/FAILED.txt" ]]; do sleep 60; done
if [[ ! -s "$SPCR8_OUT/COMPLETED.txt" ]]; then
  if [[ -e "$SPCR8_OUT/qwen3_8b_spcr_ifeval.json" ]]; then
    mv "$SPCR8_OUT/qwen3_8b_spcr_ifeval.json" \
      "$SPCR8_OUT/qwen3_8b_spcr_ifeval_failed_attempt_$(date +%Y%m%d-%H%M%S).json"
  fi
  mv "$SPCR8_OUT/FAILED.txt" "$SPCR8_OUT/FAILED_before_gpu3_retry_$(date +%Y%m%d-%H%M%S).txt"
  run_one qwen3_8b_spcr_ifeval \
    'Qwen3-8B 完整SPCR模型' \
    "$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_8b_e13_candidate_budget16_20261021-2220/quality/quality/final/model" \
    28GiB
fi
run_one qwen3_14b_spcr_ifeval \
  'Qwen3-14B 完整SPCR模型' \
  "$PROJECT_ROOT/code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model" \
  28GiB
run_one qwen3_32b_spcr_ifeval \
  'Qwen3-32B 完整SPCR模型' \
  "$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model" \
  28GiB

printf 'status=complete\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" \
  > "$DISPATCH_ROOT/COMPLETED.txt"
