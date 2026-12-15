#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
STAMP=${1:-$(date +%Y%m%d-%H%M%S)}
DISPATCH_ROOT="$PROJECT_ROOT/code/research_propagation/results/table1_ifeval_gapfill_gpu28_$STAMP"
mkdir -p "$DISPATCH_ROOT"
printf 'stamp=%s\nstarted_at=%s\n' "$STAMP" "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/dispatch.txt"

run_one() {
  local gpu=$1
  local max_memory=$2
  local model_key=$3
  local condition=$4
  local model=$5
  local out="$RESULT_ROOT/${model_key}_gpu${gpu}_dispatch_${STAMP}"

  mkdir -p "$out"
  if [[ -s "$out/COMPLETED.txt" ]]; then
    printf 'already_complete=%s\n' "$out" >> "$DISPATCH_ROOT/lane_gpu${gpu}.log"
    return 0
  fi
  if [[ ! -s "$model/config.json" ]]; then
    printf 'status=blocked\nreason=checkpoint_config_missing\nmodel=%s\n' "$model" > "$out/FAILED.txt"
    printf 'blocked=%s\n' "$model_key" >> "$DISPATCH_ROOT/lane_gpu${gpu}.log"
    return 0
  fi

  printf 'launch=%s\ngpu=%s\nmax_memory=%s\nstarted_at=%s\n' \
    "$model_key" "$gpu" "$max_memory" "$(date --iso-8601=seconds)" \
    >> "$DISPATCH_ROOT/lane_gpu${gpu}.log"
  if bash "$RUNNER" "$gpu" "$model_key" "$condition" "$model" "$out" "$max_memory" \
      > "$out/launcher.log" 2>&1; then
    printf 'finished=%s\nstatus=complete\n' "$model_key" >> "$DISPATCH_ROOT/lane_gpu${gpu}.log"
  else
    status=$?
    printf 'finished=%s\nstatus=failed\nexit_code=%s\n' "$model_key" "$status" \
      >> "$DISPATCH_ROOT/lane_gpu${gpu}.log"
  fi
}

run_lane_gpu4() {
  run_one 4 48GiB qwen3_8b_anchor_ifeval \
    'Qwen3-8B AutoRound完整量化锚点' \
    /data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model
  run_one 4 48GiB qwen3_14b_anchor_ifeval \
    'Qwen3-14B AutoRound完整量化锚点' \
    /data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model
  run_one 4 48GiB qwen3_32b_anchor_ifeval \
    'Qwen3-32B AutoRound完整量化锚点' \
    /data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model
  run_one 4 48GiB llama31_8b_spcr_ifeval \
    'Llama3.1-8B-Instruct 完整SPCR模型' \
    /data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model
}

run_lane_gpu6() {
  printf 'status=delegated\nreason=GPU6 is outside the six-card whitelist; the six-card Qwen IFEval dispatcher owns these rows\n' \
    > "$DISPATCH_ROOT/lane_gpu6.log"
}

run_lane_gpu4 > "$DISPATCH_ROOT/lane_gpu4.out" 2>&1 &
lane_gpu4_pid=$!
run_lane_gpu6 > "$DISPATCH_ROOT/lane_gpu6.out" 2>&1 &
lane_gpu6_pid=$!
printf 'lane_gpu4_pid=%s\nlane_gpu6_pid=%s\n' "$lane_gpu4_pid" "$lane_gpu6_pid" >> "$DISPATCH_ROOT/dispatch.txt"

status=0
wait "$lane_gpu4_pid" || status=$?
wait "$lane_gpu6_pid" || status=$?
printf 'finished_at=%s\nexit_code=%s\n' "$(date --iso-8601=seconds)" "$status" >> "$DISPATCH_ROOT/dispatch.txt"
missing=()
for result in \
  "$RESULT_ROOT/qwen3_8b_anchor_ifeval_gpu4_dispatch_$STAMP" \
  "$RESULT_ROOT/qwen3_14b_anchor_ifeval_gpu4_dispatch_$STAMP" \
  "$RESULT_ROOT/qwen3_32b_anchor_ifeval_gpu4_dispatch_$STAMP" \
  "$RESULT_ROOT/llama31_8b_spcr_ifeval_gpu4_dispatch_$STAMP" \
  "$RESULT_ROOT/qwen3_8b_spcr_ifeval_gpu6_dispatch_$STAMP" \
  "$RESULT_ROOT/qwen3_14b_spcr_ifeval_gpu6_dispatch_$STAMP" \
  "$RESULT_ROOT/qwen3_32b_spcr_ifeval_gpu6_dispatch_$STAMP"; do
  [[ -s "$result/COMPLETED.txt" ]] || missing+=("$result")
done
if ((${#missing[@]} == 0)); then
  printf 'status=complete\ncompleted_cells=7\ncompleted_at=%s\n' \
    "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/COMPLETED.txt"
else
  printf 'status=partial\nmissing_or_failed=%s\nchecked_at=%s\n' \
    "${missing[*]}" "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/PARTIAL.txt"
fi
exit "$status"
