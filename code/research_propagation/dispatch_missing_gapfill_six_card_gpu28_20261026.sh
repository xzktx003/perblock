#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULTS="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOGS="$RESULTS/logs"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
STAMP=${1:-20261026-191458}
LLAMA70_STAMP=${LLAMA70_STAMP:-retry28_20261026-1945}
ACTIVE_ROOT="$PROJECT_ROOT/code/research_propagation/results/gpu28_missing_experiments_six_card_$STAMP"
QUEUE_ROOT="$ACTIVE_ROOT/queues"
QWEN27_ANCHOR_QUEUE="$LOGS/qwen3_8_27b_autoround_gpu28_$STAMP"
QWEN27_SOURCE_QUEUE="$LOGS/qwen3_8_27b_source_gpu28_$STAMP"
QWEN27_PREFLIGHT_QUEUE="$LOGS/qwen3_8_27b_spcr_preflight_gpu28_$STAMP"
QWEN27_SPCR_QUEUE="$LOGS/qwen3_8_27b_spcr_gpu28_$STAMP"
QWEN27_IFEVAL_QUEUE="$LOGS/qwen3_8_27b_ifeval_six_card_20261026-2015"
QWEN_IFEVAL_QUEUE="$PROJECT_ROOT/code/research_propagation/results/table1_ifeval_gapfill_gpu28_20261026-191901"
LLAMA70_SOURCE_QUEUE="$LOGS/llama31_70b_source_gpu28_$LLAMA70_STAMP"
LLAMA70_AUTOROUND_QUEUE="$LOGS/llama31_70b_autoround_gpu28_$LLAMA70_STAMP"
LLAMA70_SPCR_QUEUE="$LOGS/llama31_70b_spcr_gpu28_$LLAMA70_STAMP"
LLAMA70_IFEVAL_QUEUE="$LOGS/llama31_70b_ifeval_gpu28_$LLAMA70_STAMP"
DISPATCHER_STATE="$RESULTS/dispatchers_gpu28_six_card_20261026-2015"

mkdir -p "$QUEUE_ROOT" "$DISPATCHER_STATE" "$QWEN27_ANCHOR_QUEUE" "$QWEN27_SOURCE_QUEUE"
QWEN27_ANCHOR_OUTPUT="$RESULTS/qwen3_8_27b_autoround_unified_seed42_$STAMP"
QWEN27_SOURCE_OUTPUT="$RESULTS/qwen3_8_27b_bf16_source_reference_$STAMP"
[[ -d "$QWEN27_ANCHOR_OUTPUT/autoround" ]] || {
  echo "active Qwen3.8-27B AutoRound output is missing: $QWEN27_ANCHOR_OUTPUT" >&2
  exit 2
}

if [[ ! -s "$QWEN27_ANCHOR_QUEUE/DISPATCHED.txt" ]]; then
  printf 'status=dispatched\nlabel=qwen3_8_27b_autoround_unified_seed42_%s\noutput=%s\nstarted_at=%s\n' \
    "$STAMP" "$QWEN27_ANCHOR_OUTPUT" "$(date --iso-8601=seconds)" \
    > "$QWEN27_ANCHOR_QUEUE/DISPATCHED.txt"
fi
if [[ -d "$QWEN27_SOURCE_OUTPUT" && ! -s "$QWEN27_SOURCE_QUEUE/DISPATCHED.txt" ]]; then
  printf 'status=dispatched\nlabel=qwen3_8_27b_bf16_source_reference_%s\ngpu_list=0,1,2\noutput=%s\nstarted_at=%s\n' \
    "$STAMP" "$QWEN27_SOURCE_OUTPUT" "$(date --iso-8601=seconds)" \
    > "$QWEN27_SOURCE_QUEUE/DISPATCHED.txt"
fi

nohup env QWEN27_ANCHOR_QUEUE="$QWEN27_ANCHOR_QUEUE" \
  QWEN27_PREFLIGHT_QUEUE="$QWEN27_PREFLIGHT_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024.sh" \
  > "$QUEUE_ROOT/qwen27_preflight_watcher.log" 2>&1 < /dev/null &
PREFLIGHT_PID=$!

nohup env QWEN27_ANCHOR_QUEUE="$QWEN27_ANCHOR_QUEUE" \
  QWEN27_PREFLIGHT_QUEUE="$QWEN27_PREFLIGHT_QUEUE" \
  QWEN27_SPCR_QUEUE="$QWEN27_SPCR_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_e13_after_preflight_20261024.sh" \
  > "$QUEUE_ROOT/qwen27_spcr_watcher.log" 2>&1 < /dev/null &
SPCR_PID=$!

nohup env QWEN27_ANCHOR_QUEUE="$QWEN27_ANCHOR_QUEUE" \
  QWEN27_SPCR_QUEUE="$QWEN27_SPCR_QUEUE" \
  QWEN27_IFEVAL_QUEUE="$QWEN27_IFEVAL_QUEUE" \
  "$PYTHON" "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_ifeval_maskfix_20261026.py" \
  > "$QUEUE_ROOT/qwen27_ifeval_watcher.log" 2>&1 < /dev/null &
IFEVAL_PID=$!

nohup bash "$PROJECT_ROOT/code/research_propagation/wait_table1_ifeval_batch_gpu28_20261026.sh" \
  "$QWEN_IFEVAL_QUEUE" > "$QUEUE_ROOT/qwen_ifeval_completion_watcher.log" 2>&1 < /dev/null &
QWEN_IFEVAL_PID=$!

nohup env QWEN_TABLE1_IFEVAL_QUEUE="$QWEN_IFEVAL_QUEUE" QWEN27_IFEVAL_QUEUE="$QWEN27_IFEVAL_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/launch_llama31_70b_six_card_chain_20261026.sh" \
  "$LLAMA70_STAMP" > "$QUEUE_ROOT/llama70_six_card_chain.log" 2>&1 < /dev/null &
LLAMA70_PID=$!

nohup env QWEN27_IFEVAL_QUEUE="$QWEN27_IFEVAL_QUEUE" \
  LLAMA70_SOURCE_QUEUE="$LLAMA70_SOURCE_QUEUE" LLAMA70_AUTOROUND_QUEUE="$LLAMA70_AUTOROUND_QUEUE" \
  LLAMA70_SPCR_QUEUE="$LLAMA70_SPCR_QUEUE" LLAMA70_IFEVAL_QUEUE="$LLAMA70_IFEVAL_QUEUE" \
  "$PYTHON" "$PROJECT_ROOT/code/research_propagation/dispatch_table3_blank_pairs_gpu28_20261026.py" \
  > "$QUEUE_ROOT/table3_six_card_dispatcher.log" 2>&1 < /dev/null &
TABLE3_PID=$!

printf 'status=dispatched\nqwen27_anchor_queue=%s\nqwen27_source_queue=%s\nqwen27_spcr_queue=%s\nqwen27_ifeval_queue=%s\nllama70_source_queue=%s\nllama70_autoround_queue=%s\nllama70_spcr_queue=%s\nllama70_ifeval_queue=%s\nqwen27_spcr_watcher_pid=%s\nqwen27_ifeval_watcher_pid=%s\nqwen_table1_observer_pid=%s\nllama70_chain_launcher_pid=%s\ntable3_dispatcher_pid=%s\nstarted_at=%s\n' \
  "$QWEN27_ANCHOR_QUEUE" "$QWEN27_SOURCE_QUEUE" "$QWEN27_SPCR_QUEUE" "$QWEN27_IFEVAL_QUEUE" \
  "$LLAMA70_SOURCE_QUEUE" "$LLAMA70_AUTOROUND_QUEUE" "$LLAMA70_SPCR_QUEUE" "$LLAMA70_IFEVAL_QUEUE" \
  "$SPCR_PID" "$IFEVAL_PID" "$QWEN_IFEVAL_PID" "$LLAMA70_PID" "$TABLE3_PID" "$(date --iso-8601=seconds)" \
  > "$QUEUE_ROOT/DISPATCHED.txt"
cat "$QUEUE_ROOT/DISPATCHED.txt"
