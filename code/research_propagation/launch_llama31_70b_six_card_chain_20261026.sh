#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULTS="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOGS="$RESULTS/logs"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
STAMP=${1:-retry28_20261026-1945}
QWEN_TABLE1_IFEVAL_QUEUE=${QWEN_TABLE1_IFEVAL_QUEUE:-$PROJECT_ROOT/code/research_propagation/results/table1_ifeval_gapfill_gpu28_20261026-191901}
QWEN27_IFEVAL_QUEUE=${QWEN27_IFEVAL_QUEUE:-$LOGS/qwen3_8_27b_ifeval_six_card_20261026-2015}
SOURCE_QUEUE="$LOGS/llama31_70b_source_gpu28_$STAMP"
ANCHOR_QUEUE="$LOGS/llama31_70b_autoround_gpu28_$STAMP"
SPCR_QUEUE="$LOGS/llama31_70b_spcr_gpu28_$STAMP"
IFEVAL_QUEUE="$LOGS/llama31_70b_ifeval_gpu28_$STAMP"
STATE="$PROJECT_ROOT/code/research_propagation/results/llama31_70b_six_card_chain_$STAMP"
mkdir -p "$STATE"

nohup env LLAMA70_MAX_MEMORY_PER_GPU=28GiB QWEN_TABLE1_IFEVAL_QUEUE="$QWEN_TABLE1_IFEVAL_QUEUE" \
  QWEN27_IFEVAL_QUEUE="$QWEN27_IFEVAL_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/wait_llama70_source_all_gpus_idle_gpu28_20261026.sh" \
  "$SOURCE_QUEUE" > "$STATE/source.log" 2>&1 < /dev/null &
SOURCE_PID=$!

nohup env LLAMA70_SOURCE_QUEUE="$SOURCE_QUEUE" LLAMA70_AUTOROUND_QUEUE="$ANCHOR_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_llama31_70b_autoround_after_bf16_20261024.sh" \
  > "$STATE/autoround.log" 2>&1 < /dev/null &
AUTOROUND_PID=$!

nohup env LLAMA70_AUTOROUND_QUEUE="$ANCHOR_QUEUE" LLAMA70_SPCR_QUEUE="$SPCR_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_llama31_70b_instruct_spcr_after_autoround_20261024.sh" \
  > "$STATE/spcr.log" 2>&1 < /dev/null &
SPCR_PID=$!

nohup env LLAMA70_SOURCE_QUEUE="$SOURCE_QUEUE" LLAMA70_AUTOROUND_QUEUE="$ANCHOR_QUEUE" \
  LLAMA70_SPCR_QUEUE="$SPCR_QUEUE" LLAMA70_IFEVAL_QUEUE="$IFEVAL_QUEUE" \
  QWEN_TABLE1_IFEVAL_QUEUE="$QWEN_TABLE1_IFEVAL_QUEUE" \
  "$PYTHON" "$PROJECT_ROOT/code/research_propagation/dispatch_llama31_70b_ifeval_missing_20261025.py" \
  > "$STATE/ifeval.log" 2>&1 < /dev/null &
IFEVAL_PID=$!

printf 'source_queue=%s\nanchor_queue=%s\nspcr_queue=%s\nifeval_queue=%s\n' \
  "$SOURCE_QUEUE" "$ANCHOR_QUEUE" "$SPCR_QUEUE" "$IFEVAL_QUEUE" > "$STATE/queues.txt"
printf 'source_watcher_pid=%s\nautoround_watcher_pid=%s\nspcr_watcher_pid=%s\nifeval_watcher_pid=%s\nstarted_at=%s\n' \
  "$SOURCE_PID" "$AUTOROUND_PID" "$SPCR_PID" "$IFEVAL_PID" "$(date --iso-8601=seconds)" > "$STATE/PIDS.txt"
cat "$STATE/PIDS.txt"
