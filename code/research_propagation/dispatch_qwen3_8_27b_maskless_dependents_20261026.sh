#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
CHAIN="$LOG_ROOT/qwen3_8_27b_maskless_retry_20261026"
ANCHOR_QUEUE="$LOG_ROOT/qwen3_8_27b_autoround_maskless_retry_20261026"
PREFLIGHT_QUEUE="$LOG_ROOT/qwen3_8_27b_spcr_adapter_preflight_maskless_retry_20261026"
SPCR_QUEUE="$LOG_ROOT/qwen3_8_27b_spcr_e13_maskless_retry_20261026"
IFEVAL_QUEUE="$LOG_ROOT/qwen3_8_27b_ifeval_maskless_retry_20261026"
TABLE3_QUEUE="$LOG_ROOT/qwen3_8_27b_table3_maskless_retry_20261026"

mkdir -p "$CHAIN"
if [[ -s "$CHAIN/DISPATCHED.txt" ]]; then
  echo "Qwen3.8-27B maskless retry chain already dispatched"
  exit 0
fi

nohup env \
  QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" \
  QWEN27_PREFLIGHT_QUEUE="$PREFLIGHT_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024.sh" \
  > "$CHAIN/adapter_preflight_watcher.log" 2>&1 < /dev/null &
PREFLIGHT_PID=$!

nohup env \
  QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" \
  QWEN27_PREFLIGHT_QUEUE="$PREFLIGHT_QUEUE" \
  QWEN27_SPCR_QUEUE="$SPCR_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_e13_after_preflight_20261024.sh" \
  > "$CHAIN/spcr_e13_watcher.log" 2>&1 < /dev/null &
SPCR_PID=$!

nohup env \
  QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" \
  QWEN27_SPCR_QUEUE="$SPCR_QUEUE" \
  QWEN27_IFEVAL_QUEUE="$IFEVAL_QUEUE" \
  "$PYTHON" \
  "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_ifeval_maskfix_20261026.py" \
  > "$CHAIN/ifeval_watcher.log" 2>&1 < /dev/null &
IFEVAL_PID=$!

nohup env \
  QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" \
  QWEN27_SPCR_QUEUE="$SPCR_QUEUE" \
  QWEN27_TABLE3_QUEUE="$TABLE3_QUEUE" \
  "$PYTHON" \
  "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_table3_maskfix_20261026.py" \
  > "$CHAIN/table3_watcher.log" 2>&1 < /dev/null &
TABLE3_PID=$!

nohup bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_autoround_maskless_retry_20261026.sh" \
  > "$CHAIN/autoround_dispatcher.log" 2>&1 < /dev/null &
ANCHOR_PID=$!

printf 'status=dispatched\nanchor_queue=%s\npreflight_queue=%s\nspcr_queue=%s\nifeval_queue=%s\ntable3_queue=%s\nanchor_dispatcher_pid=%s\npreflight_watcher_pid=%s\nspcr_watcher_pid=%s\nifeval_watcher_pid=%s\ntable3_watcher_pid=%s\nstarted_at=%s\n' \
  "$ANCHOR_QUEUE" "$PREFLIGHT_QUEUE" "$SPCR_QUEUE" "$IFEVAL_QUEUE" "$TABLE3_QUEUE" \
  "$ANCHOR_PID" "$PREFLIGHT_PID" "$SPCR_PID" "$IFEVAL_PID" "$TABLE3_PID" "$(date --iso-8601=seconds)" \
  > "$CHAIN/DISPATCHED.txt"
cat "$CHAIN/DISPATCHED.txt"
