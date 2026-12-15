#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
ANCHOR_QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_autoround_maskfix_retry_20261026"
PREFLIGHT_QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_spcr_adapter_preflight_maskfix_20261026"
SPCR_QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_spcr_e13_maskfix_20261026"
CHAIN="$RESULT_ROOT/logs/qwen3_8_27b_spcr_after_maskfix_20261026"
PREFLIGHT_DISPATCHER="$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024.sh"
SPCR_DISPATCHER="$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_e13_after_preflight_20261024.sh"

mkdir -p "$CHAIN"
[[ -s "$ANCHOR_QUEUE/DISPATCHED.txt" ]] || { echo "AutoRound recovery has not been dispatched" >&2; exit 2; }
if [[ -s "$CHAIN/DISPATCHED.txt" ]]; then
  echo "SPCR recovery chain already dispatched"
  exit 0
fi
[[ -s "$PREFLIGHT_DISPATCHER" && -s "$SPCR_DISPATCHER" ]] || {
  echo "missing Qwen3.8-27B downstream dispatcher" >&2
  exit 2
}

nohup env QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" QWEN27_PREFLIGHT_QUEUE="$PREFLIGHT_QUEUE" \
  bash "$PREFLIGHT_DISPATCHER" > "$CHAIN/preflight_dispatcher.log" 2>&1 < /dev/null &
PREFLIGHT_PID=$!
nohup env QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" QWEN27_PREFLIGHT_QUEUE="$PREFLIGHT_QUEUE" \
  QWEN27_SPCR_QUEUE="$SPCR_QUEUE" bash "$SPCR_DISPATCHER" \
  > "$CHAIN/spcr_dispatcher.log" 2>&1 < /dev/null &
SPCR_PID=$!
printf 'status=dispatched\nanchor_queue=%s\npreflight_queue=%s\nspcr_queue=%s\npreflight_dispatcher_pid=%s\nspcr_dispatcher_pid=%s\nstarted_at=%s\n' \
  "$ANCHOR_QUEUE" "$PREFLIGHT_QUEUE" "$SPCR_QUEUE" "$PREFLIGHT_PID" "$SPCR_PID" \
  "$(date --iso-8601=seconds)" > "$CHAIN/DISPATCHED.txt"
printf 'preflight_dispatcher_pid=%s\nspcr_dispatcher_pid=%s\nchain=%s\n' \
  "$PREFLIGHT_PID" "$SPCR_PID" "$CHAIN"
