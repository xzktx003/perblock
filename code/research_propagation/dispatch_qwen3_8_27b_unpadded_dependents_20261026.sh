#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
ANCHOR_QUEUE="${QWEN27_ANCHOR_QUEUE:-$LOG_ROOT/qwen3_8_27b_autoround_unpadded_mask_retry_20261026}"
PREFLIGHT_QUEUE="${QWEN27_PREFLIGHT_QUEUE:-$LOG_ROOT/qwen3_8_27b_spcr_preflight_unpadded_mask_retry_20261026}"
SPCR_QUEUE="${QWEN27_SPCR_QUEUE:-$LOG_ROOT/qwen3_8_27b_spcr_unpadded_mask_retry_20261026}"
IFEVAL_QUEUE="${QWEN27_IFEVAL_QUEUE:-$LOG_ROOT/qwen3_8_27b_ifeval_unpadded_mask_retry_20261026}"
TABLE3_QUEUE="${QWEN27_TABLE3_QUEUE:-$LOG_ROOT/qwen3_8_27b_table3_unpadded_mask_retry_20261026}"
CHAIN="${QWEN27_DEPENDENTS_CHAIN:-$LOG_ROOT/qwen3_8_27b_unpadded_dependents_20261026}"

mkdir -p "$CHAIN"
if [[ -s "$CHAIN/DISPATCHED.txt" ]]; then
  echo "Qwen3.8-27B dependent recovery watchers already dispatched"
  exit 0
fi

nohup env QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" QWEN27_PREFLIGHT_QUEUE="$PREFLIGHT_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024.sh" \
  > "$CHAIN/preflight_watcher.log" 2>&1 < /dev/null &
PREFLIGHT_PID=$!

nohup env QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" QWEN27_PREFLIGHT_QUEUE="$PREFLIGHT_QUEUE" \
  QWEN27_SPCR_QUEUE="$SPCR_QUEUE" \
  bash "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_spcr_e13_after_preflight_20261024.sh" \
  > "$CHAIN/spcr_watcher.log" 2>&1 < /dev/null &
SPCR_PID=$!

nohup env QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" QWEN27_SPCR_QUEUE="$SPCR_QUEUE" \
  QWEN27_TABLE3_QUEUE="$TABLE3_QUEUE" \
  "$PYTHON" "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_table3_maskfix_20261026.py" \
  > "$CHAIN/table3_watcher.log" 2>&1 < /dev/null &
TABLE3_PID=$!

nohup bash -c '
  set -Eeuo pipefail
  ANCHOR_QUEUE="$1"
  SPCR_QUEUE="$2"
  IFEVAL_QUEUE="$3"
  CHAIN="$4"
  PROJECT_ROOT="$5"
  PYTHON="$6"
  while [[ ! -s "$ANCHOR_QUEUE/DISPATCHED.txt" && ! -s "$ANCHOR_QUEUE/SKIPPED.txt" ]]; do sleep 60; done
  ANCHOR_OUTPUT=$(awk -F= '\''$1 == "output" {print $2; exit}'\'' "$ANCHOR_QUEUE/DISPATCHED.txt" 2>/dev/null || true)
  if [[ -n "$ANCHOR_OUTPUT" ]]; then
    while [[ ! -s "$ANCHOR_OUTPUT/COMPLETED.txt" && ! -s "$ANCHOR_OUTPUT/FAILED.txt" ]]; do sleep 60; done
  fi
  while [[ ! -s "$SPCR_QUEUE/DISPATCHED.txt" && ! -s "$SPCR_QUEUE/SKIPPED.txt" ]]; do sleep 60; done
  SPCR_OUTPUT=$(awk -F= '\''$1 == "output" {print $2; exit}'\'' "$SPCR_QUEUE/DISPATCHED.txt" 2>/dev/null || true)
  if [[ -n "$SPCR_OUTPUT" ]]; then
    while [[ ! -s "$SPCR_OUTPUT/COMPLETED.txt" && ! -s "$SPCR_OUTPUT/FAILED.txt" ]]; do sleep 60; done
  fi
  exec env QWEN27_ANCHOR_QUEUE="$ANCHOR_QUEUE" QWEN27_SPCR_QUEUE="$SPCR_QUEUE" \
    QWEN27_IFEVAL_QUEUE="$IFEVAL_QUEUE" "$PYTHON" \
    "$PROJECT_ROOT/code/research_propagation/dispatch_qwen3_8_27b_ifeval_maskfix_20261026.py"
' qwen27-ifeval-gate "$ANCHOR_QUEUE" "$SPCR_QUEUE" "$IFEVAL_QUEUE" "$CHAIN" "$PROJECT_ROOT" "$PYTHON" \
  > "$CHAIN/ifeval_after_spcr_gate.log" 2>&1 < /dev/null &
IFEVAL_GATE_PID=$!

printf 'status=dispatched\nanchor_queue=%s\npreflight_queue=%s\nspcr_queue=%s\nifeval_queue=%s\ntable3_queue=%s\npreflight_pid=%s\nspcr_pid=%s\nifeval_gate_pid=%s\ntable3_pid=%s\nstarted_at=%s\n' \
  "$ANCHOR_QUEUE" "$PREFLIGHT_QUEUE" "$SPCR_QUEUE" "$IFEVAL_QUEUE" "$TABLE3_QUEUE" \
  "$PREFLIGHT_PID" "$SPCR_PID" "$IFEVAL_GATE_PID" "$TABLE3_PID" "$(date --iso-8601=seconds)" \
  > "$CHAIN/DISPATCHED.txt"
cat "$CHAIN/DISPATCHED.txt"
