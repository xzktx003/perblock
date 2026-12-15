#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
SOURCE_QUEUE="${LLAMA70_SOURCE_QUEUE:-$RESULT_ROOT/logs/llama31_70b_instruct_bf16_source_reference_after_qwen27_20261024}"
QUEUE_ROOT="${LLAMA70_AUTOROUND_QUEUE:-$RESULT_ROOT/logs/llama31_70b_instruct_autoround_after_bf16_20261024}"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama31_70b_instruct_autoround_unified_20261024.sh"
RESOURCE_HELPER="$PROJECT_ROOT/code/research_propagation/gpu28_six_card_resources_20261026.sh"
GPU_LIST=${LLAMA70_GPU_LIST:-0,1,2,3,4,5}

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Llama3.1-70B AutoRound already dispatched"
  exit 0
fi
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ -n "$old_state" && "$old_state" != Z ]]; then
      echo "dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
[[ -s "$RUNNER" ]] || { echo "missing Llama3.1-70B AutoRound runner" >&2; exit 2; }
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

while [[ ! -s "$SOURCE_QUEUE/DISPATCHED.txt" ]]; do sleep 60; done
SOURCE_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$SOURCE_QUEUE/DISPATCHED.txt")
[[ -n "$SOURCE_OUTPUT" ]] || { echo "BF16 source receipt lacks output path" >&2; exit 2; }
while [[ ! -s "$SOURCE_OUTPUT/COMPLETED.txt" && ! -s "$SOURCE_OUTPUT/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$SOURCE_OUTPUT/FAILED.txt" ]]; then
  printf 'status=skipped\nreason=BF16 source-reference run failed\nsource_output=%s\n' "$SOURCE_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi

[[ -s "$RESOURCE_HELPER" ]] || { echo "missing six-card resource helper: $RESOURCE_HELPER" >&2; exit 2; }
source "$RESOURCE_HELPER"
gpu28_six_card_wait_for_gpus "$GPU_LIST" 36864
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="llama31_70b_instruct_autoround_unified_seed42_$STAMP"
OUTPUT="$RESULT_ROOT/$LABEL"
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$QUEUE_ROOT/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nsource_output=%s\nstarted_at=%s\n' \
  "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$SOURCE_OUTPUT" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
