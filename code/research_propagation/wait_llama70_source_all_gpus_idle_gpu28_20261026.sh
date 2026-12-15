#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULTS="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama31_70b_instruct_bf16_source_reference_20261024.sh"
QUEUE=${1:?queue root required}
RESOURCE_HELPER="$PROJECT_ROOT/code/research_propagation/gpu28_six_card_resources_20261026.sh"
PPL_REFERENCE_ROOT=${LLAMA70_PPL_REFERENCE_ROOT:-$RESULTS/llama31_70b_instruct_bf16_source_reference_20261026-084335}
GPU_LIST=${LLAMA70_GPU_LIST:-0,1,2,3}
INITIAL_IFEVAL_QUEUE=${LLAMA70_INITIAL_IFEVAL_QUEUE:-}
mkdir -p "$QUEUE"
if [[ -s "$QUEUE/DISPATCHED.txt" || -s "$QUEUE/SKIPPED.txt" ]]; then exit 0; fi
if [[ -s "$QUEUE/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE/watcher.pid")
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    [[ "$state" == Z ]] || exit 0
  fi
fi
printf '%s\n' "$$" > "$QUEUE/watcher.pid"
printf 'pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE/watcher_state.txt"
[[ -s "$RUNNER" ]] || { echo "missing runner: $RUNNER" >&2; exit 2; }

[[ -s "$RESOURCE_HELPER" ]] || { echo "missing eight-GPU resource helper: $RESOURCE_HELPER" >&2; exit 2; }
source "$RESOURCE_HELPER"
if [[ -n "$INITIAL_IFEVAL_QUEUE" ]]; then
  while [[ ! -s "$INITIAL_IFEVAL_QUEUE/COMPLETED.txt" \
       && ! -s "$INITIAL_IFEVAL_QUEUE/PARTIAL.txt" \
       && ! -s "$INITIAL_IFEVAL_QUEUE/FAILED.txt" ]]; do
    sleep 60
  done
fi
# Keep the 70B source on four cards so complementary gap-filling jobs can use
# the other four cards concurrently, while the shared process limit stays at six.
gpu28_six_card_wait_for_gpus "$GPU_LIST" 36864
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="llama31_70b_instruct_bf16_source_reference_$STAMP"
OUTPUT="$RESULTS/$LABEL"
nohup env LLAMA70_PPL_REFERENCE_ROOT="$PPL_REFERENCE_ROOT" \
  LLAMA70_IFEVAL_REFERENCE_RESULT="${LLAMA70_IFEVAL_REFERENCE_RESULT:-}" \
  LLAMA70_MAX_MEMORY_PER_GPU="${LLAMA70_MAX_MEMORY_PER_GPU:-36GiB}" \
  bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$QUEUE/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nppl_reference_root=%s\nstarted_at=%s\n' \
  "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$PPL_REFERENCE_ROOT" "$(date --iso-8601=seconds)" > "$QUEUE/DISPATCHED.txt"
wait "$RUN_PID" || true
if [[ -s "$OUTPUT/COMPLETED.txt" ]]; then
  printf 'status=complete\noutput=%s\ncompleted_at=%s\n' "$OUTPUT" "$(date --iso-8601=seconds)" > "$QUEUE/COMPLETED.txt"
else
  printf 'status=failed\noutput=%s\nfailed_at=%s\n' "$OUTPUT" "$(date --iso-8601=seconds)" > "$QUEUE/FAILED.txt"
fi
