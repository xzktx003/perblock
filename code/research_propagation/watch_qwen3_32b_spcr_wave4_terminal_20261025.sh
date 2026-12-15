#!/usr/bin/env bash
set -euo pipefail

# Close the single-run Wave-4 queue after its only dispatched trial reaches a
# terminal receipt. Downstream Table-1/Table-3 dispatchers use this marker as a
# barrier; the original ad-hoc launch did not create one.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_32b_spcr_e13_remaining_wave4_20261023"
LABEL=qwen3_32b_spcr_e13_b035g060_20261024-032418
OUTPUT="$RESULT_ROOT/$LABEL"
LAUNCH_MARKER="$QUEUE_ROOT/b035g060.launched"

mkdir -p "$QUEUE_ROOT"
[[ -s "$LAUNCH_MARKER" ]] || { echo "missing launch receipt: $LAUNCH_MARKER" >&2; exit 2; }

launched_count=$(find "$QUEUE_ROOT" -maxdepth 1 -type f -name '*.launched' | wc -l)
[[ "$launched_count" -eq 1 ]] || {
  echo "expected one Wave-4 trial, found $launched_count; refusing to close queue" >&2
  exit 3
}

if [[ -s "$QUEUE_ROOT/ALL_COMPLETED.txt" ]]; then
  exit 0
fi

printf 'pid=%s\nstarted_at=%s\nlabel=%s\n' \
  "$$" "$(date --iso-8601=seconds)" "$LABEL" > "$QUEUE_ROOT/completion_watcher.pid"

while [[ ! -s "$OUTPUT/COMPLETED.txt" && ! -s "$OUTPUT/FAILED.txt" ]]; do
  runner_pid=$(awk -F= '$1 == "runner_pid" {print $2; exit}' "$LAUNCH_MARKER")
  if [[ "$runner_pid" =~ ^[0-9]+$ ]] && ! kill -0 "$runner_pid" 2>/dev/null; then
    sleep 60
    if [[ ! -s "$OUTPUT/COMPLETED.txt" && ! -s "$OUTPUT/FAILED.txt" ]]; then
      printf 'status=failed\nreason=runner_exited_without_terminal_receipt\nrunner_pid=%s\n' \
        "$runner_pid" > "$OUTPUT/FAILED.txt"
      break
    fi
  fi
  sleep 300
done

if [[ -s "$OUTPUT/COMPLETED.txt" ]]; then
  run_status=$(awk -F= '$1 == "status" {print $2; exit}' "$OUTPUT/COMPLETED.txt")
  printf 'status=%s\nexpected=1\ncompleted=1\nfailed=0\nlabel=%s\noutput=%s\ncompleted_at=%s\n' \
    "${run_status:-complete}" "$LABEL" "$OUTPUT" "$(date --iso-8601=seconds)" \
    > "$QUEUE_ROOT/ALL_COMPLETED.txt"
else
  printf 'status=partial\nexpected=1\ncompleted=0\nfailed=1\nlabel=%s\noutput=%s\ncompleted_at=%s\n' \
    "$LABEL" "$OUTPUT" "$(date --iso-8601=seconds)" \
    > "$QUEUE_ROOT/ALL_COMPLETED.txt"
fi
