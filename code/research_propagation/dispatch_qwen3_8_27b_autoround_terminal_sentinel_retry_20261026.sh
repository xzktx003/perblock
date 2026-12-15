#!/usr/bin/env bash
set -Eeuo pipefail

# Retry the Qwen3.8-27B anchor after validating AutoRound's forced final-token
# attention-mask sentinel. The four GPUs intentionally share with running work;
# memory headroom is checked against the previous successful allocation profile.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_8_27b_autoround_terminal_sentinel_retry_20261026"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_autoround_unified_20261024.sh"
GPU_LIST="0,2,3,7"

mkdir -p "$QUEUE_ROOT"
exec 9>"$QUEUE_ROOT/dispatch.lock"
flock -n 9 || exit 0
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Qwen3.8-27B terminal-sentinel retry already dispatched"
  exit 0
fi
[[ -s "$RUNNER" ]] || { echo "missing Qwen3.8-27B AutoRound runner" >&2; exit 2; }

gpu_has_headroom() {
  local gpu free required
  gpu=$1
  free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')
  [[ "$free" =~ ^[0-9]+$ ]] || return 1
  if [[ "$gpu" == 0 ]]; then
    required=37888 # First visible device held 34,274 MiB in the prior attempt.
  else
    required=8192 # Other shards peaked below 5,200 MiB.
  fi
  (( free >= required ))
}

while :; do
  ready=1
  for gpu in 0 2 3 7; do
    gpu_has_headroom "$gpu" || ready=0
  done
  (( ready )) && break
  printf 'waiting_for_memory_headroom=%s at %s\n' "$GPU_LIST" "$(date --iso-8601=seconds)" \
    >> "$QUEUE_ROOT/dispatcher.log"
  sleep 30
done

STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8_27b_autoround_unified_seed42_$STAMP"
OUTPUT="$RESULT_ROOT/$LABEL"
[[ ! -e "$OUTPUT" ]] || { echo "refusing existing output: $OUTPUT" >&2; exit 2; }
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" \
  > "$QUEUE_ROOT/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nstarted_at=%s\nmask_policy=validate exact AutoRound final-token sentinel then drop for causal SDPA\n' \
  "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$(date --iso-8601=seconds)" \
  > "$QUEUE_ROOT/DISPATCHED.txt"
printf 'status=running\nrunner_pid=%s\noutput=%s\nstarted_at=%s\n' \
  "$RUN_PID" "$OUTPUT" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/RUNNING.txt"
cat "$QUEUE_ROOT/DISPATCHED.txt"
