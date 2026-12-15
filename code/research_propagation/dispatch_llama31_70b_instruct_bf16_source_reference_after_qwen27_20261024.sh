#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QWEN27_QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_bf16_source_reference_after_qwen32_20261024"
QWEN27_AUTOROUND_QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_autoround_after_bf16_20261024"
QUEUE_ROOT="$RESULT_ROOT/logs/llama31_70b_instruct_bf16_source_reference_after_qwen27_20261024"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama31_70b_instruct_bf16_source_reference_20261024.sh"

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Llama3.1-70B-Instruct source reference already dispatched"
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
[[ -s "$RUNNER" ]] || { echo "missing Llama70B source-reference runner" >&2; exit 2; }
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

while [[ ! -s "$QWEN27_QUEUE/DISPATCHED.txt" ]]; do sleep 60; done
QWEN27_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$QWEN27_QUEUE/DISPATCHED.txt")
[[ -n "$QWEN27_OUTPUT" ]] || { echo "Qwen3.8-27B dispatch receipt lacks output path" >&2; exit 2; }
while [[ ! -s "$QWEN27_OUTPUT/COMPLETED.txt" && ! -s "$QWEN27_OUTPUT/FAILED.txt" ]]; do sleep 60; done

# Quantize the Qwen3.8-27B AutoRound anchor before reserving all eight GPUs for
# the 70B source reference. This serializes two full-model jobs and avoids a
# race between independent free-GPU watchers.
while [[ ! -s "$QWEN27_AUTOROUND_QUEUE/DISPATCHED.txt" && ! -s "$QWEN27_AUTOROUND_QUEUE/SKIPPED.txt" ]]; do sleep 60; done
if [[ -s "$QWEN27_AUTOROUND_QUEUE/DISPATCHED.txt" ]]; then
  QWEN27_AUTOROUND_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$QWEN27_AUTOROUND_QUEUE/DISPATCHED.txt")
  [[ -n "$QWEN27_AUTOROUND_OUTPUT" ]] || { echo "Qwen3.8-27B AutoRound receipt lacks output path" >&2; exit 2; }
  while [[ ! -s "$QWEN27_AUTOROUND_OUTPUT/COMPLETED.txt" && ! -s "$QWEN27_AUTOROUND_OUTPUT/FAILED.txt" ]]; do sleep 60; done
fi

active_experiment_roots() {
  ps -eo stat=,args= | awk '$1 !~ /^Z/ && $2 == "bash" && $3 ~ /\/code\/research_propagation\/run_.*\.sh$/ {n++} END {print n+0}'
}

free_gpu_list() {
  local apps gpu uuid used
  mapfile -t state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1);gsub(/[[:space:]]/,"",$2);print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if (( used <= 2048 )) && ! grep -Fq "$uuid" <<< "$apps"; then printf '%s\n' "$gpu"; fi
  done
}

while :; do
  roots=$(active_experiment_roots)
  mapfile -t free_gpus < <(free_gpu_list)
  if [[ "$roots" =~ ^[0-9]+$ ]] && (( roots < 6 && ${#free_gpus[@]} == 8 )); then break; fi
  sleep 60
done

GPU_LIST=$(IFS=,; echo "${free_gpus[*]:0:8}")
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="llama31_70b_instruct_bf16_source_reference_$STAMP"
OUTPUT="$RESULT_ROOT/$LABEL"
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$QUEUE_ROOT/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nstarted_at=%s\n' "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
