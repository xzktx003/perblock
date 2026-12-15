#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
SOURCE_QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_bf16_source_reference_after_qwen32_20261024"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_8_27b_autoround_after_bf16_20261024"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_autoround_unified_20261024.sh"
TEXT_STATUS_ROOT="$RUNTIME_ROOT/code/research_propagation/checkpoints/qwen3_8_27b_text_source_seed42_20261024-211158_status"

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Qwen3.8-27B AutoRound already dispatched"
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
[[ -s "$RUNNER" ]] || { echo "missing Qwen3.8-27B AutoRound runner" >&2; exit 2; }
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

while [[ ! -s "$TEXT_STATUS_ROOT/PREPARED.txt" && ! -s "$TEXT_STATUS_ROOT/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$TEXT_STATUS_ROOT/FAILED.txt" ]]; then
  printf 'status=skipped\nreason=Qwen3.8-27B language-only checkpoint preparation failed\n' > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi

while [[ ! -s "$SOURCE_QUEUE/DISPATCHED.txt" ]]; do sleep 60; done
SOURCE_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$SOURCE_QUEUE/DISPATCHED.txt")
[[ -n "$SOURCE_OUTPUT" ]] || { echo "BF16 source receipt lacks output path" >&2; exit 2; }
while [[ ! -s "$SOURCE_OUTPUT/COMPLETED.txt" && ! -s "$SOURCE_OUTPUT/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$SOURCE_OUTPUT/FAILED.txt" ]]; then
  printf 'status=skipped\nreason=BF16 source-reference run failed\nsource_output=%s\n' "$SOURCE_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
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
  if [[ "$roots" =~ ^[0-9]+$ ]] && (( roots < 6 && ${#free_gpus[@]} >= 4 )); then break; fi
  sleep 60
done

GPU_LIST=$(IFS=,; echo "${free_gpus[*]:0:4}")
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8_27b_autoround_unified_seed42_$STAMP"
OUTPUT="$RESULT_ROOT/$LABEL"
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$QUEUE_ROOT/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nsource_output=%s\nstarted_at=%s\n' \
  "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$SOURCE_OUTPUT" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
