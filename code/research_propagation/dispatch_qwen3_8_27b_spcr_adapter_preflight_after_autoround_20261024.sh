#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
ANCHOR_QUEUE="${QWEN27_ANCHOR_QUEUE:-$RESULT_ROOT/logs/qwen3_8_27b_autoround_after_bf16_20261024}"
QUEUE_ROOT="${QWEN27_PREFLIGHT_QUEUE:-$RESULT_ROOT/logs/qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024}"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_spcr_adapter_preflight_20261024.sh"
RESOURCE_HELPER="$PROJECT_ROOT/code/research_propagation/gpu28_six_card_resources_20261026.sh"

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" || -s "$QUEUE_ROOT/SKIPPED.txt" ]]; then
  echo "Qwen3.8-27B SPCR adapter preflight queue already resolved"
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
[[ -s "$RUNNER" ]] || { echo "missing Qwen3.8-27B adapter-preflight runner" >&2; exit 2; }
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

while [[ ! -s "$ANCHOR_QUEUE/DISPATCHED.txt" ]]; do sleep 60; done
ANCHOR_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$ANCHOR_QUEUE/DISPATCHED.txt")
[[ -n "$ANCHOR_OUTPUT" ]] || { echo "AutoRound receipt lacks output path" >&2; exit 2; }
while [[ ! -s "$ANCHOR_OUTPUT/COMPLETED.txt" && ! -s "$ANCHOR_OUTPUT/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$ANCHOR_OUTPUT/FAILED.txt" ]]; then
  printf 'status=skipped\nreason=Qwen3.8-27B AutoRound anchor failed\nanchor_output=%s\n' \
    "$ANCHOR_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi
ANCHOR=$(tr -d '\r\n' < "$ANCHOR_OUTPUT/checkpoint_path.txt" 2>/dev/null || true)
if [[ -z "$ANCHOR" || ! -s "$ANCHOR/config.json" ]]; then
  printf 'status=skipped\nreason=completed AutoRound text anchor is unavailable\nanchor_output=%s\n' \
    "$ANCHOR_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi

[[ -s "$RESOURCE_HELPER" ]] || { echo "missing six-card resource helper" >&2; exit 2; }
source "$RESOURCE_HELPER"

free_gpu_list() {
  local apps gpu index uuid used
  mapfile -t state < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | awk -F, '{for(i=1;i<=3;i++)gsub(/[[:space:]]/,"",$i);print $1, $2, $3}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in "${GPU28_ALLOWED_GPU_IDS[@]}"; do
    read -r index uuid used <<< "${state[$gpu]:-}"
    [[ "$index" == "$gpu" && -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if (( used <= 4096 )) && ! grep -Fq "$uuid" <<< "$apps"; then printf '%s\n' "$gpu"; fi
  done
}

while :; do
  task_count=$(gpu28_six_card_task_count || echo 99)
  mapfile -t free_gpus < <(free_gpu_list)
  if [[ "$task_count" =~ ^[0-9]+$ ]] && (( task_count < 8 && ${#free_gpus[@]} >= 1 )); then break; fi
  sleep 60
done

GPU=${free_gpus[0]}
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8_27b_spcr_adapter_preflight_$STAMP"
OUTPUT="$RESULT_ROOT/$LABEL"
nohup bash "$RUNNER" "$GPU" "$STAMP" "$ANCHOR" > "$QUEUE_ROOT/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nanchor=%s\nanchor_output=%s\nstarted_at=%s\n' \
  "$GPU" "$LABEL" "$RUN_PID" "$OUTPUT" "$ANCHOR" "$ANCHOR_OUTPUT" "$(date --iso-8601=seconds)" \
  > "$QUEUE_ROOT/DISPATCHED.txt"
