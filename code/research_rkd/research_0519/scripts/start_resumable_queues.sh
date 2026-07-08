#!/usr/bin/env bash
set -euo pipefail

ROOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519
SCRIPT="$ROOT/scripts/run_resumable_eval_queue.sh"
TASKS="${1:-mmlu,truthfulqa_mc2,arc_challenge,gsm8k,bbh,agieval}"

mkdir -p "$ROOT/logs"

start_queue() {
  local model_id="$1"
  local gpu_id="$2"
  local batch_size="$3"
  local pid_file="$ROOT/logs/${model_id}_gpu${gpu_id}_resumable.pid"

  if pgrep -af "[r]un_resumable_eval_queue.sh ${model_id} ${gpu_id}" >/dev/null; then
    echo "${model_id} gpu${gpu_id} resumable queue already active"
    return 0
  fi

  local log_file="$ROOT/logs/${model_id}_gpu${gpu_id}_resumable_nohup_$(date +%Y%m%d_%H%M%S).log"
  setsid nohup "$SCRIPT" "$model_id" "$gpu_id" "$batch_size" "$TASKS" > "$log_file" 2>&1 < /dev/null &
  echo $! > "$pid_file"
  echo "${model_id} gpu${gpu_id} resumable pid=$(cat "$pid_file") log=$log_file"
}

start_queue qwen35_9b 0 4
start_queue qwen3_8b 7 4