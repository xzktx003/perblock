#!/usr/bin/env bash
set -euo pipefail

# Start the remaining runnable one-factor Table E controls on newly freed GPUs.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
NO_QDQ_RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_no_qdq_20261021.sh"
TERMINAL_RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_terminal_feedback_20261021.sh"
mkdir -p "$LOG_ROOT"

QUEUE_ID=$(date +%Y%m%d-%H%M%S)
MANAGER_LOG="$LOG_ROOT/qwen3_8b_table_e_queue_${QUEUE_ID}.log"
LOCK="$RESULT_ROOT/.qwen3_8b_table_e_queue.lock"
mkdir "$LOCK" 2>/dev/null || { printf 'Table E queue already active: %s\n' "$LOCK" >&2; exit 2; }
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

TASKS=(no_qdq terminal_feedback)
NEXT_TASK=0
declare -A PID_FOR_GPU TASK_FOR_GPU LABEL_FOR_GPU ATTEMPT
for task in "${TASKS[@]}"; do ATTEMPT[$task]=0; done

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$MANAGER_LOG"
}

gpu_is_idle() {
  local gpu=$1 status memory utilization
  status=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
  IFS=, read -r memory utilization <<< "$status"
  memory=${memory//[[:space:]]/}
  utilization=${utilization//[[:space:]]/}
  [[ "$memory" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ ]] || return 1
  (( memory < 1536 && utilization <= 10 ))
}

launch_task() {
  local gpu=$1 task=$2 stamp label log_file pid
  stamp=$(date +%Y%m%d-%H%M%S)
  case "$task" in
    no_qdq)
      label="qwen3_8b_e13_no_qdq_${stamp}"
      log_file="$LOG_ROOT/${label}.launch.log"
      nohup bash "$NO_QDQ_RUNNER" "$gpu" "$label" > "$log_file" 2>&1 < /dev/null &
      ;;
    terminal_feedback)
      label="qwen3_8b_e13_terminal_linearized_${stamp}"
      log_file="$LOG_ROOT/${label}.launch.log"
      nohup bash "$TERMINAL_RUNNER" "$gpu" "$label" > "$log_file" 2>&1 < /dev/null &
      ;;
    *) return 2 ;;
  esac
  pid=$!
  PID_FOR_GPU[$gpu]=$pid
  TASK_FOR_GPU[$gpu]=$task
  LABEL_FOR_GPU[$gpu]=$label
  log "launched task=$task gpu=$gpu pid=$pid label=$label log=$log_file"
}

reap_finished() {
  local gpu pid task label rc complete_file out
  for gpu in 0 1 2 3 4 5 6 7; do
    [[ -n "${PID_FOR_GPU[$gpu]:-}" ]] || continue
    pid=${PID_FOR_GPU[$gpu]}
    if ! kill -0 "$pid" 2>/dev/null; then
      rc=0
      wait "$pid" || rc=$?
      task=${TASK_FOR_GPU[$gpu]}
      label=${LABEL_FOR_GPU[$gpu]}
      out="$RESULT_ROOT/$label"
      complete_file="$out/COMPLETED.txt"
      if (( rc == 0 )) && [[ -s "$complete_file" ]]; then
        log "completed task=$task gpu=$gpu label=$label"
      else
        log "failed task=$task gpu=$gpu label=$label exit=$rc; inspect $out"
        if (( ATTEMPT[$task] < 1 )); then
          ATTEMPT[$task]=$((ATTEMPT[$task] + 1))
          TASKS+=("$task")
          log "queued one retry task=$task attempt=${ATTEMPT[$task]}"
        fi
      fi
      unset 'PID_FOR_GPU[$gpu]' 'TASK_FOR_GPU[$gpu]' 'LABEL_FOR_GPU[$gpu]'
    fi
  done
}

log "Table E queue started; order=${TASKS[*]}; idle threshold memory<1536MiB and utilization<=10%"
while :; do
  reap_finished
  for gpu in 0 1 2 3 4 5 6 7; do
    (( NEXT_TASK < ${#TASKS[@]} )) || break
    [[ -z "${PID_FOR_GPU[$gpu]:-}" ]] || continue
    gpu_is_idle "$gpu" || continue
    task=${TASKS[$NEXT_TASK]}
    NEXT_TASK=$((NEXT_TASK + 1))
    launch_task "$gpu" "$task"
  done

  active=0
  for gpu in 0 1 2 3 4 5 6 7; do
    [[ -z "${PID_FOR_GPU[$gpu]:-}" ]] || active=$((active + 1))
  done
  if (( NEXT_TASK >= ${#TASKS[@]} && active == 0 )); then break; fi
  sleep 30
done
log "Table E queue finished"
