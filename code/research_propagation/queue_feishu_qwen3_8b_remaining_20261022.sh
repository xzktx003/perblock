#!/usr/bin/env bash
set -euo pipefail

# Keep newly freed server-28 GPUs assigned to the remaining fixed-protocol
# Table B/C and Table F runs. One task is reserved per physical GPU.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
COMPOSITION_RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_composition_gate_20261021.sh"
OBJECTIVE_RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_target_ablation_20261022.sh"
LIBRARY_RUN_DIR="$RESULT_ROOT/qwen3_8b_e13_fixed_library_B4_20261021-1910/run"
LIBRARY_LANE=qwen3_8b_e13_fixed_library_B4_20261021-1910

mkdir -p "$LOG_ROOT"
QUEUE_ID=$(date +%Y%m%d-%H%M%S)
MANAGER_LOG="$LOG_ROOT/qwen3_8b_remaining_queue_${QUEUE_ID}.log"
MANIFEST="$RESULT_ROOT/qwen3_8b_remaining_queue_${QUEUE_ID}.tsv"
LOCK="$RESULT_ROOT/.qwen3_8b_remaining_queue.lock"
mkdir "$LOCK" 2>/dev/null || { echo "queue already active: $LOCK" >&2; exit 2; }
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

TASKS=(S2 S4 lambda0 nu0)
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
  local gpu=$1 task=$2 stamp label out log_file pid
  stamp=$(date +%Y%m%d-%H%M%S)
  case "$task" in
    S2)
      label="qwen3_8b_e13_S2_independent_gateon_${stamp}"
      out="$RESULT_ROOT/$label"
      log_file="$LOG_ROOT/$label.launch.log"
      nohup bash "$COMPOSITION_RUNNER" "$gpu" independent on "$label" "$LIBRARY_RUN_DIR" "$LIBRARY_LANE" > "$log_file" 2>&1 < /dev/null &
      ;;
    S4)
      label="qwen3_8b_e13_S4_independent_gateoff_${stamp}"
      out="$RESULT_ROOT/$label"
      log_file="$LOG_ROOT/$label.launch.log"
      nohup bash "$COMPOSITION_RUNNER" "$gpu" independent off "$label" "$LIBRARY_RUN_DIR" "$LIBRARY_LANE" > "$log_file" 2>&1 < /dev/null &
      ;;
    lambda0|nu0)
      label="qwen3_8b_e13_${task}_current_strict_B4_${stamp}"
      out="$RESULT_ROOT/$label"
      log_file="$LOG_ROOT/$label.launch.log"
      nohup bash "$OBJECTIVE_RUNNER" "$gpu" "$task" "$label" > "$log_file" 2>&1 < /dev/null &
      ;;
    *) return 2 ;;
  esac
  pid=$!
  PID_FOR_GPU[$gpu]=$pid
  TASK_FOR_GPU[$gpu]=$task
  LABEL_FOR_GPU[$gpu]=$label
  printf '%s\t%s\t%s\t%s\t%s\n' "$gpu" "$task" "$label" "$pid" "$log_file" >> "$MANIFEST"
  log "launched task=$task gpu=$gpu pid=$pid label=$label"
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
        log "failed task=$task gpu=$gpu label=$label exit=$rc; inspect ${out} and its launch log"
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

log "queue started; order=${TASKS[*]}; idle threshold memory<1536MiB and utilization<=10%"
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
log "queue finished"
