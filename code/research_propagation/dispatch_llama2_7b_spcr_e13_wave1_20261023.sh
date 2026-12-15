#!/usr/bin/env bash
set -euo pipefail

# Wait for wave6 to finish dispatching, create one frozen selector, then fill
# each GPU slot with a distinct Llama-2-7B fused-objective trial.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_FILE=${LLAMA2_QUEUE_FILE:-"$PROJECT_ROOT/code/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_e13_grid_wave1_20261023-0501.tsv"}
PREPARER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_prepare_20261023.sh"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
WAVE6_DISPATCHED="$RESULT_ROOT/logs/e13_high_beta_queue_wave6_20261023-0500/DISPATCHED.txt"
DISPATCH_ROOT=${LLAMA2_DISPATCH_ROOT:-"$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave1_20261023-0501"}
PREP_LABEL=llama2_7b_spcr_e13_prepare_20261023-0501
PREP_DONE="$RESULT_ROOT/$PREP_LABEL/COMPLETED.txt"

mkdir -p "$DISPATCH_ROOT"
[[ -s "$QUEUE_FILE" && -f "$PREPARER" && -f "$RUNNER" ]] || {
  echo "missing Llama-2 SPCR queue or runner" >&2
  exit 2
}

PID_FILE="$DISPATCH_ROOT/watcher.pid"
if [[ -s "$PID_FILE" ]]; then
  old_pid=$(<"$PID_FILE")
  if kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ "$old_state" != Z ]]; then
      echo "dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
printf '%s\n' "$$" > "$PID_FILE"

while [[ ! -s "$WAVE6_DISPATCHED" ]]; do sleep 20; done

runner_is_alive() {
  local pid=$1 state
  [[ -r "/proc/$pid/stat" ]] || return 1
  state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)
  [[ -n "$state" && "$state" != Z ]]
}

find_free_gpu() {
  local gpu_state apps gpu used uuid
  mapfile -t gpu_state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${gpu_state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if ! grep -Fq "$uuid" <<< "$apps" && (( used <= 2048 )); then
      printf '%s\n' "$gpu"
      return 0
    fi
  done
  return 1
}

if [[ ! -s "$PREP_DONE" ]]; then
  prep_pid=
  while [[ -z "$prep_pid" ]]; do
    if gpu=$(find_free_gpu); then
      nohup bash "$PREPARER" "$gpu" "$PREP_LABEL" \
        >> "$DISPATCH_ROOT/preparation.launcher.log" 2>&1 < /dev/null &
      prep_pid=$!
      printf 'gpu=%s\nrunner_pid=%s\nlaunched_at=%s\n' \
        "$gpu" "$prep_pid" "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/preparation.launched"
    else
      sleep 20
    fi
  done
  while [[ ! -s "$PREP_DONE" ]]; do
    if ! runner_is_alive "$prep_pid"; then
      echo "selector preparation exited without completion marker" >&2
      exit 1
    fi
    sleep 30
  done
fi

while :; do
  mapfile -t gpu_state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  declare -A claimed=()
  for marker in "$DISPATCH_ROOT"/*.launched; do
    [[ -f "$marker" ]] || continue
    marker_gpu=$(awk -F= '$1 == "gpu" {print $2; exit}' "$marker")
    marker_pid=$(awk -F= '$1 == "runner_pid" {print $2; exit}' "$marker")
    if [[ "$marker_gpu" =~ ^[0-7]$ && "$marker_pid" =~ ^[0-9]+$ ]] && runner_is_alive "$marker_pid"; then
      claimed[$marker_gpu]=1
    fi
  done

  pending=0
  launched_this_scan=0
  while IFS=$'\t' read -r beta gamma label; do
    [[ -n "$label" ]] || continue
    [[ "$beta" == "fused_beta" ]] && continue
    marker="$DISPATCH_ROOT/$label.launched"
    [[ -e "$marker" ]] && continue
    pending=1
    picked_gpu=
    for gpu in 0 1 2 3 4 5 6 7; do
      [[ -z "${claimed[$gpu]:-}" ]] || continue
      state=${gpu_state[$gpu]:-}
      [[ -n "$state" ]] || continue
      read -r uuid used <<< "$state"
      [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
      if grep -Fq "$uuid" <<< "$apps" || (( used > 2048 )); then continue; fi
      picked_gpu=$gpu
      break
    done
    [[ -n "$picked_gpu" ]] || continue

    run_dir="$RESULT_ROOT/$label"
    if [[ -e "$run_dir" ]]; then
      printf 'refused_existing_output=%s\n' "$run_dir" > "$marker"
      printf 'refusing existing output for %s; inspect before rescheduling\n' "$label" >> "$DISPATCH_ROOT/dispatch.log"
      continue
    fi
    nohup bash "$RUNNER" "$picked_gpu" "$beta" "$gamma" "$label" \
      >> "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
    runner_pid=$!
    {
      printf 'gpu=%s\n' "$picked_gpu"
      printf 'fused_beta=%s\n' "$beta"
      printf 'fused_gamma=%s\n' "$gamma"
      printf 'label=%s\n' "$label"
      printf 'runner_pid=%s\n' "$runner_pid"
      printf 'launched_at=%s\n' "$(date --iso-8601=seconds)"
    } > "$marker"
    printf 'gpu=%s beta=%s gamma=%s label=%s pid=%s\n' \
      "$picked_gpu" "$beta" "$gamma" "$label" "$runner_pid" >> "$DISPATCH_ROOT/dispatch.log"
    claimed[$picked_gpu]=1
    launched_this_scan=1
    break
  done < "$QUEUE_FILE"

  if (( pending == 0 )); then
    printf 'all grid entries dispatched at %s\n' "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/DISPATCHED.txt"
    exit 0
  fi
  if (( launched_this_scan == 0 )); then sleep 20; fi
done
