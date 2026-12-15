#!/usr/bin/env bash
set -euo pipefail

# Consume a pre-registered E13 beta/gamma queue whenever a physical GPU is free.
# The dispatcher is intentionally non-preemptive and records each launch once.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_FILE="$PROJECT_ROOT/code/research_propagation/configs/feishu_gaps_20261022/e13_high_beta_queue_20261022-2300.tsv"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_fused_parameter_20261021.sh"
DISPATCH_ROOT="$RESULT_ROOT/logs/e13_high_beta_queue_20261022-2300"

mkdir -p "$DISPATCH_ROOT"
[[ -s "$QUEUE_FILE" ]] || { echo "missing queue: $QUEUE_FILE" >&2; exit 2; }
[[ -f "$RUNNER" ]] || { echo "missing runner: $RUNNER" >&2; exit 2; }

PID_FILE="$DISPATCH_ROOT/watcher.pid"
if [[ -s "$PID_FILE" ]]; then
  old_pid=$(<"$PID_FILE")
  if kill -0 "$old_pid" 2>/dev/null; then
    echo "dispatcher already active: pid=$old_pid"
    exit 0
  fi
fi
printf '%s\n' "$$" > "$PID_FILE"

while :; do
  pending=0
  launched_this_scan=0
  mapfile -t gpu_state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  declare -A claimed=()

  while IFS=$'\t' read -r beta gamma label; do
    [[ -n "$label" ]] || continue
    marker="$DISPATCH_ROOT/$label.launched"
    if [[ -e "$marker" ]]; then
      continue
    fi
    pending=1

    picked_gpu=
    for gpu in 0 1 2 3 4 5 6 7; do
      [[ -z "${claimed[$gpu]:-}" ]] || continue
      state=${gpu_state[$gpu]:-}
      [[ -n "$state" ]] || continue
      read -r uuid used <<< "$state"
      [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
      if grep -Fq "$uuid" <<< "$apps" || (( used > 2048 )); then
        continue
      fi
      picked_gpu=$gpu
      break
    done

    [[ -n "$picked_gpu" ]] || continue
    claimed[$picked_gpu]=1
    run_dir="$RESULT_ROOT/$label"
    if [[ -e "$run_dir" ]]; then
      printf 'refused_existing_output=%s\n' "$run_dir" > "$marker"
      printf 'refusing existing output for %s; inspect before rescheduling\n' "$label" >> "$DISPATCH_ROOT/dispatch.log"
      continue
    fi

    nohup bash "$RUNNER" "$picked_gpu" beta "$beta" "$label" 4 "$gamma" \
      >> "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
    runner_pid=$!
    {
      printf 'gpu=%s\n' "$picked_gpu"
      printf 'beta=%s\n' "$beta"
      printf 'gamma=%s\n' "$gamma"
      printf 'label=%s\n' "$label"
      printf 'runner_pid=%s\n' "$runner_pid"
      printf 'launched_at=%s\n' "$(date --iso-8601=seconds)"
    } > "$marker"
    printf 'gpu=%s beta=%s gamma=%s label=%s pid=%s\n' \
      "$picked_gpu" "$beta" "$gamma" "$label" "$runner_pid" \
      >> "$DISPATCH_ROOT/dispatch.log"
    launched_this_scan=$((launched_this_scan + 1))
  done < "$QUEUE_FILE"

  if (( pending == 0 )); then
    printf 'all queue entries dispatched at %s\n' "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/DISPATCHED.txt"
    exit 0
  fi

  if (( launched_this_scan == 0 )); then
    sleep 20
  fi
done
