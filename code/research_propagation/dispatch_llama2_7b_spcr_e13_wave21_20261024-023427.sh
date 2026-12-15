#!/usr/bin/env bash
set -euo pipefail

# Dispatch the three wave21 local-refinement trials as program slots become
# available. Keep these jobs on Qwen-shared GPUs 0/1/3 so GPUs 4-7 remain
# available as a four-GPU group for the queued Qwen3-32B trials.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
QUEUE_FILE="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_e13_grid_extension_wave21_20261024-023427.tsv"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
QWEN_RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_e13_trial_sharded_20261023.sh"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_fscba_selector_20261023-063955.json"
DISPATCH_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave21_20261024-023427"
MAX_PROGRAMS=6

mkdir -p "$DISPATCH_ROOT" "$RESULT_ROOT/logs"
[[ -s "$QUEUE_FILE" && -s "$RUNNER" && -s "$SELECTOR" ]] || {
  echo "missing wave21 queue, runner, or validated selector" >&2
  exit 2
}

PID_FILE="$DISPATCH_ROOT/watcher.pid"
if [[ -s "$PID_FILE" ]]; then
  old_pid=$(<"$PID_FILE")
  if kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ -n "$old_state" && "$old_state" != Z ]]; then
      echo "wave21 dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
printf '%s\n' "$$" > "$PID_FILE"

active_programs() {
  ps -eo args | awk -v llama="$RUNNER" -v qwen="$QWEN_RUNNER" \
    '$1 == "bash" && ($2 == llama || $2 == qwen) { n++ } END { print n + 0 }'
}

while IFS=$'\t' read -r gpu beta gamma label; do
  [[ -n "$label" && "$label" != "label" ]] || continue
  marker="$DISPATCH_ROOT/$label.launched"
  [[ -e "$marker" ]] && continue

  while :; do
    active=$(active_programs)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((gpu + 1))p")
    if (( active < MAX_PROGRAMS )) && [[ "$used" =~ ^[0-9]+$ ]] && (( used < 40000 )); then
      break
    fi
    sleep 60
  done

  run_dir="$RESULT_ROOT/$label"
  if [[ -e "$run_dir" ]]; then
    printf 'status=refused_existing_output\nrun_dir=%s\n' "$run_dir" > "$marker"
    continue
  fi

  log="$RESULT_ROOT/logs/${label}.launcher.log"
  nohup env LLAMA2_SELECTOR_PATH="$SELECTOR" bash "$RUNNER" "$gpu" "$beta" "$gamma" "$label" \
    > "$log" 2>&1 < /dev/null &
  runner_pid=$!
  {
    printf 'gpu=%s\n' "$gpu"
    printf 'beta=%s\ngamma=%s\nlabel=%s\n' "$beta" "$gamma" "$label"
    printf 'runner_pid=%s\nlaunched_at=%s\n' "$runner_pid" "$(date --iso-8601=seconds)"
  } > "$marker"
  printf 'gpu=%s beta=%s gamma=%s label=%s pid=%s active_before=%s\n' \
    "$gpu" "$beta" "$gamma" "$label" "$runner_pid" "$active" >> "$DISPATCH_ROOT/dispatch.log"
  sleep 2
done < "$QUEUE_FILE"

printf 'status=dispatched\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/DISPATCHED.txt"
