#!/usr/bin/env bash
set -euo pipefail

# Start the registered Table H multi-step source-only arm on the next card
# released by the active batch or by the pending Table E warm-start retry.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
ALT_WATCH_ROOT="$RESULT_ROOT/logs/gpu_open_watch_alt_rtn_20261022"
TABLEH_RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_tableH_multistep_20261022.sh"
WATCH_ROOT="$RESULT_ROOT/logs/gpu_open_watch_tableH_20261022"
mkdir -p "$WATCH_ROOT"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$WATCH_ROOT/watcher_state.txt"

# The Table E watcher owns the first released card. Wait until its dispatch
# record is complete before watching the remaining original jobs.
TRIGGER="$ALT_WATCH_ROOT/triggered"
while [[ ! -s "$TRIGGER" ]] || ! grep -q '^runner_pid=' "$TRIGGER"; do
  sleep 30
done
ALT_GPU=$(awk -F= '$1=="gpu" {print $2; exit}' "$TRIGGER")
ALT_PID=$(awk -F= '$1=="runner_pid" {print $2; exit}' "$TRIGGER")
printf 'alt_gpu=%s\nalt_runner_pid=%s\n' "$ALT_GPU" "$ALT_PID" >> "$WATCH_ROOT/watcher_state.txt"

declare -A JOBS=(
  [3]=295071
  [5]=295072
  [0]=295551
  [1]=295553
  [2]=295555
  [4]=295558
  [6]=295560
  [7]=295565
)
declare -A GPU_BY_WATCHER=()
declare -a WATCHER_PIDS=()

for gpu in 3 5 0 1 2 4 6 7; do
  [[ "$gpu" == "$ALT_GPU" ]] && continue
  pid=${JOBS[$gpu]}
  tail --pid="$pid" -f /dev/null >/dev/null 2>&1 &
  watcher_pid=$!
  WATCHER_PIDS+=("$watcher_pid")
  GPU_BY_WATCHER[$watcher_pid]=$gpu
done
tail --pid="$ALT_PID" -f /dev/null >/dev/null 2>&1 &
watcher_pid=$!
WATCHER_PIDS+=("$watcher_pid")
GPU_BY_WATCHER[$watcher_pid]=$ALT_GPU

chosen_gpu=
while [[ -z "$chosen_gpu" ]]; do
  for watcher_pid in "${WATCHER_PIDS[@]}"; do
    if ! kill -0 "$watcher_pid" 2>/dev/null; then
      candidate_gpu=${GPU_BY_WATCHER[$watcher_pid]}
      uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n "$((candidate_gpu + 1))p" | tr -d '[:space:]')
      apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((candidate_gpu + 1))p" | tr -d '[:space:]')
      if [[ -n "$uuid" && -n "$used" ]] && ! grep -Fxq "$uuid" <<< "$apps" && (( used <= 2048 )); then
        chosen_gpu=$candidate_gpu
        break
      fi
    fi
  done
  [[ -n "$chosen_gpu" ]] || sleep 15
done

for watcher_pid in "${WATCHER_PIDS[@]}"; do
  kill "$watcher_pid" 2>/dev/null || true
done

label="qwen3_8b_e13_tableH_lambda0_2step_cap100_$(date +%Y%m%d-%H%M%S)"
printf 'gpu=%s\nlabel=%s\ndispatched_at=%s\n' "$chosen_gpu" "$label" "$(date --iso-8601=seconds)" > "$WATCH_ROOT/triggered"
nohup bash "$TABLEH_RUNNER" "$chosen_gpu" "$label" \
  >> "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
printf 'runner_pid=%s\n' "$!" >> "$WATCH_ROOT/triggered"
