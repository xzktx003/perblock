#!/usr/bin/env bash
set -euo pipefail

# Quietly wait for any member of the current eight-GPU batch to exit, then use
# that exact GPU for the pending Table E anchor-scale initialization run.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_alt_rtn_20261022.sh"
WATCH_ROOT="$RESULT_ROOT/logs/gpu_open_watch_alt_rtn_20261022"
mkdir -p "$WATCH_ROOT"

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

for gpu in "${!JOBS[@]}"; do
  pid=${JOBS[$gpu]}
  (
    tail --pid="$pid" -f /dev/null >/dev/null 2>&1 || true
    printf '%s\n' "$gpu" > "$WATCH_ROOT/$gpu.finished"
  ) &
done

# Wait quietly for the first completed run. If another process occupies the
# released card, keep waiting; never preempt unrelated work.
while [[ ! -e "$WATCH_ROOT/triggered" ]]; do
  for gpu in 3 5 0 1 2 4 6 7; do
    [[ -e "$WATCH_ROOT/$gpu.finished" ]] || continue
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n "$((gpu + 1))p" | tr -d '[:space:]')
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((gpu + 1))p" | tr -d '[:space:]')
    [[ -n "$uuid" && -n "$used" ]] || continue
    if grep -Fxq "$uuid" <<< "$apps" || (( used > 2048 )); then
      continue
    fi

    label="qwen3_8b_e13_alt_anchor_scale_init_atol001_$(date +%Y%m%d-%H%M%S)"
    printf 'gpu=%s\nlabel=%s\ntriggered_at=%s\n' "$gpu" "$label" "$(date --iso-8601=seconds)" > "$WATCH_ROOT/triggered"
    printf 'gpu=%s label=%s atol=0.001\n' "$gpu" "$label" >> "$WATCH_ROOT/dispatch.log"
    nohup bash "$RUNNER" "$gpu" "$label" anchor_scale_init 0.001 \
      >> "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
    printf 'runner_pid=%s\n' "$!" >> "$WATCH_ROOT/triggered"
    exit 0
  done
  sleep 5
done
