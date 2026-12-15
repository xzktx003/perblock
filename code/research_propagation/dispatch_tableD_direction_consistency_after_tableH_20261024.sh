#!/usr/bin/env bash
set -euo pipefail

# Table H claims two GPUs first. Two independent block diagnostics then use
# three GPUs each (two source shards and one anchor), filling all eight cards.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
TABLEH_ROOT="$RESULT_ROOT/logs/qwen3_8b_e13_tableH_after_gpu28_batches_20261024"
TABLED_ROOT="$RESULT_ROOT/logs/tableD_direction_consistency_after_tableH_20261024"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_tableD_direction_consistency_20261024.sh"
mkdir -p "$TABLED_ROOT"
[[ -s "$RUNNER" ]] || { echo "missing Table D runner: $RUNNER" >&2; exit 2; }
printf '%s\n' "$$" > "$TABLED_ROOT/watcher.pid"
printf 'pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$TABLED_ROOT/watcher_state.txt"

while [[ ! -s "$TABLEH_ROOT/DISPATCHED.txt" ]]; do sleep 60; done
mapfile -t RESERVED < <(awk -F= '/^gpu=/ {print $2}' "$TABLEH_ROOT/dispatch.log" | tail -2 | sort -n)
((${#RESERVED[@]} == 2)) || { echo "Table H GPU reservations not recorded" >&2; exit 1; }
printf 'tableH_gpus=%s,%s\n' "${RESERVED[0]}" "${RESERVED[1]}" >> "$TABLED_ROOT/watcher_state.txt"

free_gpu_list() {
  local apps gpu uuid used
  mapfile -t state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    [[ "$gpu" == "${RESERVED[0]}" || "$gpu" == "${RESERVED[1]}" ]] && continue
    read -r uuid used <<< "${state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if (( used <= 2048 )) && ! grep -Fq "$uuid" <<< "$apps"; then printf '%s\n' "$gpu"; fi
  done
}

mapfile -t FREE_GPUS < <(free_gpu_list)
while (( ${#FREE_GPUS[@]} < 6 )); do sleep 60; mapfile -t FREE_GPUS < <(free_gpu_list); done
STAMP=$(date +%Y%m%d-%H%M%S)
for pair in "33|${FREE_GPUS[0]},${FREE_GPUS[1]},${FREE_GPUS[2]}" "34|${FREE_GPUS[3]},${FREE_GPUS[4]},${FREE_GPUS[5]}"; do
  IFS='|' read -r block gpu_list <<< "$pair"
  label="qwen3_8b_tableD_direction_block${block}_${STAMP}"
  nohup bash "$RUNNER" "$gpu_list" "$block" "$label" \
    > "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
  printf 'block=%s\ngpu_list=%s\nlabel=%s\npid=%s\nlaunched_at=%s\n' \
    "$block" "$gpu_list" "$label" "$!" "$(date --iso-8601=seconds)" >> "$TABLED_ROOT/dispatch.log"
  sleep 5
done
printf 'status=dispatched\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" > "$TABLED_ROOT/DISPATCHED.txt"
