#!/usr/bin/env bash
set -euo pipefail

# Refine the best completed eight-task point while the Qwen32 queues continue.
# Each Llama2 runner uses a distinct physical GPU and shares with Qwen shards
# only when at least 44 GiB is still free. The common root cap remains six.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_fscba_selector_20261023-063955.json"
BATCH_TS=20261025-0130
CONFIG="$PROJECT_ROOT/code/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_e13_finegrid_wave52_59_20261025-0130.tsv"
QUEUE_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_finegrid_w52_w59_$BATCH_TS"
mkdir -p "$QUEUE_ROOT"
[[ -s "$RUNNER" && -s "$SELECTOR" && -s "$CONFIG" ]] || {
  echo "missing runner, selector, or experiment grid" >&2
  exit 2
}
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if kill -0 "$old_pid" 2>/dev/null; then
    echo "queue already active: pid=$old_pid"
    exit 0
  fi
fi
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"

active_programs() {
  ps -eo stat=,args= | awk \
    '$1 !~ /^Z/ && $2 == "bash" && $3 ~ /\/code\/research_propagation\/run_.*\.sh$/ { n++ } END { print n + 0 }'
}

free_llama_gpu() {
  local claimed gpu free
  claimed=$(ps -eo stat=,args= | awk -v runner="$RUNNER" \
    '$1 !~ /^Z/ && $2 == "bash" && $3 == runner { print $4 }')
  mapfile -t state < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | \
    awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  # Prefer the currently lightly loaded shard cards; later choices are selected
  # automatically as runners finish. Never colocate two Llama2 jobs on one GPU.
  for gpu in 0 4 7 1 5 2 6 3; do
    grep -qx "$gpu" <<< "$claimed" && continue
    read -r _ free <<< "${state[$gpu]:-}"
    [[ "$free" =~ ^[0-9]+$ ]] || continue
    if (( free >= 45056 )); then
      echo "$gpu"
      return 0
    fi
  done
  return 1
}

while IFS=$'\t' read -r wave beta gamma label; do
  [[ "$wave" == "wave" || -z "$wave" ]] && continue
  [[ ! -e "$RESULT_ROOT/$label" ]] || {
    echo "output already exists, skipping: $label" | tee -a "$QUEUE_ROOT/queue.log"
    continue
  }
  while :; do
    active=$(active_programs)
    gpu=$(free_llama_gpu || true)
    if (( active < 6 )) && [[ -n "$gpu" ]]; then
      break
    fi
    sleep 30
  done
  nohup env LLAMA2_SELECTOR_PATH="$SELECTOR" bash "$RUNNER" "$gpu" "$beta" "$gamma" "$label" \
    > "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
  runner_pid=$!
  wave_root="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave${wave}_$BATCH_TS"
  mkdir -p "$wave_root"
  printf 'gpu=%s\nbeta=%s\ngamma=%s\nlabel=%s\nrunner_pid=%s\nlaunched_at=%s\n' \
    "$gpu" "$beta" "$gamma" "$label" "$runner_pid" "$(date --iso-8601=seconds)" > "$wave_root/DISPATCHED.txt"
  printf 'wave=%s label=%s pid=%s gpu=%s active_before=%s launched_at=%s\n' \
    "$wave" "$label" "$runner_pid" "$gpu" "$active" "$(date --iso-8601=seconds)" | tee -a "$QUEUE_ROOT/queue.log"
  sleep 5
done < "$CONFIG"
printf 'all_dispatched=%s\n' "$(date --iso-8601=seconds)" >> "$QUEUE_ROOT/queue.log"
