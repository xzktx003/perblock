#!/usr/bin/env bash
set -euo pipefail

# Retry the two matched Table H arms only after their capped shared-GPU
# attempts have failed and GPUs 0/4 are fully free for the 100-second budget.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_8b_e13_tableH_after_gpu28_batches_20261024"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_tableH_single_step_20261024.sh"
OLD_FULL="$RESULT_ROOT/qwen3_8b_e13_tableH_full_spcr_cap100_20261025-062929"
OLD_LAMBDA0="$RESULT_ROOT/qwen3_8b_e13_tableH_lambda0_single_step_cap100_20261025-062929"

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/RETRY_DISPATCHED.txt" ]]; then
  echo "Table H dedicated retry already dispatched"
  exit 0
fi
[[ -s "$RUNNER" ]] || { echo "missing Table H runner: $RUNNER" >&2; exit 2; }
grep -q '^status=over_budget$' "$OLD_FULL/COMPLETED.txt"
grep -q '^status=over_budget$' "$OLD_LAMBDA0/COMPLETED.txt"
printf '%s\n' "$$" > "$QUEUE_ROOT/retry_watcher.pid"

active_programs() {
  ps -eo stat=,args= | awk \
    '$1 !~ /^Z/ && $2 == "bash" && $3 ~ /\/code\/research_propagation\/run_.*\.sh$/ {n++} END {print n+0}'
}

gpu_is_free() {
  local gpu uuid used apps
  gpu=$1
  IFS=, read -r uuid used < <(
    nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits |
      awk -F, '{gsub(/[[:space:]]/,"",$1);gsub(/[[:space:]]/,"",$2);print $1 "," $2}'
  )
  [[ "$used" =~ ^[0-9]+$ ]] && (( used <= 2048 )) || return 1
  apps=$(nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  ! grep -Fq "$uuid" <<< "$apps"
}

while :; do
  active=$(active_programs)
  if (( active <= 4 )) && gpu_is_free 0 && gpu_is_free 4; then break; fi
  sleep 60
done

STAMP=$(date +%Y%m%d-%H%M%S)
for pair in '0 full_spcr' '4 lambda0_single_step'; do
  read -r gpu condition <<< "$pair"
  label="qwen3_8b_e13_tableH_${condition}_cap100_dedicated_retry_${STAMP}"
  [[ ! -e "$RESULT_ROOT/$label" ]] || { echo "refusing existing output: $label" >&2; exit 2; }
  nohup bash "$RUNNER" "$gpu" "$condition" "$label" \
    > "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
  runner_pid=$!
  printf 'condition=%s\ngpu=%s\nlabel=%s\nrunner_pid=%s\nlaunched_at=%s\n' \
    "$condition" "$gpu" "$label" "$runner_pid" "$(date --iso-8601=seconds)" >> "$QUEUE_ROOT/dispatch.log"
  sleep 5
done

printf 'status=retry_dispatched\ncompleted_at=%s\nfull_spcr_attempts=over_budget,rerun_on_gpu0\nlambda0_attempts=over_budget,rerun_on_gpu4\n' \
  "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/RETRY_DISPATCHED.txt"
printf 'status=retry_dispatched\nretry_pending=false\ncompleted_at=%s\n' \
  "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
