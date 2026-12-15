#!/usr/bin/env bash
set -euo pipefail

# Hold the two missing Table H one-step runs until the active Qwen3-32B and
# Llama2-7B queues finish. This preserves free four-GPU groups for Qwen32 and
# keeps the existing six-program concurrency ceiling intact.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QWEN_DISPATCH_ROOT="$RESULT_ROOT/logs/qwen3_32b_spcr_e13_remaining_wave4_20261023"
QWEN_RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_e13_trial_sharded_20261023.sh"
LLAMA_RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
WAVE43_DISPATCH="$PROJECT_ROOT/code/research_propagation/dispatch_llama2_7b_spcr_e13_wave43_20261024-174521.sh"
WAVE43_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave43_20261024-174521"
FINEGRID_DISPATCH="$PROJECT_ROOT/code/research_propagation/dispatch_llama2_7b_spcr_e13_finegrid_w44_w51_20261024-175954.sh"
FINEGRID_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_finegrid_w44_w51_20261024-175954"
TABLEH_RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_tableH_single_step_20261024.sh"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_8b_e13_tableH_after_gpu28_batches_20261024"

mkdir -p "$QUEUE_ROOT"
[[ -s "$TABLEH_RUNNER" ]] || { echo "missing Table H runner: $TABLEH_RUNNER" >&2; exit 2; }
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Table H runs already dispatched: $QUEUE_ROOT/DISPATCHED.txt"
  exit 0
fi
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ -n "$state" && "$state" != Z ]]; then echo "dispatcher already active: pid=$old_pid"; exit 0; fi
  fi
fi
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

while [[ ! -s "$QWEN_DISPATCH_ROOT/ALL_COMPLETED.txt" ]]; do sleep 60; done
while [[ ! -s "$WAVE43_ROOT/DISPATCHED.txt" ]] || ! grep -q '^queue_complete=' "$FINEGRID_ROOT/queue.log" 2>/dev/null; do sleep 60; done
printf 'main_queues_handed_off=%s\n' "$(date --iso-8601=seconds)" >> "$QUEUE_ROOT/watcher_state.txt"

while :; do
  running=0
  ps -eo stat=,args= | awk -v llama="$LLAMA_RUNNER" -v qwen="$QWEN_RUNNER" -v w43="$WAVE43_DISPATCH" -v fg="$FINEGRID_DISPATCH" \
    '$1 !~ /^Z/ && $2 == "bash" && ($3 == llama || $3 == qwen || $3 == w43 || $3 == fg) { found=1 } END { exit !found }' && running=1 || true
  (( running == 0 )) && break
  sleep 60
done

free_gpu_list() {
  local gpu_state apps gpu uuid used
  mapfile -t gpu_state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${gpu_state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if (( used <= 2048 )) && ! grep -Fq "$uuid" <<< "$apps"; then printf '%s\n' "$gpu"; fi
  done
}

mapfile -t free_gpus < <(free_gpu_list)
while (( ${#free_gpus[@]} < 2 )); do sleep 60; mapfile -t free_gpus < <(free_gpu_list); done

STAMP=$(date +%Y%m%d-%H%M%S)
CONDITIONS=(full_spcr lambda0_single_step)
for i in 0 1; do
  condition=${CONDITIONS[$i]}
  label="qwen3_8b_e13_tableH_${condition}_cap100_${STAMP}"
  gpu=${free_gpus[$i]}
  nohup bash "$TABLEH_RUNNER" "$gpu" "$condition" "$label" \
    > "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
  printf 'condition=%s\ngpu=%s\nlabel=%s\nrunner_pid=%s\nlaunched_at=%s\n' \
    "$condition" "$gpu" "$label" "$!" "$(date --iso-8601=seconds)" >> "$QUEUE_ROOT/dispatch.log"
  sleep 5
done
printf 'status=dispatched\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
