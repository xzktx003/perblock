#!/usr/bin/env bash
set -euo pipefail

# Keep Llama slots filled while respecting the shared six-run limit. A free
# four-GPU set is reserved for the existing Qwen3 dispatcher.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
QWEN_RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_e13_trial_sharded_20261023.sh"
QWEN_DISPATCHER="$CODE_ROOT/research_propagation/dispatch_qwen3_32b_spcr_e13_after_anchor_20261023.sh"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_fscba_selector_20261023-063955.json"
BETA=0.41875
GAMMA=0.69375
LABEL=llama2_7b_spcr_e13_beta0p41875_gamma0p69375_wave31_add_20261024-102105
DISPATCH_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave31_20261024-102105"

mkdir -p "$DISPATCH_ROOT"
[[ -s "$RUNNER" && -s "$SELECTOR" ]] || { echo "missing runner or frozen selector" >&2; exit 2; }
if [[ -s "$DISPATCH_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$DISPATCH_ROOT/watcher.pid")
  if kill -0 "$old_pid" 2>/dev/null; then
    echo "dispatcher already active: pid=$old_pid"
    exit 0
  fi
fi
printf '%s\n' "$$" > "$DISPATCH_ROOT/watcher.pid"

active_programs() {
  ps -eo stat=,args= | awk -v llama="$RUNNER" -v qwen="$QWEN_RUNNER" \
    '$1 !~ /^Z/ && $2 == "bash" && ($3 == llama || $3 == qwen) { n++ } END { print n + 0 }'
}

free_llama_gpu() {
  local claimed gpu used
  claimed=$(ps -eo stat=,args= | awk -v runner="$RUNNER" \
    '$1 !~ /^Z/ && $2 == "bash" && $3 == runner { print $4 }')
  for gpu in 0 1 2 3 4 5 6 7; do
    grep -qx "$gpu" <<< "$claimed" && continue
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((gpu + 1))p")
    [[ "$used" =~ ^[0-9]+$ ]] && (( used < 40000 )) && { echo "$gpu"; return 0; }
  done
  return 1
}

qwen_dispatcher_alive() {
  ps -eo stat=,args= | awk -v dispatcher="$QWEN_DISPATCHER" \
    '$1 !~ /^Z/ && $2 == "bash" && $3 == dispatcher { found=1 } END { exit !found }'
}

qwen_has_four_free_gpus() {
  local apps state uuid used free=0 gpu
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  mapfile -t state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if ! grep -Fq "$uuid" <<< "$apps" && (( used <= 2048 )); then ((free+=1)); fi
  done
  (( free >= 4 ))
}

while :; do
  [[ ! -e "$RESULT_ROOT/$LABEL" ]] || { echo "output already exists: $RESULT_ROOT/$LABEL" >&2; exit 3; }
  active=$(active_programs)
  gpu=$(free_llama_gpu || true)
  qwen_can_claim=0
  if qwen_dispatcher_alive && qwen_has_four_free_gpus; then qwen_can_claim=1; fi
  if (( active < 6 )) && [[ -n "$gpu" ]] && (( qwen_can_claim == 0 )); then
    sleep 10
    active=$(active_programs)
    gpu=$(free_llama_gpu || true)
    qwen_can_claim=0
    if qwen_dispatcher_alive && qwen_has_four_free_gpus; then qwen_can_claim=1; fi
    if (( active < 6 )) && [[ -n "$gpu" ]] && (( qwen_can_claim == 0 )); then break; fi
  fi
  sleep 30
done

launcher_log="$RESULT_ROOT/logs/${LABEL}.launcher.log"
nohup env LLAMA2_SELECTOR_PATH="$SELECTOR" bash "$RUNNER" "$gpu" "$BETA" "$GAMMA" "$LABEL" \
  > "$launcher_log" 2>&1 < /dev/null &
runner_pid=$!
{
  printf 'gpu=%s\nbeta=%s\ngamma=%s\nlabel=%s\nrunner_pid=%s\nlaunched_at=%s\n' \
    "$gpu" "$BETA" "$GAMMA" "$LABEL" "$runner_pid" "$(date --iso-8601=seconds)"
} > "$DISPATCH_ROOT/DISPATCHED.txt"
printf 'launched=%s pid=%s gpu=%s active_before=%s\n' \
  "$LABEL" "$runner_pid" "$gpu" "$active" >> "$DISPATCH_ROOT/dispatch.log"
