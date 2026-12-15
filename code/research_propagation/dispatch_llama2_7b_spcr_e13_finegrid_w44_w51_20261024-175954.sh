#!/usr/bin/env bash
set -euo pipefail

# Sequential local fine-grid queue. It waits for wave43 to launch, honors the
# shared six-experiment cap, and leaves a four-free-GPU group to the Qwen queue.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
QWEN_DISPATCHER="$CODE_ROOT/research_propagation/dispatch_qwen3_32b_spcr_e13_after_anchor_20261023.sh"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_fscba_selector_20261023-063955.json"
BATCH_TS=20261024-175954
WAVE43_DISPATCH_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave43_20261024-174521"
QUEUE_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_finegrid_w44_w51_$BATCH_TS"
mkdir -p "$QUEUE_ROOT"
[[ -s "$RUNNER" && -s "$SELECTOR" ]] || { echo "missing runner or frozen selector" >&2; exit 2; }
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if kill -0 "$old_pid" 2>/dev/null; then echo "queue already active: pid=$old_pid"; exit 0; fi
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
  mapfile -t state < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  for gpu in 0 1 2 3 4 5 6 7; do
    grep -qx "$gpu" <<< "$claimed" && continue
    read -r _ free <<< "${state[$gpu]:-}"
    [[ "$free" =~ ^[0-9]+$ ]] || continue
    # Llama-2 wave47 peaked at about 32 GiB on an 80 GiB card while sharing
    # with a Qwen shard. Keep at least 44 GiB free before dispatch, and never
    # place two Llama runners on the same physical GPU.
    if (( free >= 45056 )); then
      echo "$gpu"
      return 0
    fi
  done
  return 1
}
qwen_can_claim_four() {
  local apps state uuid used free=0 gpu
  ps -eo stat=,args= | awk -v dispatcher="$QWEN_DISPATCHER" \
    '$1 !~ /^Z/ && $2 == "bash" && $3 == dispatcher { found=1 } END { exit !found }' || return 1
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  mapfile -t state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if ! grep -Fq "$uuid" <<< "$apps" && (( used <= 2048 )); then ((free+=1)); fi
  done
  (( free >= 4 ))
}

# Start these after wave43 has been handed off, so the queue managers do not
# race for a newly freed slot.
while [[ ! -s "$WAVE43_DISPATCH_ROOT/DISPATCHED.txt" ]]; do sleep 20; done
printf 'wave43_handoff_seen=%s\n' "$(date --iso-8601=seconds)" >> "$QUEUE_ROOT/queue.log"

POINTS=(
  "44|0.4109375|0.6875|llama2_7b_spcr_e13_beta0p4109375_gamma0p6875_wave44_fine_20261024-175954"
  "45|0.4140625|0.6875|llama2_7b_spcr_e13_beta0p4140625_gamma0p6875_wave45_fine_20261024-175954"
  "46|0.4125|0.6859375|llama2_7b_spcr_e13_beta0p4125_gamma0p6859375_wave46_fine_20261024-175954"
  "47|0.4125|0.6890625|llama2_7b_spcr_e13_beta0p4125_gamma0p6890625_wave47_fine_20261024-175954"
  "48|0.4109375|0.6859375|llama2_7b_spcr_e13_beta0p4109375_gamma0p6859375_wave48_fine_20261024-175954"
  "49|0.4140625|0.6890625|llama2_7b_spcr_e13_beta0p4140625_gamma0p6890625_wave49_fine_20261024-175954"
  "50|0.4109375|0.6890625|llama2_7b_spcr_e13_beta0p4109375_gamma0p6890625_wave50_fine_20261024-175954"
  "51|0.4140625|0.6859375|llama2_7b_spcr_e13_beta0p4140625_gamma0p6859375_wave51_fine_20261024-175954"
)
for point in "${POINTS[@]}"; do
  IFS='|' read -r wave beta gamma label <<< "$point"
  [[ ! -e "$RESULT_ROOT/$label" ]] || { echo "output already exists: $label" >&2; continue; }
  while :; do
    active=$(active_programs)
    gpu=$(free_llama_gpu || true)
    if (( active < 6 )) && [[ -n "$gpu" ]] && ! qwen_can_claim_four; then
      sleep 10
      active=$(active_programs)
      gpu=$(free_llama_gpu || true)
      if (( active < 6 )) && [[ -n "$gpu" ]] && ! qwen_can_claim_four; then break; fi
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
  sleep 10
 done
printf 'queue_complete=%s\n' "$(date --iso-8601=seconds)" >> "$QUEUE_ROOT/queue.log"
