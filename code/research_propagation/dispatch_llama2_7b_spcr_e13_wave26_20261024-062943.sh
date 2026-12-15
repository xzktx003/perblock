#!/usr/bin/env bash
set -euo pipefail

# Continue the local gamma refinement around the current best Llama-2 result.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
QWEN_RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_e13_trial_sharded_20261023.sh"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_fscba_selector_20261023-063955.json"
GPU=1
BETA=0.4125
GAMMA=0.69375
LABEL=llama2_7b_spcr_e13_beta0p4125_gamma0p69375_wave26_add_20261024-062943
LOG_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave26_20261024-062943"

mkdir -p "$RESULT_ROOT/logs" "$LOG_ROOT"
[[ -s "$RUNNER" && -s "$SELECTOR" ]] || { echo "missing runner or frozen selector" >&2; exit 2; }

active_programs() {
  ps -eo stat=,args= | awk -v llama="$RUNNER" -v qwen="$QWEN_RUNNER" \
    '$1 !~ /^Z/ && $2 == "bash" && ($3 == llama || $3 == qwen) { n++ } END { print n + 0 }'
}

while :; do
  [[ ! -e "$RESULT_ROOT/$LABEL" ]] || { echo "output already exists: $RESULT_ROOT/$LABEL" >&2; exit 3; }
  active=$(active_programs)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((GPU + 1))p")
  if (( active < 6 )) && [[ "$used" =~ ^[0-9]+$ ]] && (( used < 40000 )); then
    break
  fi
  sleep 60
done

launcher_log="$RESULT_ROOT/logs/${LABEL}.launcher.log"
nohup env LLAMA2_SELECTOR_PATH="$SELECTOR" bash "$RUNNER" "$GPU" "$BETA" "$GAMMA" "$LABEL" \
  > "$launcher_log" 2>&1 < /dev/null &
runner_pid=$!
{
  printf 'gpu=%s\nbeta=%s\ngamma=%s\nlabel=%s\nrunner_pid=%s\nlaunched_at=%s\n' \
    "$GPU" "$BETA" "$GAMMA" "$LABEL" "$runner_pid" "$(date --iso-8601=seconds)"
} > "$RESULT_ROOT/logs/${LABEL}.launched"
printf 'launched=%s pid=%s gpu=%s active_before=%s memory_used_mib_before=%s\n' \
  "$LABEL" "$runner_pid" "$GPU" "$active" "$used" >> "$LOG_ROOT/dispatch.log"
