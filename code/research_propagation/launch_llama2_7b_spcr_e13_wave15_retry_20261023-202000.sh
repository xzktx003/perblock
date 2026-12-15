#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
STAMP=20261023-202000
QUEUE="$PROJECT_ROOT/code/research_propagation/configs/feishu_gaps_20261021/llama2_7b_spcr_e13_wave15_retry_${STAMP}.tsv"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_llama2_7b_spcr_e13_trial_20261023.sh"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_fscba_selector_20261023-063955.json"
LOG_ROOT="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave15_retry_${STAMP}"
[[ -s "$QUEUE" && -x "$RUNNER" && -s "$SELECTOR" ]] || { echo "missing wave15 retry input" >&2; exit 2; }
mkdir -p "$LOG_ROOT"
while IFS=$'\t' read -r gpu beta gamma suffix; do
  [[ -n "$suffix" ]] || continue
  label="llama2_7b_spcr_e13_${suffix}_${STAMP}"
  out="$RESULT_ROOT/$label"
  [[ ! -e "$out" ]] || { echo "refusing existing run: $out" >&2; exit 2; }
  LLAMA2_SELECTOR_PATH="$SELECTOR" nohup bash "$RUNNER" "$gpu" "$beta" "$gamma" "$label" \
    > "$LOG_ROOT/${label}.log" 2>&1 < /dev/null &
  pid=$!
  printf 'gpu=%s\nbeta=%s\ngamma=%s\nlabel=%s\npid=%s\nlaunched_at=%s\n' \
    "$gpu" "$beta" "$gamma" "$label" "$pid" "$(date --iso-8601=seconds)" \
    > "$LOG_ROOT/${label}.launched"
done < "$QUEUE"
printf 'status=launched\nqueue=%s\nselector=%s\nlog_root=%s\n' \
  "$QUEUE" "$SELECTOR" "$LOG_ROOT" > "$LOG_ROOT/DISPATCHED.txt"
