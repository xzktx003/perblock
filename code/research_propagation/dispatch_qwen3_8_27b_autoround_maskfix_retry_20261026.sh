#!/usr/bin/env bash
set -Eeuo pipefail

# Re-run the failed Qwen3.8-27B AutoRound anchor after making fixed-window
# attention masks boolean for Qwen3.5 SDPA. The four-card layout matches the
# prior attempt, which reached layer 3 without memory failure.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
FAILED_RUN="$RESULT_ROOT/qwen3_8_27b_autoround_unified_seed42_20261026-084753"
QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_autoround_maskfix_retry_20261026"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_autoround_unified_20261024.sh"
GPU_LIST=${1:-2,3,4,7}
MIN_FREE_MIB=$((30 * 1024))

mkdir -p "$QUEUE"
[[ -s "$FAILED_RUN/FAILED.txt" ]] || { echo "prior failed run is not verified: $FAILED_RUN" >&2; exit 2; }
[[ -s "$RUNNER" ]] || { echo "missing AutoRound experiment runner: $RUNNER" >&2; exit 2; }
if [[ -s "$QUEUE/DISPATCHED.txt" ]]; then
  echo "mask-fix retry already dispatched"
  exit 0
fi

IFS=, read -r -a GPUs <<< "$GPU_LIST"
[[ ${#GPUs[@]} -eq 4 ]] || { echo "exactly four physical GPUs are required" >&2; exit 2; }
for gpu in "${GPUs[@]}"; do
  [[ "$gpu" =~ ^[0-7]$ ]] || { echo "invalid GPU ID: $gpu" >&2; exit 2; }
  free_mib=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')
  [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= MIN_FREE_MIB )) || {
    echo "GPU $gpu has insufficient free memory: ${free_mib:-unknown} MiB" >&2
    exit 3
  }
done

STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8_27b_autoround_unified_seed42_${STAMP}"
LOG="$QUEUE/${LABEL}.launcher.log"
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$LOG" 2>&1 < /dev/null &
PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nstarted_at=%s\nmask_dtype=bool\n' \
  "$GPU_LIST" "$LABEL" "$PID" "$RESULT_ROOT/$LABEL" "$(date --iso-8601=seconds)" \
  > "$QUEUE/DISPATCHED.txt"
printf 'pid=%s\nlog=%s\noutput=%s\n' "$PID" "$LOG" "$RESULT_ROOT/$LABEL"
