#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
FAILED_RUN="$RESULT_ROOT/qwen3_8_27b_autoround_unified_seed42_20261026-095049"
QUEUE="$RESULT_ROOT/logs/qwen3_8_27b_autoround_maskless_retry_20261026"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_autoround_unified_20261024.sh"
MASK_DATASET="$PROJECT_ROOT/code/research_propagation/quantize_autoround_role_manifest_20261021.py"
GPU_LIST=${1:-2,3,4,7}
MIN_FREE_MIB=$((30 * 1024))

mkdir -p "$QUEUE"
[[ -s "$FAILED_RUN/FAILED.txt" ]] || { echo "previous mask-shape failure is not verified: $FAILED_RUN" >&2; exit 2; }
[[ -s "$RUNNER" && -s "$MASK_DATASET" ]] || { echo "missing AutoRound runner or corrected calibration dataset" >&2; exit 2; }
grep -Fq 'attention_mask_dtype": "omitted' "$MASK_DATASET" || {
  echo "corrected no-mask calibration policy is not present" >&2
  exit 2
}
if [[ -s "$QUEUE/DISPATCHED.txt" ]]; then
  echo "maskless retry already dispatched"
  exit 0
fi

IFS=, read -r -a GPUs <<< "$GPU_LIST"
[[ ${#GPUs[@]} -eq 4 ]] || { echo "exactly four physical GPUs are required" >&2; exit 2; }
for gpu in "${GPUs[@]}"; do
  [[ "$gpu" =~ ^[0-7]$ ]] || { echo "invalid GPU ID: $gpu" >&2; exit 2; }
done

printf 'status=waiting\ngpu_list=%s\nminimum_free_mib_per_gpu=%s\nwaiting_since=%s\n' \
  "$GPU_LIST" "$MIN_FREE_MIB" "$(date --iso-8601=seconds)" > "$QUEUE/WAITING.txt"
while :; do
  ready=1
  for gpu in "${GPUs[@]}"; do
    free_mib=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')
    if [[ ! "$free_mib" =~ ^[0-9]+$ ]] || (( free_mib < MIN_FREE_MIB )); then
      ready=0
      break
    fi
  done
  (( ready )) && break
  sleep 60
done

STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8_27b_autoround_unified_seed42_${STAMP}"
LOG="$QUEUE/${LABEL}.launcher.log"
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$LOG" 2>&1 < /dev/null &
PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nstarted_at=%s\nattention_mask=omitted_fixed_length_no_padding\n' \
  "$GPU_LIST" "$LABEL" "$PID" "$RESULT_ROOT/$LABEL" "$(date --iso-8601=seconds)" \
  > "$QUEUE/DISPATCHED.txt"
rm -f "$QUEUE/WAITING.txt"
printf 'pid=%s\nlog=%s\noutput=%s\n' "$PID" "$LOG" "$RESULT_ROOT/$LABEL"
