#!/usr/bin/env bash
set -Eeuo pipefail

# Retry the missing full AutoRound anchor after dropping AutoRound's redundant
# all-valid 2D mask at Qwen3.5 full-attention blocks. The run is non-timing
# work, so it may share cards when each assigned GPU has adequate free memory.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_8_27b_autoround_unpadded_mask_retry_20261026"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_autoround_unified_20261024.sh"
PYTHON_SCRIPT="$PROJECT_ROOT/code/research_propagation/quantize_autoround_role_manifest_20261021.py"
GPU_LIST=${1:-1,2,3,7}
MIN_FREE_MIB=$((30 * 1024))

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Qwen3.8-27B unpadded-mask retry already dispatched"
  exit 0
fi
[[ -s "$RUNNER" && -s "$PYTHON_SCRIPT" ]] || {
  echo "missing Qwen3.8-27B AutoRound runner or patched quantizer" >&2
  exit 2
}
grep -q 'install_qwen35_unpadded_causal_mask_compatibility' "$PYTHON_SCRIPT" || {
  echo "patched Qwen3.5 unpadded-mask compatibility is absent" >&2
  exit 2
}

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
OUTPUT="$RESULT_ROOT/$LABEL"
LOG="$QUEUE_ROOT/$LABEL.launcher.log"
[[ ! -e "$OUTPUT" ]] || { echo "refusing existing output directory: $OUTPUT" >&2; exit 2; }

nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" > "$LOG" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nstarted_at=%s\nattention_mask_policy=validate and drop internal all-valid 2D masks at full-attention blocks; preserve causal SDPA\n' \
  "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$(date --iso-8601=seconds)" \
  > "$QUEUE_ROOT/DISPATCHED.txt"
printf '%s\n' "$RUN_PID" > "$QUEUE_ROOT/runner.pid"
printf 'pid=%s\nlog=%s\noutput=%s\n' "$RUN_PID" "$LOG" "$OUTPUT"
