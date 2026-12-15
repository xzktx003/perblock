#!/usr/bin/env bash
set -euo pipefail

# Queue the Qwen3-32B AutoRound anchor behind the already-running 28-server
# waves. Start only after their dispatchers have finished assigning work and a
# genuinely idle GPU is available.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
WAVE6_DISPATCHED="$RESULT_ROOT/logs/e13_high_beta_queue_wave6_20261023-0500/DISPATCHED.txt"
LLAMA_DISPATCHED="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave1_20261023-0501/DISPATCHED.txt"
DISPATCH_ROOT="$RESULT_ROOT/logs/qwen3_32b_autoround_after_current_20261023"
WRAPPER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_autoround_w3_c4_20261023.sh"
mkdir -p "$DISPATCH_ROOT"

PID_FILE="$DISPATCH_ROOT/watcher.pid"
if [[ -s "$PID_FILE" ]]; then
  old_pid=$(<"$PID_FILE")
  if kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ "$old_state" != Z ]]; then
      echo "dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
printf '%s\n' "$$" > "$PID_FILE"

[[ -f "$WRAPPER" ]] || { echo "missing Qwen3-32B runner: $WRAPPER" >&2; exit 2; }

while [[ ! -s "$WAVE6_DISPATCHED" || ! -s "$LLAMA_DISPATCHED" ]]; do
  sleep 30
done

find_free_gpu() {
  local gpu_state apps gpu used uuid
  mapfile -t gpu_state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${gpu_state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if ! grep -Fq "$uuid" <<< "$apps" && (( used <= 2048 )); then
      printf '%s\n' "$gpu"
      return 0
    fi
  done
  return 1
}

gpu=
while [[ -z "$gpu" ]]; do
  if picked=$(find_free_gpu); then gpu=$picked; else sleep 20; fi
done

STAMP=$(date +%Y%m%d-%H%M%S)
RUN_LOG="$DISPATCH_ROOT/qwen3_32b_autoround_${STAMP}.log"
printf 'gpu=%s\nstamp=%s\nstarted_at=%s\n' "$gpu" "$STAMP" "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/started.txt"
set +e
bash "$WRAPPER" "$gpu" "$STAMP" 1 4 > "$RUN_LOG" 2>&1
rc=$?
set -e
if (( rc == 0 )); then
  printf 'status=completed\nexit_code=0\nfinished_at=%s\nreport=%s\n' \
    "$(date --iso-8601=seconds)" "$PROJECT_ROOT/report/qwen3_32b_autoround_w3_c4_${STAMP}_实验报告.md" \
    > "$DISPATCH_ROOT/COMPLETED.txt"
else
  printf 'status=failed\nexit_code=%s\nfinished_at=%s\nlog=%s\n' \
    "$rc" "$(date --iso-8601=seconds)" "$RUN_LOG" > "$DISPATCH_ROOT/FAILED.txt"
fi
exit "$rc"
