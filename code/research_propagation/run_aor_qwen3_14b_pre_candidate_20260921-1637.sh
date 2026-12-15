#!/usr/bin/env bash
set -euo pipefail

PROJECT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
GPU=0
RUN_DIR="$PROJECT/code/research_propagation/results/aor_qwen3_14b_pre_candidate_20260921-1637"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
OUTPUT="$RUN_DIR/pre_generation_features.json"

cd "$PROJECT"
if [[ -e "$RUN_DIR" ]]; then
  printf 'Refusing to overwrite existing run directory: %s\n' "$RUN_DIR" >&2
  exit 2
fi

IFS=, read -r GPU_MEM GPU_UTIL < <(
  nvidia-smi --id="$GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' '
)
if (( GPU_MEM > 1024 || GPU_UTIL > 5 )); then
  printf 'GPU %s is not idle enough: memory=%s MiB utilization=%s%%\n' "$GPU" "$GPU_MEM" "$GPU_UTIL" >&2
  exit 3
fi
GPU_PIDS="$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ -n "$GPU_PIDS" ]]; then
  printf 'GPU %s has compute PIDs: %s\n' "$GPU" "$GPU_PIDS" >&2
  exit 4
fi
[[ -f "$SOURCE/config.json" && -f "$ANCHOR/config.json" && -f "$ANCHOR/quantization_config.json" ]]

mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/console.log"
exec > >(tee -a "$LOG") 2>&1
finish() {
  local status=$?
  trap - EXIT
  printf 'finish_local=%s exit_code=%s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$status"
  exit "$status"
}
trap finish EXIT
printf 'start_local=%s gpu=%s memory_mib=%s utilization_pct=%s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$GPU" "$GPU_MEM" "$GPU_UTIL"
printf 'experiment=aor_qwen3_14b_candidate_free_feature_extraction source=%s anchor=%s\n' "$SOURCE" "$ANCHOR"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$PROJECT/code${PYTHONPATH:+:$PYTHONPATH}" \
  python -u -m research_propagation.pre_generation_diagnostic \
    --source "$SOURCE" \
    --anchor "$ANCHOR" \
    --output "$OUTPUT" \
    --segments 4 \
    --seqlen 2048 \
    --selected-count 6
