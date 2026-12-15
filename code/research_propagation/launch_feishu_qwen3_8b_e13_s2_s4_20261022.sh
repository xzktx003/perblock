#!/usr/bin/env bash
set -euo pipefail

# Launch the two missing Table F conditions against the same frozen E13 library.
# Args: physical GPU for S2 and/or S4; use - for a task not being launched.
GPU_S2=${1:--}
GPU_S4=${2:--}
[[ "$GPU_S2" == - || "$GPU_S2" =~ ^[0-7]$ ]] || { echo "GPU index for S2 must be 0..7 or -" >&2; exit 2; }
[[ "$GPU_S4" == - || "$GPU_S4" =~ ^[0-7]$ ]] || { echo "GPU index for S4 must be 0..7 or -" >&2; exit 2; }
[[ "$GPU_S2" != - || "$GPU_S4" != - ]] || { echo "select at least one task" >&2; exit 2; }
[[ "$GPU_S2" == - || "$GPU_S4" == - || "$GPU_S2" != "$GPU_S4" ]] || { echo "S2 and S4 require distinct GPUs" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT="$RESULT_ROOT/logs"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_feishu_qwen3_8b_e13_composition_gate_20261021.sh"
LIBRARY_RUN_DIR="$RESULT_ROOT/qwen3_8b_e13_fixed_library_B4_20261021-1910/run"
LIBRARY_LANE=qwen3_8b_e13_fixed_library_B4_20261021-1910
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL_S2="qwen3_8b_e13_S2_independent_gateon_${STAMP}"
LABEL_S4="qwen3_8b_e13_S4_independent_gateoff_${STAMP}"
MANIFEST="$RESULT_ROOT/s2_s4_launch_${STAMP}.tsv"

for path in \
  "$RUNNER" \
  "$LIBRARY_RUN_DIR/result_summary.json" \
  "$LIBRARY_RUN_DIR/frozen/freeze_manifest.json" \
  "$LIBRARY_RUN_DIR/exact/$LIBRARY_LANE/probe.json" \
  "$LIBRARY_RUN_DIR/exact/$LIBRARY_LANE/combined/model.safetensors.index.json"; do
  [[ -e "$path" ]] || { echo "missing frozen Table F input: $path" >&2; exit 2; }
done

check_idle() {
  local gpu=$1 values memory utilization
  values=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  IFS=, read -r memory utilization <<< "$values"
  memory=${memory//[[:space:]]/}
  utilization=${utilization//[[:space:]]/}
  [[ "$memory" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ ]] || {
    echo "could not parse GPU $gpu status: $values" >&2; exit 2;
  }
  (( memory < 1536 && utilization <= 10 )) || {
    echo "refusing to launch on busy GPU $gpu: ${memory} MiB, ${utilization}%" >&2; exit 2;
  }
}

[[ "$GPU_S2" == - ]] || check_idle "$GPU_S2"
[[ "$GPU_S4" == - ]] || check_idle "$GPU_S4"
mkdir -p "$LOG_ROOT"
: > "$MANIFEST"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader \
  > "$RESULT_ROOT/s2_s4_prelaunch_${STAMP}.csv"

launch() {
  local gpu=$1 composition=$2 gate=$3 label=$4
  nohup bash "$RUNNER" "$gpu" "$composition" "$gate" "$label" \
    "$LIBRARY_RUN_DIR" "$LIBRARY_LANE" \
    > "$LOG_ROOT/$label.launch.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\t%s\t%s\t%s\n' "$gpu" "$label" "$pid" "$LOG_ROOT/$label.launch.log" >> "$MANIFEST"
  printf 'started gpu=%s pid=%s composition=%s final_gate=%s label=%s\n' \
    "$gpu" "$pid" "$composition" "$gate" "$label"
}

[[ "$GPU_S2" == - ]] || launch "$GPU_S2" independent on "$LABEL_S2"
[[ "$GPU_S4" == - ]] || launch "$GPU_S4" independent off "$LABEL_S4"
date --iso-8601=seconds > "$RESULT_ROOT/s2_s4_started_${STAMP}.txt"
printf 'manifest=%s\n' "$MANIFEST"
