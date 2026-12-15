#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID:-rauba_budget_matched_controls_qwen3_8b_budget4_20260927}"
SOURCE_RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
QUALITY_TAG="${QUALITY_TAG:-20260927}"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
LANES="${LANES:-local_error_top8,riub_proxy_top8,v37_top8}"

[[ -d "$SOURCE_RUN_DIR/exact" && -s "$SOURCE_RUN_DIR/result_summary.json" ]]
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS GPU_USED GPU_UTIL <<< "$GPU_ROW"
[[ "$GPU_USED" -le 4096 && "$GPU_UTIL" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$GPU_ID memory_mib=$GPU_USED util_pct=$GPU_UTIL" >&2
  exit 74
}
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU compute PIDs: $GPU_PIDS" >&2; exit 75; }

python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+quality_start_local=%Y-%m-%dT%H:%M:%S%z'
IFS=',' read -r -a LANE_ARRAY <<< "$LANES"
for lane in "${LANE_ARRAY[@]}"; do
  summary="$SOURCE_RUN_DIR/exact/$lane/result_summary.json"
  [[ -s "$summary" ]] || { echo "missing lane summary: $summary" >&2; exit 76; }
  selected_count="$(python - "$summary" <<'PY'
import json, sys
payload=json.load(open(sys.argv[1], encoding='utf-8'))
print(len(payload.get('exact_selected_blocks', [])))
PY
)"
  QUALITY_DIR="$PROJECT_ROOT/code/research_propagation/results/rauba_budget_control_quality_${lane}_budget4_qwen3_8b_${QUALITY_TAG}"
  [[ ! -e "$QUALITY_DIR" ]] || { echo "refusing to reuse $QUALITY_DIR" >&2; exit 77; }
  echo "lane=$lane selected_count=$selected_count quality_dir=$QUALITY_DIR"
  python -u code/research_propagation/run_budget_control_quality.py \
    --source "$SOURCE" \
    --anchor "$ANCHOR" \
    --source-run-dir "$SOURCE_RUN_DIR" \
    --lane "$lane" \
    --run-dir "$QUALITY_DIR" \
    --c4-arrow "$C4_ARROW" \
    --model-key "rauba_${lane}_budget4_qwen3_8b" \
    --bitwidth-method "RAUBA-${lane}-budget4-Qwen3-8B-W3"
done
date '+quality_finish_local=%Y-%m-%dT%H:%M:%S%z'
