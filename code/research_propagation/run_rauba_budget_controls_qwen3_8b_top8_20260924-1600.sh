#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID:-rauba_budget_controls_qwen3_8b_top8_20260924-1600}"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
RAW_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_8b_gate0_20260922-1738/probe.json"
CONTROL_JSON="$PROJECT_ROOT/code/research_propagation/qwen3_8b_budget_control_sets_top8_20260924.json"
LANES="dcep_lcb_top8,dcep_ucb_top8,signed_linear_top8,local_error_top8,riub_proxy_top8,v37_top8"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$RAW_PROBE" && -s "$CONTROL_JSON" ]]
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

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-budget-controls-qwen3-8b-top8; physical_gpu=$GPU_ID; prelaunch_used_mib=$GPU_USED; prelaunch_util_pct=$GPU_UTIL"
python -u code/research_propagation/run_budget_matched_exact_controls.py \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --control-json "$CONTROL_JSON" \
  --raw-probe "$RAW_PROBE" \
  --run-dir "$RUN_DIR" \
  --lanes "$LANES"
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
