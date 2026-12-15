#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_RUN_ID="${SOURCE_RUN_ID:-rauba_cpc_lazytcap_qwen3_14b_20260924-2010}"
RUN_ID="${RUN_ID:-rauba_cpc_lazytcap_qwen3_14b_quality_20260924-2020}"
LANE="${LANE:-cpc_lazytcap_adaptive}"
SOURCE_RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$SOURCE_RUN_ID"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS GPU_USED GPU_UTIL <<< "$GPU_ROW"
[[ "$GPU_USED" -le 4096 && "$GPU_UTIL" -le 5 ]] || { echo "GPU preflight failed" >&2; exit 74; }
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS" '$1 == bus {print $2}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU has compute pids: $GPU_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY
date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-CPC-LazyTCAP-quality; model=Qwen3-14B; lane=$LANE; physical_gpu=$GPU_ID; prelaunch_used_mib=$GPU_USED; prelaunch_util_pct=$GPU_UTIL"
python -u code/research_propagation/run_budget_control_quality.py \
  --source "$SOURCE" --anchor "$ANCHOR" --source-run-dir "$SOURCE_RUN_DIR" \
  --lane "$LANE" --run-dir "$RUN_DIR" --c4-arrow "$C4_ARROW" \
  --model-key "rauba_${LANE}_qwen3_14b" \
  --bitwidth-method "RAUBA-${LANE}-Qwen3-14B-W3"
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
