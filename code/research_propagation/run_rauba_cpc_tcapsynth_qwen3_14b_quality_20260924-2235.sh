#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE_RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/rauba_cpc_tcapsynth_qwen3_14b_20260924-2230"
RUN_ID="rauba_cpc_tcapsynth_qwen3_14b_quality_20260924-2235"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
GPU="${1:-0}"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
[[ -s "$SOURCE_RUN_DIR/frozen/freeze_manifest.json" && -s "$SOURCE_RUN_DIR/exact/cpc_tcapsynth/probe.json" ]]
GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$GPU memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]] || { echo "GPU preflight found compute PIDs: $GPU_COMPUTE_PIDS" >&2; exit 75; }

exec > >(tee -a "$PROJECT_ROOT/code/research_propagation/results/${RUN_ID}.console.log") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-CPC-TCAP-Synth Qwen3-14B quality"
echo "physical_gpu=$GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT"

python -u code/research_propagation/run_budget_control_quality.py \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --source-run-dir "$SOURCE_RUN_DIR" \
  --lane cpc_tcapsynth \
  --run-dir "$RUN_DIR" \
  --c4-arrow "$C4_ARROW" \
  --model-key rauba_cpc_tcapsynth_qwen3_14b \
  --bitwidth-method RAUBA-CPC-TCAP-Synth-Qwen3-14B-W3

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
