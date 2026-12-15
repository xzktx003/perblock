#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="rauba_cpc_tcapsynth_qwen3_14b_20260924-2230"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
RAW_PROBE="$PROJECT_ROOT/code/research_propagation/results/rauba_cb_lazytcap_qwen3_14b_20260923-2300/frozen/clean_probe.json"
GPU="${1:-0}"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$RAW_PROBE" ]]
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
echo "experiment=RAUBA-CPC-TCAP-Synth Qwen3-14B"
echo "physical_gpu=$GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"
echo "raw_probe=$RAW_PROBE"
echo "protocol=training-only CPC shortlist followed by four-fold one-step TCAP-Synth refinement"

python -u code/research_propagation/run_cpc_tcapsynth.py \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --raw-probe "$RAW_PROBE" \
  --run-dir "$RUN_DIR" \
  --lane cpc_tcapsynth \
  --exact-k 4 \
  --min-budget 4 \
  --max-budget 4 \
  --segments 4 \
  --seqlen 2048 \
  --bits 3 \
  --group-size 128

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
