#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="repair_first_screen_qwen3_8b_20260921-1340"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
PROBE="$RUN_DIR/source_repair_probe.json"
LOG_FILE="$RUN_DIR/console.log"

[[ ! -e "$RUN_DIR" ]] || {
  echo "refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 73
}
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" ]]

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$PHYSICAL_GPU memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]] || {
  echo "GPU preflight found compute PIDs: $GPU_COMPUTE_PIDS" >&2
  exit 75
}
RUNNING_REPO_EXPERIMENTS="$(ps -eo args | rg "$PROJECT_ROOT/code/research_propagation/(run_|continue_).*\.sh|python .*research_propagation\.(probe|select_sparse_pilot|evaluate_)" | rg -v 'rg ' || true)"
[[ -z "$RUNNING_REPO_EXPERIMENTS" ]] || {
  echo "refusing to overlap another repository experiment:" >&2
  echo "$RUNNING_REPO_EXPERIMENTS" >&2
  exit 76
}

mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
finish_audit() {
  local exit_code="$?"
  trap - EXIT
  echo "exit_code=$exit_code"
  echo "finish_local=$(date '+%Y-%m-%dT%H:%M:%S%z')"
  exit "$exit_code"
}
trap finish_audit EXIT

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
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
echo "experiment=RF-TCAP source-repair counterfactual screen only"
echo "physical_gpu=$PHYSICAL_GPU; candidates=0; optimizer_updates=0; checkpoint_writes=0"
echo "protocol=$PROJECT_ROOT/report/repair_first_screen_qwen3_8b_protocol_20260921-1340.md"

python -u -m research_propagation.probe_source_repair_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$PROBE" \
  --segments 1 \
  --seqlen 2048 \
  --k 4 \
  --trust-remote-code
