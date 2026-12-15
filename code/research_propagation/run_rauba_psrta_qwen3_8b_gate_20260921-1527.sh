#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="rauba_psrta_qwen3_8b_gate_20260921-1527"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
PHYSICAL_GPU="0"
PROBE_DIR="$RUN_DIR/probe"
PROBE_JSON="$PROBE_DIR/probe.json"
GATE_JSON="$RUN_DIR/gate0.json"
LOG_FILE="$RUN_DIR/console.log"

[[ ! -e "$RUN_DIR" ]] || {
  echo "refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 73
}
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" ]]

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$1 == "0" {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU0 preflight failed: memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]] || {
  echo "GPU0 preflight found compute PIDs: $GPU_COMPUTE_PIDS" >&2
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
echo "experiment=RAUBA projected single-ray task acquisition Gate-0"
echo "physical_gpu=$PHYSICAL_GPU; K=6; screening_only=true; optimizer_steps=0; projected_temporary_parameter_states=36; no_candidate_block_forward_or_checkpoint=true"
echo "protocol=$PROJECT_ROOT/report/rauba_psrta_qwen3_8b_protocol_20260921-1527.md"

python -u -m research_propagation.probe_lcg_reachable_descent_cone \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$PROBE_DIR" \
  --segments 4 \
  --seqlen 2048 \
  --selected-count 6 \
  --selection-method single_ray \
  --bits 3 \
  --group-size 128 \
  --rounding-radius 0.10 \
  --scale-radius 0.10 \
  --uncertainty-scale 1.0 \
  --trust-remote-code

python -u -m research_propagation.evaluate_psrta_gate0 \
  --probe "$PROBE_JSON" \
  --output "$GATE_JSON"
