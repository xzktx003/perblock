#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_sketch_qwen3_14b_gate0_20260923-0830"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
OUTPUT="$RUN_DIR/probe.json"
REPORT="$PROJECT_ROOT/report/dcep_sketch_qwen3_14b_gate0_result_20260923-0830.md"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" ]]
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$GPU_ID memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU preflight found compute PIDs: $GPU_PIDS" >&2; exit 75; }

python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=$RUN_ID; physical_gpu=$GPU_ID; concurrent_gpu_experiments=1"
echo "source=$SOURCE; anchor=$ANCHOR; no_candidate_checkpoint=true"

python -u "$PROJECT_ROOT/code/research_propagation/probe_dcep_sketch_prior.py" \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$OUTPUT" \
  --segments 4 \
  --seqlen 2048 \
  --selected-count 6 \
  --bits 3 \
  --group-size 128 \
  --sample-size 2048 \
  --rank-by lower_confidence_bound \
  --dtype bfloat16 \
  --seed 20260923 \
  --report "$REPORT"

python - "$OUTPUT" "$RUN_DIR/provenance.json" "$GPU_ID" "$GPU_BUS_ID" "$GPU_USED_MIB" "$GPU_UTIL_PCT" <<'PY'
import hashlib, json, sys, time
from pathlib import Path

probe, output = map(Path, sys.argv[1:3])
payload = {
    "run_id": "dcep_sketch_qwen3_14b_gate0_20260923-0830",
    "probe": str(probe.resolve()),
    "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
    "physical_gpu": sys.argv[3],
    "gpu_bus_id": sys.argv[4],
    "prelaunch_memory_mib": int(sys.argv[5]),
    "prelaunch_utilization_pct": int(sys.argv[6]),
    "candidate_checkpoint_written": False,
    "heldout_or_test_read": False,
    "finished_at_unix": time.time(),
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False))
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
