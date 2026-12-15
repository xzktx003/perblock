#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_directional_qwen3_14b_20260923-1835"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
GPU_ID="${PHYSICAL_GPU:-0}"
[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$ROW" ]]
IFS=',' read -r BUS USED UTIL <<< "$ROW"
[[ "$USED" -le 4096 && "$UTIL" -le 5 ]] || { echo "GPU not idle: $USED MiB/$UTIL%" >&2; exit 74; }
PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$BUS" '$1 == bus {print $2}' || true)"
[[ -z "$PIDS" ]] || { echo "GPU has compute pids: $PIDS" >&2; exit 75; }
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1
print("visible_cuda_devices=1")
PY
date '+start_local=%Y-%m-%dT%H:%M:%S%z'
python -u "$PROJECT_ROOT/code/research_propagation/probe_dcep_sketch_prior.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$RUN_DIR/probe.json" \
  --segments 4 --seqlen 2048 --selected-count 6 --bits 3 --group-size 128 \
  --sample-size 2048 --rank-by lower_confidence_bound --dtype bfloat16 \
  --seed 20260923 --report "$PROJECT_ROOT/report/dcep_directional_qwen3_14b_result_20260923-1835.md"
python - "$RUN_DIR/probe.json" "$RUN_DIR/provenance.json" "$GPU_ID" "$BUS" "$USED" "$UTIL" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
probe, out = map(Path, sys.argv[1:3])
payload = {
    "run_id": "dcep_directional_qwen3_14b_20260923-1835",
    "probe": str(probe.resolve()),
    "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
    "physical_gpu": sys.argv[3], "gpu_bus_id": sys.argv[4],
    "prelaunch_memory_mib": int(sys.argv[5]), "prelaunch_utilization_pct": int(sys.argv[6]),
    "candidate_checkpoint_written": False, "heldout_or_test_read": False,
    "finished_at_unix": time.time(),
}
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("provenance=" + str(out))
PY
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
