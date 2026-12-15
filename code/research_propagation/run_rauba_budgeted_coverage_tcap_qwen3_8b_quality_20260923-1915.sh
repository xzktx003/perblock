#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_RUN_ID="${SOURCE_RUN_ID:-rauba_budgeted_coverage_tcap_qwen3_8b_20260923-1905}"
RUN_ID="${RUN_ID:-rauba_budgeted_coverage_tcap_qwen3_8b_quality_20260923-1918}"
SOURCE_RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$SOURCE_RUN_ID"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
QUALITY_DIR="$RUN_DIR/quality"
PILOT_DIR="$QUALITY_DIR/pilot"
SELECTION_DIR="$QUALITY_DIR/cirs_selection"
FINAL_DIR="$QUALITY_DIR/final"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
CANDIDATE="$SOURCE_RUN_DIR/exact/combined"
EXACT="$SOURCE_RUN_DIR/exact/probe.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

[[ -s "$EXACT" && -d "$CANDIDATE" && -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
[[ ! -e "$QUALITY_DIR" ]] || { echo "refusing to reuse $QUALITY_DIR" >&2; exit 73; }
mkdir -p "$PILOT_DIR/bmc_tcap"
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS GPU_USED GPU_UTIL <<< "$GPU_ROW"
MAX_SHARED_USED_MIB="${MAX_SHARED_USED_MIB:-8192}"
[[ "$GPU_USED" -le "$MAX_SHARED_USED_MIB" && "$GPU_UTIL" -le 5 ]] || { echo "GPU not sufficiently free for protected shared run" >&2; exit 74; }
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS" '$1 == bus {print $2}' || true)"
if [[ -n "$GPU_PIDS" && "${ALLOW_LOW_UTIL_SHARED_GPU:-0}" != "1" ]]; then
  echo "GPU has compute pids; set ALLOW_LOW_UTIL_SHARED_GPU=1 only after checking low utilization" >&2
  exit 75
fi
echo "gpu_shared_low_util_guard=1; external_compute_pids=${GPU_PIDS:-none}"
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1
print("visible_cuda_devices=1")
PY

python - "$EXACT" "$PILOT_DIR/manifest.json" "$PILOT_DIR/bmc_tcap/combined" "$CANDIDATE" "$ANCHOR" "$SOURCE" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

exact_path, manifest_path, link_path, candidate, anchor, source = map(Path, sys.argv[1:])
exact = json.loads(exact_path.read_text(encoding="utf-8"))
selected = [int(x) for x in exact["selected_blocks"]]
assert selected and len(set(selected)) == len(selected)
if link_path.exists() or link_path.is_symlink():
    raise SystemExit(f"refusing to overwrite {link_path}")
os.symlink(os.path.relpath(candidate.resolve(), link_path.parent), link_path)
payload = {
    "method": "RAUBA-BMC-TCAP-CIRS-quality",
    "source": str(source.resolve()),
    "anchor": str(anchor.resolve()),
    "lanes": {"bmc_tcap": selected},
    "exact_probe": str(exact_path.resolve()),
    "exact_probe_sha256": hashlib.sha256(exact_path.read_bytes()).hexdigest(),
    "candidate": str(candidate.resolve()),
    "candidate_exists_at_quality_start": True,
    "selection_frozen_before_quality": True,
    "quality_metrics_used_for_selection": False,
    "heldout_or_test_read_during_selection": False,
}
manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution --confidence-delta 0.05

ACCEPTED="$(python - "$SELECTION_DIR/bmc_tcap_selection.json" <<'PY'
import json
import sys
print(",".join(str(x) for x in json.load(open(sys.argv[1])).get("accepted_blocks", [])))
PY
)"
echo "cirs_accepted_blocks=$ACCEPTED"
if [[ -z "$ACCEPTED" ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no block"
  date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
  exit 0
fi

mkdir -p "$FINAL_DIR"
python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" \
  --selection "$SELECTION_DIR/bmc_tcap_selection.json" \
  --output-dir "$FINAL_DIR/model" --manifest "$FINAL_DIR/composition_manifest.json"
python -u code/research_propagation/evaluate_ppl.py \
  --model "$FINAL_DIR/model" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16
python -u code/research_propagation/evaluate_ppl.py \
  --model "$FINAL_DIR/model" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16
python -u code/research_propagation/evaluate_six_tasks.py \
  --model "$FINAL_DIR/model" --model-key rauba_bmc_tcap_qwen3_8b \
  --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
  --device cuda:0 --batch-size 8 --dtype bfloat16 --trust-remote-code
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" --packed-model "$FINAL_DIR/model" \
  --method RAUBA-BMC-TCAP-Qwen3-8B-W3 --bits 3 --group-size 128 \
  --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --output "$FINAL_DIR/effective_bitwidth.json"

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
