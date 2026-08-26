#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 MODEL_TAG FP_TEACHER PHYSICAL_GPU_ID" >&2
  exit 2
fi

MODEL_TAG=$1
TEACHER=$2
GPU_ID=$3
if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE="$SCRIPT_DIR/results"
OUTPUT_ROOT="$BASE/${MODEL_TAG}_w3_dual_anchor_teacher_alignment_20260826"

declare -A MODELS=(
  [autoround_full]="$BASE/${MODEL_TAG}_w3_autoround_full_128x2048_i200_20260825/model"
  [qdq_full]="$BASE/${MODEL_TAG}_w3_qdq_full_128x2048_i200_20260825/model"
)

for required in "$TEACHER/config.json" "${MODELS[autoround_full]}/config.json" "${MODELS[qdq_full]}/config.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done
mkdir -p "$OUTPUT_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

for name in autoround_full qdq_full; do
  if [[ -f "$OUTPUT_ROOT/${name}.json" ]]; then
    echo "reusing completed alignment result: $OUTPUT_ROOT/${name}.json"
    continue
  fi
  python "$SCRIPT_DIR/evaluate_teacher_alignment.py" \
    --teacher "$TEACHER" \
    --student "${MODELS[$name]}" \
    --output "$OUTPUT_ROOT/${name}.json" \
    --split validation \
    --seqlen 2048 \
    --max-samples 32 \
    --temperature 0.65 \
    --margin-cap 4.0 \
    --fragile-threshold 1.0 \
    --device cuda:0 \
    --dtype bfloat16 \
    2>&1 | tee "$OUTPUT_ROOT/${name}.log"
done

python - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = ["autoround_full", "qdq_full"]
metrics = [
    "top1_agreement",
    "fragile_top1_agreement",
    "confident_flip_rate",
    "mean_margin_violation",
]
payload = {}
for name in names:
    result = json.loads((root / f"{name}.json").read_text())
    payload[name] = {key: result[key] for key in metrics}
    payload[name]["confident_flips"] = result["raw_counts"]["confident_flips"]
metrics.append("confident_flips")
anchor = payload["autoround_full"]
payload["qdq_minus_autoround"] = {
    key: payload["qdq_full"][key] - anchor[key] for key in metrics
}
(root / "comparison.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(payload, indent=2))
PY

echo "completed: $OUTPUT_ROOT"
