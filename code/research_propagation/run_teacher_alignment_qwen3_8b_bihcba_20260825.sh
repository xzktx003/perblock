#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
TEACHER=/data01/datasets/Qwen3-8B
BASE="$SCRIPT_DIR/results"
OUTPUT_ROOT="$BASE/qwen3_8b_w3_teacher_alignment_analysis_20260825"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "refusing to overwrite existing output: $OUTPUT_ROOT" >&2
  exit 1
fi
mkdir -p "$OUTPUT_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

declare -A MODELS=(
  [autoround_full]="$BASE/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
  [qdq_full]="$BASE/qwen3_8b_w3_qdq_full_128x2048_i200_20260825/model"
  [bihcba_forward]="$BASE/qwen3_8b_w3_full_budget_bihcba_20260825/conditional_forward"
  [bihcba_reverse]="$BASE/qwen3_8b_w3_full_budget_bihcba_20260825/conditional_reverse"
)

for name in autoround_full qdq_full bihcba_forward bihcba_reverse; do
  python "$SCRIPT_DIR/evaluate_teacher_alignment.py" \
    --teacher "$TEACHER" \
    --student "${MODELS[$name]}" \
    --output "$OUTPUT_ROOT/${name}.json" \
    --split validation \
    --seqlen 2048 \
    --max-samples 16 \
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
names = ["autoround_full", "qdq_full", "bihcba_forward", "bihcba_reverse"]
metrics = [
    "top1_agreement",
    "fragile_top1_agreement",
    "confident_flip_rate",
    "mean_margin_violation",
]
payload = {
    name: {key: json.loads((root / f"{name}.json").read_text())[key] for key in metrics}
    for name in names
}
anchor = payload["autoround_full"]
payload["deltas_vs_autoround"] = {
    name: {key: values[key] - anchor[key] for key in metrics}
    for name, values in payload.items()
    if name != "deltas_vs_autoround"
}
(root / "comparison.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(payload, indent=2))
PY

echo "completed: $OUTPUT_ROOT"
