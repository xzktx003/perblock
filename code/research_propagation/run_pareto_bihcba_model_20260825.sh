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
ANCHOR="$BASE/${MODEL_TAG}_w3_autoround_full_128x2048_i200_20260825/model"
CANDIDATE="$BASE/${MODEL_TAG}_w3_qdq_full_128x2048_i200_20260825/model"
RESULT_ROOT="$BASE/${MODEL_TAG}_w3_full_budget_pareto_bihcba_20260825"
FORWARD_JSON="$RESULT_ROOT/conditional_forward_selection.json"
REVERSE_JSON="$RESULT_ROOT/conditional_reverse_selection.json"
CHOICE_JSON="$RESULT_ROOT/frozen_direction_choice.json"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in "$TEACHER/config.json" "$ANCHOR/config.json" "$CANDIDATE/config.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

for direction in conditional_forward conditional_reverse; do
  python "$SCRIPT_DIR/select_counterfactual_blocks.py" \
    --anchor "$ANCHOR" \
    --candidate "$CANDIDATE" \
    --teacher "$TEACHER" \
    --output-dir "$RESULT_ROOT/$direction" \
    --selection-output "$RESULT_ROOT/${direction}_selection.json" \
    --seqlen 2048 \
    --selection-segments 32 \
    --min-nll-improvement 1e-5 \
    --max-margin-violation-regression 0 \
    --max-confident-flip-increase 0 \
    --temperature 0.65 \
    --margin-cap 4.0 \
    --fragile-threshold 1.0 \
    --selection-mode "$direction" \
    --device cuda:0 \
    --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/${direction}.log"
done

SELECTED_DIR=$(python - "$FORWARD_JSON" "$REVERSE_JSON" "$CHOICE_JSON" <<'PY'
import json
import sys
from pathlib import Path

forward_path, reverse_path, choice_path = map(Path, sys.argv[1:])
forward = json.loads(forward_path.read_text(encoding="utf-8"))
reverse = json.loads(reverse_path.read_text(encoding="utf-8"))
direction, selected = min(
    [("conditional_forward", forward), ("conditional_reverse", reverse)],
    key=lambda item: item[1]["final_nll"],
)
selected_dir = choice_path.parent / direction
payload = {
    "selection_rule": "minimum validation NLL among FP-decision-Pareto-safe directions",
    "test_metrics_used": False,
    "selected_direction": direction,
    "selected_dir": str(selected_dir),
    "forward_final_risk": forward["final_risk"],
    "reverse_final_risk": reverse["final_risk"],
    "selected_final_risk": selected["final_risk"],
    "selected_accepted_blocks": selected["accepted_blocks"],
}
choice_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(selected_dir)
PY
)

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$SELECTED_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 \
  --split test \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$SELECTED_DIR" \
  --model-key "${MODEL_TAG}_w3_full_budget_pareto_bihcba" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

echo "completed: $RESULT_ROOT"
