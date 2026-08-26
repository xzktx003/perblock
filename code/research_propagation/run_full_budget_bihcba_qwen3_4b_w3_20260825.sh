#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_ROOT="$SCRIPT_DIR/results"
ANCHOR="$BASE_ROOT/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
CANDIDATE="$BASE_ROOT/qwen3_4b_w3_qdq_full_128x2048_i200_20260825/model"
RESULT_ROOT="$BASE_ROOT/qwen3_4b_w3_full_budget_bihcba_20260825"
FORWARD_DIR="$RESULT_ROOT/conditional_forward"
REVERSE_DIR="$RESULT_ROOT/conditional_reverse"
FORWARD_JSON="$RESULT_ROOT/conditional_forward_selection.json"
REVERSE_JSON="$RESULT_ROOT/conditional_reverse_selection.json"
CHOICE_JSON="$RESULT_ROOT/frozen_direction_choice.json"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in "$ANCHOR/config.json" "$CANDIDATE/config.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite checkpoint file: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python "$SCRIPT_DIR/select_counterfactual_blocks.py" \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --output-dir "$FORWARD_DIR" \
  --selection-output "$FORWARD_JSON" \
  --seqlen 2048 \
  --selection-segments 32 \
  --min-nll-improvement 1e-5 \
  --selection-mode conditional_forward \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/conditional_forward.log"

python "$SCRIPT_DIR/select_counterfactual_blocks.py" \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --output-dir "$REVERSE_DIR" \
  --selection-output "$REVERSE_JSON" \
  --seqlen 2048 \
  --selection-segments 32 \
  --min-nll-improvement 1e-5 \
  --selection-mode conditional_reverse \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/conditional_reverse.log"

SELECTED_DIR=$(python - "$FORWARD_JSON" "$REVERSE_JSON" "$CHOICE_JSON" <<'PY'
import json
import sys
from pathlib import Path

forward_path, reverse_path, choice_path = map(Path, sys.argv[1:])
forward = json.loads(forward_path.read_text(encoding="utf-8"))
reverse = json.loads(reverse_path.read_text(encoding="utf-8"))
if reverse["final_nll"] < forward["final_nll"]:
    direction = "conditional_reverse"
    selected = reverse
    selected_dir = reverse_path.parent / direction
else:
    direction = "conditional_forward"
    selected = forward
    selected_dir = forward_path.parent / direction
payload = {
    "selection_rule": "minimum held-out WikiText-2 validation NLL; test unopened",
    "selected_direction": direction,
    "selected_dir": str(selected_dir),
    "forward_final_nll": forward["final_nll"],
    "reverse_final_nll": reverse["final_nll"],
    "selected_final_nll": selected["final_nll"],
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
  --model-key qwen3_4b_w3_full_budget_bihcba \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

echo "completed: $RESULT_ROOT"
