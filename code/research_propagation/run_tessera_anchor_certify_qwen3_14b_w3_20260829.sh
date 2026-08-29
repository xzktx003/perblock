#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
TEACHER=/data01/datasets/Qwen3-14B
ANCHOR="$SCRIPT_DIR/results/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829/model"
CANDIDATE="$SCRIPT_DIR/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
SCREEN_ROOT="$SCRIPT_DIR/results/qwen3_14b_w3_tessera_anchor_autoround_screen_20260829"
SCREEN_JSON="$SCREEN_ROOT/independent_screen.json"
RESULT_ROOT="$SCRIPT_DIR/results/qwen3_14b_w3_tessera_anchor_autoround_certify_20260829"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in "$TEACHER/config.json" "$ANCHOR/config.json" "$CANDIDATE/config.json" "$SCREEN_JSON"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python - "$RESULT_ROOT/run_protocol.json" "$TEACHER" "$ANCHOR" "$CANDIDATE" "$SCREEN_JSON" "$GPU_ID" <<'PY'
import json
import sys
from pathlib import Path

output, teacher, anchor, candidate, screen, gpu = sys.argv[1:]
payload = {
    "purpose": "conditional certification of strong-anchor complementary blocks",
    "teacher": teacher,
    "anchor": anchor,
    "candidate": candidate,
    "screen_shortlist": screen,
    "certification_split": "wikitext-2-raw-v1:validation",
    "certification_segments": 24,
    "segment_offset": 8,
    "seqlen": 2048,
    "directions": ["conditional_forward", "conditional_reverse"],
    "gates": {
        "min_nll_improvement": 1e-5,
        "max_margin_violation_regression": 0.0,
        "max_confident_flip_increase": 0,
    },
    "mixed_checkpoint_saved": False,
    "physical_gpu": gpu,
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

for direction in conditional_forward conditional_reverse; do
  python "$SCRIPT_DIR/select_counterfactual_blocks.py" \
    --anchor "$ANCHOR" --candidate "$CANDIDATE" --teacher "$TEACHER" \
    --output-dir "$RESULT_ROOT/${direction}_not_saved" \
    --selection-output "$RESULT_ROOT/${direction}.json" --skip-save-model \
    --candidate-blocks-file "$SCREEN_JSON" \
    --selection-mode "$direction" --seqlen 2048 \
    --selection-segments 24 --selection-segment-offset 8 \
    --min-nll-improvement 1e-5 \
    --max-margin-violation-regression 0.0 --max-confident-flip-increase 0 \
    --temperature 0.65 --margin-cap 4.0 --fragile-threshold 1.0 \
    --device cuda:0 --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/${direction}.log"
done

python - \
  "$RESULT_ROOT/conditional_forward.json" \
  "$RESULT_ROOT/conditional_reverse.json" \
  "$RESULT_ROOT/frozen_certified_choice.json" <<'PY'
import json
import sys
from pathlib import Path

forward_path, reverse_path, output_path = map(Path, sys.argv[1:])
forward = json.loads(forward_path.read_text(encoding="utf-8"))
reverse = json.loads(reverse_path.read_text(encoding="utf-8"))
chosen = min((forward, reverse), key=lambda item: float(item["final_nll"]))
payload = {
    "selection_rule": "lower certification NLL after both directions satisfy the same Pareto gates",
    "chosen_direction": chosen["selection_mode"],
    "accepted_blocks": chosen["accepted_blocks"],
    "initial_risk": chosen["initial_risk"],
    "final_risk": chosen["final_risk"],
    "forward": {
        "accepted_blocks": forward["accepted_blocks"],
        "final_nll": forward["final_nll"],
    },
    "reverse": {
        "accepted_blocks": reverse["accepted_blocks"],
        "final_nll": reverse["final_nll"],
    },
    "test_metrics_used": False,
    "mixed_checkpoint_saved": False,
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

echo "completed: $RESULT_ROOT"
