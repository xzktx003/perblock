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
RESULT_ROOT="$BASE/${MODEL_TAG}_w3_screen_certified_composition_20260827"
SCREEN_JSON="$RESULT_ROOT/independent_screen.json"
FORWARD_JSON="$RESULT_ROOT/conditional_forward_certification.json"
REVERSE_JSON="$RESULT_ROOT/conditional_reverse_certification.json"
CHOICE_JSON="$RESULT_ROOT/frozen_certified_choice.json"

EXTERNAL_RESULT_ROOT=""
if [[ -n "${PERBLOCK_CHECKPOINT_ROOT:-}" ]]; then
  if [[ "$PERBLOCK_CHECKPOINT_ROOT" != /* ]]; then
    echo "PERBLOCK_CHECKPOINT_ROOT must be an absolute path" >&2
    exit 2
  fi
  EXTERNAL_RESULT_ROOT="$PERBLOCK_CHECKPOINT_ROOT/${MODEL_TAG}_w3_screen_certified_composition_20260827"
fi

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
if [[ -n "$EXTERNAL_RESULT_ROOT" && -e "$EXTERNAL_RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing external checkpoint directory: $EXTERNAL_RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT"
if [[ -n "$EXTERNAL_RESULT_ROOT" ]]; then
  mkdir -p "$EXTERNAL_RESULT_ROOT/conditional_forward" "$EXTERNAL_RESULT_ROOT/conditional_reverse"
  ln -s "$EXTERNAL_RESULT_ROOT/conditional_forward" "$RESULT_ROOT/conditional_forward"
  ln -s "$EXTERNAL_RESULT_ROOT/conditional_reverse" "$RESULT_ROOT/conditional_reverse"
fi

python "$SCRIPT_DIR/model_identity.py" \
  --model "$TEACHER" --model-tag "$MODEL_TAG" \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$MODEL_TAG" "$TEACHER" "$ANCHOR" \
  "$CANDIDATE" "$GPU_ID" "$EXTERNAL_RESULT_ROOT" <<'PY'
import json
import sys
import time
from pathlib import Path

output, tag, teacher, anchor, candidate, gpu, external_root = sys.argv[1:]
payload = {
    "purpose": "disjoint_screen_then_certify_quantized_block_composition",
    "model_tag": tag,
    "teacher": teacher,
    "anchor": anchor,
    "candidate": candidate,
    "format": "symmetric_integer_W3A16_group128",
    "screen": {
        "split": "wikitext-2-raw-v1:validation",
        "segment_offset": 0,
        "segments": 8,
        "sequence_length": 2048,
        "mode": "independent_counterfactual_pareto",
    },
    "certification": {
        "split": "wikitext-2-raw-v1:validation",
        "segment_offset": 8,
        "segments": 24,
        "sequence_length": 2048,
        "directions": ["conditional_forward", "conditional_reverse"],
        "gates": {
            "minimum_nll_improvement": 1e-5,
            "maximum_margin_violation_regression": 0.0,
            "maximum_confident_flip_increase": 0,
        },
        "test_metrics_used": False,
    },
    "evaluation": {
        "ppl_split": "wikitext-2-raw-v1:test",
        "ppl_sequence_length": 2048,
        "task_batch_size": 8,
    },
    "trainable_parameters": 0,
    "extra_inference_parameters": 0,
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "checkpoint_storage_root": external_root or None,
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >"$RESULT_ROOT/gpu_before.csv"

python "$SCRIPT_DIR/screen_counterfactual_blocks.py" \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" --teacher "$TEACHER" \
  --output "$SCREEN_JSON" --seqlen 2048 --screen-segments 8 --segment-offset 0 \
  --min-nll-improvement 1e-5 --max-margin-violation-regression 0 \
  --max-confident-flip-increase 0 --temperature 0.65 --margin-cap 4.0 \
  --fragile-threshold 1.0 --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/screen.log"

for direction in conditional_forward conditional_reverse; do
  python "$SCRIPT_DIR/select_counterfactual_blocks.py" \
    --anchor "$ANCHOR" --candidate "$CANDIDATE" --teacher "$TEACHER" \
    --output-dir "$RESULT_ROOT/$direction" \
    --selection-output "$RESULT_ROOT/${direction}_certification.json" \
    --candidate-blocks-file "$SCREEN_JSON" \
    --seqlen 2048 --selection-segment-offset 8 --selection-segments 24 \
    --min-nll-improvement 1e-5 --max-margin-violation-regression 0 \
    --max-confident-flip-increase 0 --temperature 0.65 --margin-cap 4.0 \
    --fragile-threshold 1.0 --selection-mode "$direction" \
    --device cuda:0 --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/${direction}_certification.log"
done

SELECTED_DIR=$(python - "$FORWARD_JSON" "$REVERSE_JSON" "$SCREEN_JSON" "$CHOICE_JSON" <<'PY'
import json
import sys
from pathlib import Path

forward_path, reverse_path, screen_path, choice_path = map(Path, sys.argv[1:])
forward = json.loads(forward_path.read_text(encoding="utf-8"))
reverse = json.loads(reverse_path.read_text(encoding="utf-8"))
screen = json.loads(screen_path.read_text(encoding="utf-8"))
direction, selected = min(
    [("conditional_forward", forward), ("conditional_reverse", reverse)],
    key=lambda item: item[1]["final_nll"],
)
selected_dir = choice_path.parent / direction
payload = {
    "selection_rule": "disjoint screen followed by strict certification NLL choice",
    "test_metrics_used": False,
    "screened_blocks": screen["screened_blocks"],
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
  --model "$SELECTED_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$SELECTED_DIR" --model-key "${MODEL_TAG}_w3_screen_certified_composition" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 8 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT/run_protocol.json" <<'PY'
import json
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["completed_at_unix"] = time.time()
payload["completed"] = True
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
