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
RESULT_ROOT="$SCRIPT_DIR/results/qwen3_14b_w3_tessera_anchor_autoround_screen_20260829"
SCREEN_JSON="$RESULT_ROOT/independent_screen.json"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in "$TEACHER/config.json" "$ANCHOR/config.json" "$CANDIDATE/config.json"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python - "$RESULT_ROOT/run_protocol.json" "$TEACHER" "$ANCHOR" "$CANDIDATE" "$GPU_ID" <<'PY'
import json
import sys
from pathlib import Path

output, teacher, anchor, candidate, gpu = sys.argv[1:]
payload = {
    "purpose": "independent strong-anchor block screening before legal same-format composition",
    "teacher": teacher,
    "anchor": anchor,
    "candidate": candidate,
    "anchor_format": "native asymmetric W3A16/G128 packed TesseraQ projection",
    "candidate_format": "symmetric W3A16/G128 packed AutoRound",
    "screening_only": True,
    "mixed_checkpoint_saved": False,
    "screen_split": "wikitext-2-raw-v1:validation",
    "screen_segments": 8,
    "segment_offset": 0,
    "seqlen": 2048,
    "gates": {
        "min_nll_improvement": 1e-5,
        "max_margin_violation_regression": 0.0,
        "max_confident_flip_increase": 0,
    },
    "physical_gpu": gpu,
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/screen_counterfactual_blocks.py" \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" --teacher "$TEACHER" \
  --output "$SCREEN_JSON" --seqlen 2048 --screen-segments 8 --segment-offset 0 \
  --min-nll-improvement 1e-5 \
  --max-margin-violation-regression 0.0 --max-confident-flip-increase 0 \
  --temperature 0.65 --margin-cap 4.0 --fragile-threshold 1.0 \
  --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/screen.log"

echo "completed: $RESULT_ROOT"
