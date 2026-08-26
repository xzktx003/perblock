#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 7 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG GPU_ID SEED BASELINE_DIR [RUN_ID] [QDQ_BUDGET]" >&2
  exit 2
fi

MODEL_PATH=$1
MODEL_TAG=$2
GPU_ID=$3
SEED=$4
BASELINE_DIR=$5
RUN_ID=${6:-$(date +%Y%m%d-%H%M%S)}
QDQ_BUDGET=${7:-0.10}
if [[ ! "$QDQ_BUDGET" =~ ^0\.[0-9]+$|^1\.0+$ ]] || [[ "$QDQ_BUDGET" =~ ^0\.0+$ ]]; then
  echo "QDQ_BUDGET must be in (0, 1], got: $QDQ_BUDGET" >&2
  exit 2
fi
QDQ_BUDGET_TAG=${QDQ_BUDGET//./p}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w4_s${SEED}_standard_no_alg_ext_${RUN_ID}"
CANDIDATE_DIR="$RESULT_ROOT/loq_qdq_weight_d${QDQ_BUDGET_TAG}"
BASELINE_PPL_FILE="$BASELINE_DIR/ppl_wikitext2_validation_2048.json"

if [[ ! -f "$BASELINE_PPL_FILE" ]]; then
  echo "missing baseline PPL artifact: $BASELINE_PPL_FILE" >&2
  exit 2
fi
mkdir -p "$RESULT_ROOT"

cat >"$RESULT_ROOT/run_protocol.json" <<EOF
{
  "model": "$MODEL_PATH",
  "model_tag": "$MODEL_TAG",
  "gpu_id": $GPU_ID,
  "seed": $SEED,
  "bits": 4,
  "group_size": 128,
  "recipe": "repository_w4_standard",
  "dataset": "NeelNanda/pile-10k",
  "nsamples": 128,
  "seqlen": 512,
  "iters": 200,
  "batch_size": 8,
  "candidate_alg_ext": false,
  "qdq_displacement_budget": $QDQ_BUDGET,
  "baseline_dir": "$BASELINE_DIR",
  "selection_dataset": "wikitext-2-raw-v1:validation",
  "ppl_seqlen": 2048
}
EOF

export PYTHONPATH="$REPO_ROOT/code"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

python "$SCRIPT_DIR/quantize_consumer_projected.py" \
  --model "$MODEL_PATH" \
  --dataset NeelNanda/pile-10k \
  --bits 4 \
  --group-size 128 \
  --seqlen 512 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --seed "$SEED" \
  --force-llm-mode \
  --deterministic \
  --output-dir "$CANDIDATE_DIR" \
  --mode loq \
  --qdq-displacement-budget "$QDQ_BUDGET" \
  --qdq-metric weight \
  --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 \
  2>&1 | tee "$RESULT_ROOT/loq_qdq_weight_d${QDQ_BUDGET_TAG}.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$CANDIDATE_DIR" \
  --output "$CANDIDATE_DIR/ppl_wikitext2_validation_2048.json" \
  --split validation \
  --seqlen 2048 \
  --device cuda:0 \
  --dtype bfloat16

python - "$RESULT_ROOT" "$BASELINE_PPL_FILE" "$CANDIDATE_DIR/ppl_wikitext2_validation_2048.json" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])

def read_ppl(path: str) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(payload.get("perplexity", payload.get("ppl")))

baseline = read_ppl(sys.argv[2])
candidate = read_ppl(sys.argv[3])
accepted = candidate <= baseline
summary = {
    "baseline_ppl": baseline,
    "candidate_ppl": candidate,
    "absolute_delta_candidate_minus_baseline": candidate - baseline,
    "relative_delta_percent": (candidate / baseline - 1.0) * 100.0,
    "ppl_gate_passed": accepted,
    "selection_decision": "accept_candidate" if accepted else "reject_candidate",
    "selected_model_dir": str(Path(sys.argv[3]).parent if accepted else Path(sys.argv[2]).parent),
    "selection_metric": "wikitext-2-raw-v1:validation_ppl_seqlen2048",
}
(root / "ppl_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "W4 recipe-compatible QDQ ablation: $RESULT_ROOT"
