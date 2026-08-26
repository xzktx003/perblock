#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG GPU_ID SEED [RUN_ID]" >&2
  exit 2
fi

MODEL_PATH=$1
MODEL_TAG=$2
GPU_ID=$3
SEED=$4
RUN_ID=${5:-$(date +%Y%m%d-%H%M%S)}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_s${SEED}_cross_arch_${RUN_ID}"
CANDIDATE_DIR="$RESULT_ROOT/loq_qdq_weight_d010"
BASELINE_DIR="$RESULT_ROOT/autoround_mse_equal_alg_ext"
SELECTION_FILE="$RESULT_ROOT/validation_selection.json"
mkdir -p "$RESULT_ROOT"

cat >"$RESULT_ROOT/run_protocol.json" <<EOF
{
  "purpose": "cross_architecture_w3_equal_budget_validation",
  "model": "$MODEL_PATH",
  "seed": $SEED,
  "bits": 3,
  "group_size": 128,
  "dataset": "NeelNanda/pile-10k",
  "nsamples": 16,
  "seqlen": 512,
  "iters": 30,
  "batch_size": 2,
  "alg_ext_for_both_arms": true,
  "selection_split": "wikitext-2-raw-v1:validation",
  "test_policy": "evaluate both arms on test only if the candidate passes all validation non-regression gates"
}
EOF

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"

COMMON_ARGS=(
  --model "$MODEL_PATH"
  --dataset NeelNanda/pile-10k
  --bits 3
  --group-size 128
  --seqlen 512
  --nsamples 16
  --iters 30
  --batch-size 2
  --device-map 0
  --seed "$SEED"
  --force-llm-mode
  --deterministic
  --enable-alg-ext
)

python "$SCRIPT_DIR/quantize_consumer_projected.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "$CANDIDATE_DIR" \
  --mode loq \
  --qdq-displacement-budget 0.10 \
  --qdq-metric weight \
  --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 \
  2>&1 | tee "$RESULT_ROOT/candidate_quantize.log"

python "$SCRIPT_DIR/quantize_consumer_projected.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "$BASELINE_DIR" \
  --mode mse \
  2>&1 | tee "$RESULT_ROOT/baseline_quantize.log"

for MODEL_DIR in "$CANDIDATE_DIR" "$BASELINE_DIR"; do
  python "$SCRIPT_DIR/evaluate_ppl.py" \
    --model "$MODEL_DIR" \
    --output "$MODEL_DIR/ppl_wikitext2_validation_2048.json" \
    --split validation \
    --seqlen 2048 \
    --device cuda:0 \
    --dtype bfloat16
  python "$SCRIPT_DIR/evaluate_teacher_alignment.py" \
    --teacher "$MODEL_PATH" \
    --student "$MODEL_DIR" \
    --output "$MODEL_DIR/teacher_alignment_validation_16x2048.json" \
    --split validation \
    --seqlen 2048 \
    --max-samples 16 \
    --temperature 0.65 \
    --margin-cap 4.0 \
    --fragile-threshold 1.0 \
    --device cuda:0 \
    --dtype bfloat16
done

python "$SCRIPT_DIR/safe_select_quantized_model.py" \
  --anchor "$BASELINE_DIR" \
  --candidate "$CANDIDATE_DIR" \
  --output "$SELECTION_FILE"

SELECTED_KIND=$(python - "$SELECTION_FILE" <<'PY'
import json
import sys
from pathlib import Path

print(json.loads(Path(sys.argv[1]).read_text())["selected"]["kind"])
PY
)

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$BASELINE_DIR" \
  --output "$BASELINE_DIR/ppl_wikitext2_test_2048.json" \
  --split test \
  --seqlen 2048 \
  --device cuda:0 \
  --dtype bfloat16

if [[ "$SELECTED_KIND" == "candidate" ]]; then
  python "$SCRIPT_DIR/evaluate_ppl.py" \
    --model "$CANDIDATE_DIR" \
    --output "$CANDIDATE_DIR/ppl_wikitext2_test_2048.json" \
    --split test \
    --seqlen 2048 \
    --device cuda:0 \
    --dtype bfloat16
else
  echo "Candidate rejected on validation; candidate test evaluation skipped."
fi

echo "Cross-architecture W3 validation: $RESULT_ROOT"
