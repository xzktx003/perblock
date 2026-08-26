#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG GPU_ID SEED LAMBDA_MARGIN [RUN_ID]" >&2
  exit 2
fi

MODEL_PATH=$1
MODEL_TAG=$2
GPU_ID=$3
SEED=$4
LAMBDA_MARGIN=$5
RUN_ID=${6:-$(date +%Y%m%d-%H%M%S)}
if [[ ! "$LAMBDA_MARGIN" =~ ^0\.[0-9]+$ ]] || [[ "$LAMBDA_MARGIN" =~ ^0\.0+$ ]]; then
  echo "LAMBDA_MARGIN must be positive and below one, got: $LAMBDA_MARGIN" >&2
  exit 2
fi
LAMBDA_TAG=${LAMBDA_MARGIN//./p}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w4_s${SEED}_margin_l${LAMBDA_TAG}_${RUN_ID}"
CANDIDATE_DIR="$RESULT_ROOT/loq_margin_qdq_weight_d010"
mkdir -p "$RESULT_ROOT"

cat >"$RESULT_ROOT/run_protocol.json" <<EOF
{
  "model": "$MODEL_PATH",
  "model_tag": "$MODEL_TAG",
  "gpu_id": $GPU_ID,
  "seed": $SEED,
  "bits": 4,
  "group_size": 128,
  "dataset": "NeelNanda/pile-10k",
  "nsamples": 128,
  "seqlen": 512,
  "iters": 200,
  "batch_size": 8,
  "alg_ext": false,
  "lambda_margin": $LAMBDA_MARGIN,
  "margin_cap": 4.0,
  "qdq_displacement_budget": 0.10,
  "selection_metrics": [
    "wikitext-2-raw-v1:validation_ppl_seqlen2048",
    "fp_teacher_top1_agreement_validation_16x2048"
  ]
}
EOF

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"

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
  --lambda-margin "$LAMBDA_MARGIN" \
  --margin-cap 4.0 \
  --qdq-displacement-budget 0.10 \
  --qdq-metric weight \
  --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 \
  2>&1 | tee "$RESULT_ROOT/quantize.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$CANDIDATE_DIR" \
  --output "$CANDIDATE_DIR/ppl_wikitext2_validation_2048.json" \
  --split validation \
  --seqlen 2048 \
  --device cuda:0 \
  --dtype bfloat16

python "$SCRIPT_DIR/evaluate_teacher_alignment.py" \
  --teacher "$MODEL_PATH" \
  --student "$CANDIDATE_DIR" \
  --output "$CANDIDATE_DIR/teacher_alignment_validation_16x2048.json" \
  --split validation \
  --seqlen 2048 \
  --max-samples 16 \
  --temperature 0.65 \
  --margin-cap 4.0 \
  --fragile-threshold 1.0 \
  --device cuda:0 \
  --dtype bfloat16

echo "W4 margin-QDQ validation screen: $RESULT_ROOT"
