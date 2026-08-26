#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 6 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG GPU_ID SEED [BITS] [RUN_ID]" >&2
  exit 2
fi

MODEL_PATH=$1
MODEL_TAG=$2
GPU_ID=$3
SEED=$4
BITS=${5:-3}
RUN_ID=${6:-$(date +%Y%m%d-%H%M%S)}

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RESULT_ROOT="$REPO_ROOT/code/research_propagation/results/${MODEL_TAG}_w${BITS}_s${SEED}_${RUN_ID}"
CANDIDATE_DIR="$RESULT_ROOT/loq_qdq_weight_d010"
BASELINE_DIR="$RESULT_ROOT/autoround_mse_standard"

COMMON_ARGS=(
  --model "$MODEL_PATH"
  --dataset NeelNanda/pile-10k
  --bits "$BITS"
  --group-size 128
  --seqlen 512
  --nsamples 16
  --iters 30
  --batch-size 2
  --device-map 0
  --seed "$SEED"
  --force-llm-mode
)

PYTHONPATH="$REPO_ROOT/code" CUDA_VISIBLE_DEVICES="$GPU_ID" python \
  "$REPO_ROOT/code/research_propagation/quantize_consumer_projected.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "$CANDIDATE_DIR" \
  --mode loq \
  --enable-alg-ext \
  --qdq-displacement-budget 0.10 \
  --qdq-metric weight \
  --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16

PYTHONPATH="$REPO_ROOT/code" CUDA_VISIBLE_DEVICES="$GPU_ID" python \
  "$REPO_ROOT/code/research_propagation/quantize_consumer_projected.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "$BASELINE_DIR" \
  --mode mse

for MODEL_DIR in "$CANDIDATE_DIR" "$BASELINE_DIR"; do
  PYTHONPATH="$REPO_ROOT/code" CUDA_VISIBLE_DEVICES="$GPU_ID" python \
    "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
    --model "$MODEL_DIR" \
    --output "$MODEL_DIR/ppl_wikitext2_2048.json" \
    --seqlen 2048 \
    --device cuda:0 \
    --dtype bfloat16
done

echo "paired results: $RESULT_ROOT"
