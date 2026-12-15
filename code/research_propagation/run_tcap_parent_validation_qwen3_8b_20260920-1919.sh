#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_parent_validation_qwen3_8b_20260920-1919"
PILOT_DIR="$RUN_DIR/pilot"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE="/data01/datasets/Qwen3-8B"
PROBE="$PROJECT_ROOT/code/research_propagation/results/tcap_suffix_counterfactual_gate0_qwen3_8b_20260920-1855/probe.json"
LOG_FILE="$RUN_DIR/console.log"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

EXPECTED_PROBE_SHA="700cdb5f6d695f2be278b2b6b78d5a132697b584a6776dd4b1e29d590e5c5c6e"
ACTUAL_PROBE_SHA="$(sha256sum "$PROBE" | awk '{print $1}')"
[[ "$ACTUAL_PROBE_SHA" == "$EXPECTED_PROBE_SHA" ]]
[[ ! -e "$PILOT_DIR/qrca/candidate" ]]
[[ ! -e "$RUN_DIR/pilot/selection" ]]

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=TCAP frozen top-4 RAUBA parent validation"
echo "physical_gpu=0; concurrent_gpu_experiments=1; blocks=8,29,33,34; steps_per_block=50"
echo "probe_sha256=$ACTUAL_PROBE_SHA"

python -u code/research_propagation/quantize_consumer_projected.py \
  --model "$SOURCE" \
  --output-dir "$PILOT_DIR/qrca/candidate" \
  --candidate-blocks 8,29,33,34 \
  --mode loq \
  --dataset NeelNanda/pile-10k \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --nsamples 32 \
  --iters 50 \
  --batch-size 4 \
  --device-map 0 \
  --seed 42 \
  --last-block model.layers.35 \
  --middle-lr 0.02 \
  --last-lr 0.01 \
  --optimizer signsgd \
  --enable-alg-ext \
  --huber-delta 1.0 \
  --temperature 0.65 \
  --lambda-fwd-kl 0.1 \
  --anchor-strength 0.05 \
  --qdq-displacement-budget 0.1 \
  --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 \
  --lr-scheduler cosine \
  --eta-min-ratio 0.05 \
  --force-llm-mode \
  --export-format auto_gptq \
  --deterministic \
  --experiment-name tcap_frozen_top4_qwen3_8b

python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" \
  --candidate "$PILOT_DIR/qrca/candidate" \
  --selection "$PILOT_DIR/qrca/selection.json" \
  --output-dir "$PILOT_DIR/qrca/combined" \
  --manifest "$PILOT_DIR/qrca/combination_manifest.json"

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$PILOT_DIR/selection"

SELECTION="$PILOT_DIR/selection/qrca_selection.json"
ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["accepted_blocks"])))' "$SELECTION")"
if [[ -z "$ACCEPTED_BLOCKS" ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no block; final behavior remains exact AutoRound anchor"
  date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
  exit 0
fi

FINAL_DIR="$RUN_DIR/final"
FINAL_MODEL="$FINAL_DIR/model"
mkdir -p "$FINAL_DIR"
python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" \
  --candidate "$PILOT_DIR/qrca/combined" \
  --selection "$SELECTION" \
  --output-dir "$FINAL_MODEL" \
  --manifest "$FINAL_DIR/composition_manifest.json"

python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 \
  --split test \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/c4_ppl_128x2048.json" \
  --dataset c4 \
  --c4-arrow /data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow \
  --split validation \
  --max-samples 128 \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_six_tasks \
  --model "$FINAL_MODEL" \
  --model-key tcap_qwen3_8b \
  --output "$FINAL_DIR/six_tasks_full.json" \
  --samples-dir "$FINAL_DIR/samples" \
  --batch-size 8 \
  --dtype bfloat16

python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$FINAL_MODEL" \
  --method TCAP-frozen-top4-W3 \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --output "$FINAL_DIR/effective_bitwidth.json"

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
