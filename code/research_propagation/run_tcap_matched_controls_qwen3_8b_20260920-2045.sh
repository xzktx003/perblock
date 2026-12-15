#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_matched_controls_qwen3_8b_20260920-2045"
PILOT_DIR="$RUN_DIR/pilot"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE="/data01/datasets/Qwen3-8B"
CONTROL_PROBE="$PROJECT_ROOT/code/research_propagation/results/rauba_safe_reachable_cone_gate0_qwen3_8b_20260920-1803/probe.json"
TCAP_PROBE="$PROJECT_ROOT/code/research_propagation/results/tcap_suffix_counterfactual_gate0_qwen3_8b_20260920-1855/probe.json"
LOG_FILE="$RUN_DIR/console.log"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

EXPECTED_CONTROL_SHA="9b0df67c3cfa6f6b8a66ff6e7dd51d92755d731220e859fafa7ffd7fe63beccd"
EXPECTED_TCAP_SHA="700cdb5f6d695f2be278b2b6b78d5a132697b584a6776dd4b1e29d590e5c5c6e"
[[ "$(sha256sum "$CONTROL_PROBE" | awk '{print $1}')" == "$EXPECTED_CONTROL_SHA" ]]
[[ "$(sha256sum "$TCAP_PROBE" | awk '{print $1}')" == "$EXPECTED_TCAP_SHA" ]]
[[ ! -e "$PILOT_DIR/riub/candidate" && ! -e "$PILOT_DIR/local_error/candidate" && ! -e "$PILOT_DIR/v37/candidate" ]]
[[ ! -e "$PILOT_DIR/selection" ]]

python - "$CONTROL_PROBE" "$TCAP_PROBE" "$PILOT_DIR/manifest.json" <<'PY'
import json
import sys

control = json.load(open(sys.argv[1]))
tcap = json.load(open(sys.argv[2]))
frozen = json.load(open(sys.argv[3]))
assert control["source"] == frozen["source"] and control["anchor"] == frozen["anchor"]
assert tcap["source"] == frozen["source"] and tcap["anchor"] == frozen["anchor"]
assert control["source_context_input_hashes"] == [r["source_input_sha256"] for r in tcap["records"]]
assert control["task_context_input_hashes"] == [r["task_input_sha256"] for r in tcap["records"]]
expected = {
    "riub": sorted(control["summary"], key=lambda x: x["repair_upper_bound_mean"], reverse=True)[:4],
    "local_error": sorted(control["summary"], key=lambda x: (x["local_error_mse"], x["block"]))[:4],
    "v37": sorted(control["summary"], key=lambda x: x["v37_acquisition_score"], reverse=True)[:4],
}
for lane, rows in expected.items():
    blocks = [int(row["block"]) for row in rows]
    assert blocks == frozen["lanes"][lane], (lane, blocks, frozen["lanes"][lane])
print("selection_manifest_verified=" + json.dumps(frozen["lanes"], sort_keys=True))
print("all_four_source_and_task_input_hashes_match_tcap=true")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=three budget-matched acquisition controls"
echo "physical_gpu=0; concurrent_gpu_experiments=1; 3 lanes sequential; each 4 blocks x 50 steps"
echo "control_probe_sha256=$EXPECTED_CONTROL_SHA; tcap_probe_sha256=$EXPECTED_TCAP_SHA"

train_lane() {
  local lane="$1"
  local blocks="$2"
  python -u code/research_propagation/quantize_consumer_projected.py \
    --model "$SOURCE" \
    --output-dir "$PILOT_DIR/$lane/candidate" \
    --candidate-blocks "$blocks" \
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
    --experiment-name "tcap_control_${lane}_qwen3_8b"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" \
    --candidate "$PILOT_DIR/$lane/candidate" \
    --selection "$PILOT_DIR/$lane/selection.json" \
    --output-dir "$PILOT_DIR/$lane/combined" \
    --manifest "$PILOT_DIR/$lane/combination_manifest.json"
}

train_lane riub 6,16,5,4
train_lane local_error 2,1,3,0
train_lane v37 35,9,10,19

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$PILOT_DIR/selection"

for lane in riub local_error v37; do
  SELECTION="$PILOT_DIR/selection/${lane}_selection.json"
  ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["accepted_blocks"])))' "$SELECTION")"
  if [[ -z "$ACCEPTED_BLOCKS" ]]; then
    echo "lane=$lane quality_evaluation=skipped; reason=CIRS accepted no block; final behavior remains exact AutoRound anchor"
    continue
  fi

  FINAL_DIR="$RUN_DIR/final/$lane"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" \
    --candidate "$PILOT_DIR/$lane/combined" \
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
    --model-key "tcap_control_${lane}_qwen3_8b" \
    --output "$FINAL_DIR/six_tasks_full.json" \
    --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 \
    --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" \
    --packed-model "$FINAL_MODEL" \
    --method "TCAP-control-${lane}-W3" \
    --bits 3 \
    --group-size 128 \
    --scale-bits 16 \
    --zero-bits 3 \
    --output "$FINAL_DIR/effective_bitwidth.json"
done

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
