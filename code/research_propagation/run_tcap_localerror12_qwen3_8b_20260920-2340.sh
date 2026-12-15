#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_localerror12_qwen3_8b_20260920-2340"
PILOT_DIR="$RUN_DIR/pilot"
MANIFEST="$RUN_DIR/manifest.json"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE="/data01/datasets/Qwen3-8B"
CONTROL_PROBE="$PROJECT_ROOT/code/research_propagation/results/rauba_safe_reachable_cone_gate0_qwen3_8b_20260920-1803/probe.json"
TCAP_PROBE="$PROJECT_ROOT/code/research_propagation/results/tcap_suffix_counterfactual_gate0_qwen3_8b_20260920-1855/probe.json"
EXPECTED_BLOCKS="2,1,3,0,4,5,7,8,9,11,13,15"
LOG_FILE="$RUN_DIR/console.log"

mkdir -p "$RUN_DIR"
[[ ! -s "$LOG_FILE" && ! -e "$PILOT_DIR" && ! -e "$RUN_DIR/final" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

EXPECTED_CONTROL_SHA="9b0df67c3cfa6f6b8a66ff6e7dd51d92755d731220e859fafa7ffd7fe63beccd"
EXPECTED_TCAP_SHA="700cdb5f6d695f2be278b2b6b78d5a132697b584a6776dd4b1e29d590e5c5c6e"
[[ "$(sha256sum "$CONTROL_PROBE" | awk '{print $1}')" == "$EXPECTED_CONTROL_SHA" ]]
[[ "$(sha256sum "$TCAP_PROBE" | awk '{print $1}')" == "$EXPECTED_TCAP_SHA" ]]

python - "$CONTROL_PROBE" "$TCAP_PROBE" "$MANIFEST" "$PILOT_DIR" "$ANCHOR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

control = json.load(open(sys.argv[1]))
tcap = json.load(open(sys.argv[2]))
frozen = json.load(open(sys.argv[3]))
pilot_dir = Path(sys.argv[4])
anchor = sys.argv[5]
expected = [2, 1, 3, 0, 4, 5, 7, 8, 9, 11, 13, 15]
assert frozen["selected_blocks"] == expected
assert control["source"] == tcap["source"] == frozen["source"]
assert control["anchor"] == tcap["anchor"] == anchor == frozen["anchor"]
assert control["source_context_input_hashes"] == [row["source_input_sha256"] for row in tcap["records"]]
assert control["task_context_input_hashes"] == [row["task_input_sha256"] for row in tcap["records"]]
ranked = sorted(control["summary"], key=lambda row: (row["local_error_mse"], int(row["block"])))[:12]
blocks = [int(row["block"]) for row in ranked]
assert blocks == expected, (blocks, expected)
probe_sha = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
tcap_sha = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
pilot_dir.mkdir(parents=True)
(pilot_dir / "local_error").mkdir()
pilot = {
    "source": frozen["source"], "anchor": frozen["anchor"],
    "method": "full-stage-cost-matched local-error top-12 control",
    "control_score_probe": str(Path(sys.argv[1]).resolve()), "control_score_probe_sha256": probe_sha,
    "tcap_probe": str(Path(sys.argv[2]).resolve()), "tcap_probe_sha256": tcap_sha,
    "same_source_and_task_calibration_segments": True, "selection_frozen_before_control_training": True,
    "candidate_budget": 12, "parent_training_steps_per_block": 50,
    "lanes": {"local_error": expected},
    "selection_rules": {"local_error": "top-12 local_error_mse ascending, ties by block index ascending"},
    "shared_input_hashes": {"source_segments": control["source_context_input_hashes"], "task_segments": control["task_context_input_hashes"]},
    "training_config": {"dataset": "NeelNanda/pile-10k", "seqlen": 2048, "nsamples": 32, "batch_size": 4, "iters": 50,
        "bits": 3, "group_size": 128, "mode": "loq", "optimizer": "signsgd", "seed": 42,
        "qdq_displacement_budget": 0.1, "export_format": "auto_gptq"},
    "cirs": {"dataset": "wikitext-2-raw-v1:validation", "screen_segments": 8, "heldout_segments": 24,
        "heldout_is_empirical_not_a_formal_certificate": True}}
(pilot_dir / "manifest.json").write_text(json.dumps(pilot, indent=2) + "\n")
selection = {"anchor": anchor, "candidate": str((pilot_dir / "local_error" / "candidate").resolve()),
    "accepted_blocks": expected, "frozen_before_control_training": True, "source_probe_sha256": probe_sha,
    "selection_basis": "candidate-generation set only; top-12 local-error_mse ascending; not CIRS approved"}
(pilot_dir / "local_error" / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
print("frozen_local_error_top12=" + json.dumps(blocks))
print("same_source_anchor_and_all_eight_calibration_segment_hashes=true")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=full-stage-cost-matched local-error top-12 against TCAP"
echo "physical_gpu=0; concurrent_gpu_experiments=1; 12 blocks x 50 steps"

python -u code/research_propagation/quantize_consumer_projected.py \
  --model "$SOURCE" --output-dir "$PILOT_DIR/local_error/candidate" \
  --candidate-blocks "$EXPECTED_BLOCKS" --mode loq --dataset NeelNanda/pile-10k \
  --bits 3 --group-size 128 --seqlen 2048 --nsamples 32 --iters 50 --batch-size 4 \
  --device-map 0 --seed 42 --last-block model.layers.35 --middle-lr 0.02 --last-lr 0.01 \
  --optimizer signsgd --enable-alg-ext --huber-delta 1.0 --temperature 0.65 \
  --lambda-fwd-kl 0.1 --anchor-strength 0.05 --qdq-displacement-budget 0.1 \
  --qdq-samples-per-layer 4096 --qdq-grid-steps 16 --lr-scheduler cosine --eta-min-ratio 0.05 \
  --force-llm-mode --export-format auto_gptq --deterministic \
  --experiment-name tcap_control_local_error_top12_qwen3_8b

python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" --candidate "$PILOT_DIR/local_error/candidate" \
  --selection "$PILOT_DIR/local_error/selection.json" \
  --output-dir "$PILOT_DIR/local_error/combined" \
  --manifest "$PILOT_DIR/local_error/combination_manifest.json"

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" --output-dir "$PILOT_DIR/selection"
SELECTION="$PILOT_DIR/selection/local_error_selection.json"
ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["accepted_blocks"])))' "$SELECTION")"
if [[ -z "$ACCEPTED_BLOCKS" ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no block; final behavior remains exact AutoRound anchor"
else
  FINAL_DIR="$RUN_DIR/final/local_error"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$PILOT_DIR/local_error/combined" --selection "$SELECTION" \
    --output-dir "$FINAL_MODEL" --manifest "$FINAL_DIR/composition_manifest.json"
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
    --dataset c4 \
    --c4-arrow /data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow \
    --split validation --max-samples 128 --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_six_tasks \
    --model "$FINAL_MODEL" --model-key tcap_control_local_error_top12_qwen3_8b \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method TCAP-control-local-error-top12-W3 --bits 3 --group-size 128 \
    --scale-bits 16 --zero-bits 3 --output "$FINAL_DIR/effective_bitwidth.json"
fi

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
