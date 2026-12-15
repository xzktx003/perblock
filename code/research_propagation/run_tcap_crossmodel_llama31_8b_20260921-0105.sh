#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_crossmodel_llama31_8b_20260921-0105"
PILOT_DIR="$RUN_DIR/pilot"
SOURCE="/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
LOG_FILE="$RUN_DIR/console.log"

mkdir -p "$RUN_DIR"
[[ ! -s "$LOG_FILE" && ! -e "$PILOT_DIR" && ! -e "$RUN_DIR/final" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
GPU0_USED_MIB="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' '$1 == 0 {gsub(/ MiB/, "", $2); print $2}')"
[[ -n "$GPU0_USED_MIB" && "$GPU0_USED_MIB" -le 4096 ]]
python - "$SOURCE" "$ANCHOR" <<'PY'
import json, sys
source = json.load(open(sys.argv[1] + "/config.json"))
anchor = json.load(open(sys.argv[2] + "/config.json"))
assert source["model_type"] == anchor["model_type"] == "llama"
assert source["num_hidden_layers"] == anchor["num_hidden_layers"] == 32
print("model_preflight=llama; depth=32; last_block=model.layers.31")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=TCAP cross-architecture confirmation with exact-parent-budget local-error control"
echo "physical_gpu=0; concurrent_gpu_experiments=1; gpu0_prelaunch_used_mib=$GPU0_USED_MIB"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"

python -u code/research_propagation/probe_lcg_reachable_descent_cone.py \
  --source "$SOURCE" --anchor "$ANCHOR" \
  --output "$RUN_DIR/local_error_diagnostic_probe" \
  --segments 4 --seqlen 2048 --selected-count 4 \
  --selection-method safe_cone --bits 3 --group-size 128

python -u code/research_propagation/probe_tcap_suffix_counterfactual.py \
  --source "$SOURCE" --anchor "$ANCHOR" \
  --output "$RUN_DIR/tcap_probe.json" \
  --segments 4 --seqlen 2048 --bits 3 --group-size 128 --k 4

python - "$RUN_DIR/local_error_diagnostic_probe/probe.json" "$RUN_DIR/tcap_probe.json" "$PILOT_DIR/manifest.json" "$PILOT_DIR" "$SOURCE" "$ANCHOR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

control_path, tcap_path, manifest_path, pilot_dir = map(Path, sys.argv[1:5])
source, anchor = sys.argv[5:7]
control = json.loads(control_path.read_text())
tcap = json.loads(tcap_path.read_text())
assert control["source"] == tcap["source"] == str(Path(source).resolve())
assert control["anchor"] == tcap["anchor"] == str(Path(anchor).resolve())
assert control["configuration"]["selection_method"] == "safe_cone"
assert control["configuration"]["segments"] == 4
assert control["configuration"]["seqlen"] == 2048
assert control["configuration"]["bits"] == 3
assert control["configuration"]["group_size"] == 128
assert control["configuration"]["parent_training_steps_executed"] == 0
assert control["audit"]["optimizer_updates_executed"] == 0
assert control["audit"]["training_segments_only"] is True
assert len(control["summary"]) == 32
assert all("local_error_mse" in row for row in control["summary"])
assert control["source_context_input_hashes"] == [row["source_input_sha256"] for row in tcap["records"]]
assert control["task_context_input_hashes"] == [row["task_input_sha256"] for row in tcap["records"]]
assert control["audit"]["model_checkpoint_written"] is False
assert control["audit"]["validation_or_test_read"] is False
assert tcap["audit"]["model_checkpoint_written"] is False
assert tcap["audit"]["deployable_candidate_training_steps"] == 0
assert tcap["audit"]["w3_wrapped_source_blocks"] == 32
assert tcap["audit"]["anchor_suffix_replays"] == 128
assert tcap["configuration"]["segments"] == 4
assert tcap["configuration"]["seqlen"] == 2048
assert tcap["configuration"]["bits"] == 3
assert tcap["configuration"]["group_size"] == 128
assert tcap["validation_or_test_input"] is None

selected_tcap = [int(x) for x in tcap["selected_blocks"]]
assert len(selected_tcap) <= 4 and len(set(selected_tcap)) == len(selected_tcap)
k = len(selected_tcap)
ranked_local = sorted(control["summary"], key=lambda row: (float(row["local_error_mse"]), int(row["block"])))
selected_local = [int(row["block"]) for row in ranked_local[:k]]
assert len(selected_local) == k and len(set(selected_local)) == k

pilot_dir.mkdir(parents=True)
for lane in ("tcap", "local_error"):
    (pilot_dir / lane).mkdir()
manifest = {
    "source": str(Path(source).resolve()),
    "anchor": str(Path(anchor).resolve()),
    "method": "TCAP single-step suffix counterfactual block acquisition; exact-parent-budget local-error control",
    "control_probe": str(control_path.resolve()),
    "control_probe_sha256": hashlib.sha256(control_path.read_bytes()).hexdigest(),
    "tcap_probe": str(tcap_path.resolve()),
    "tcap_probe_sha256": hashlib.sha256(tcap_path.read_bytes()).hexdigest(),
    "same_source_and_task_calibration_segments": True,
    "selection_frozen_before_parent_training": True,
    "candidate_budget_per_lane": k,
    "parent_training_steps_per_block": 50,
    "lanes": {"tcap": selected_tcap, "local_error": selected_local},
    "selection_rules": {
        "tcap": "up to top-4 strict-positive mean counterfactual NLL gain minus one fold standard error; deterministic block-index tie-break",
        "local_error": "lowest local_error_mse, then block index; exact same K as frozen TCAP set",
    },
    "shared_input_hashes": {
        "source_segments": control["source_context_input_hashes"],
        "task_segments": control["task_context_input_hashes"],
    },
    "training_config": {
        "dataset": "NeelNanda/pile-10k", "seqlen": 2048, "nsamples": 32,
        "batch_size": 4, "iters": 50, "bits": 3, "group_size": 128,
        "mode": "loq", "optimizer": "signsgd", "seed": 42,
        "qdq_displacement_budget": 0.1, "export_format": "auto_gptq",
    },
    "cirs": {"dataset": "wikitext-2-raw-v1:validation", "screen_segments": 8,
             "heldout_segments": 24, "heldout_is_empirical_not_a_formal_certificate": True},
}
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
for lane, blocks in (("tcap", selected_tcap), ("local_error", selected_local)):
    selection = {
        "anchor": str(Path(anchor).resolve()),
        "candidate": str((pilot_dir / lane / "candidate").resolve()),
        "accepted_blocks": blocks,
        "frozen_before_control_training": True,
        "source_probe_sha256": manifest["tcap_probe_sha256"] if lane == "tcap" else manifest["control_probe_sha256"],
        "selection_basis": manifest["selection_rules"][lane],
    }
    (pilot_dir / lane / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
print("frozen_candidate_budget_per_lane=" + str(k))
print("frozen_tcap_blocks=" + json.dumps(selected_tcap))
print("frozen_local_error_blocks=" + json.dumps(selected_local))
print("identical_source_task_segment_hashes=true")
PY

cat "$PILOT_DIR/manifest.json"

train_lane() {
  local lane="$1"
  local blocks="$2"
  if [[ -z "$blocks" ]]; then
    echo "lane=$lane training_skipped; reason=TCAP strict-positive selection is empty"
    return
  fi
  python -u code/research_propagation/quantize_consumer_projected.py \
    --model "$SOURCE" --output-dir "$PILOT_DIR/$lane/candidate" \
    --candidate-blocks "$blocks" --mode loq --dataset NeelNanda/pile-10k \
    --bits 3 --group-size 128 --seqlen 2048 --nsamples 32 --iters 50 --batch-size 4 \
    --device-map 0 --seed 42 --last-block model.layers.31 --middle-lr 0.02 --last-lr 0.01 \
    --optimizer signsgd --enable-alg-ext --huber-delta 1.0 --temperature 0.65 \
    --lambda-fwd-kl 0.1 --anchor-strength 0.05 --qdq-displacement-budget 0.1 \
    --qdq-samples-per-layer 4096 --qdq-grid-steps 16 --lr-scheduler cosine --eta-min-ratio 0.05 \
    --force-llm-mode --export-format auto_gptq --deterministic \
    --experiment-name "tcap_crossmodel_llama31_8b_${lane}"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$PILOT_DIR/$lane/candidate" \
    --selection "$PILOT_DIR/$lane/selection.json" \
    --output-dir "$PILOT_DIR/$lane/combined" \
    --manifest "$PILOT_DIR/$lane/combination_manifest.json"
}

TCAP_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["lanes"]["tcap"])))' "$PILOT_DIR/manifest.json")"
LOCAL_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["lanes"]["local_error"])))' "$PILOT_DIR/manifest.json")"
train_lane tcap "$TCAP_BLOCKS"
train_lane local_error "$LOCAL_BLOCKS"

if [[ -n "$TCAP_BLOCKS" ]]; then
  python -u -m research_propagation.select_sparse_pilot --pilot "$PILOT_DIR" --output-dir "$PILOT_DIR/selection"
else
  mkdir -p "$PILOT_DIR/selection"
  for lane in tcap local_error; do
    python - "$PILOT_DIR/selection/${lane}_selection.json" <<'PY'
import json, sys
json.dump({"accepted_blocks": [], "reason": "TCAP strict-positive selector returned an empty set"}, open(sys.argv[1], "w"), indent=2)
print(file=open(sys.argv[1], "a"))
PY
  done
fi

mkdir -p "$RUN_DIR/anchor_audit"
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" --packed-model "$ANCHOR" \
  --method AutoRound-Llama31-8B-W3-packed-matched --bits 3 --group-size 128 \
  --scale-bits 16 --zero-bits 3 --output "$RUN_DIR/anchor_audit/effective_bitwidth.json"

for lane in tcap local_error; do
  SELECTION="$PILOT_DIR/selection/${lane}_selection.json"
  ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1])).get("accepted_blocks",[]))))' "$SELECTION")"
  if [[ -z "$ACCEPTED_BLOCKS" ]]; then
    echo "lane=$lane quality_evaluation=skipped; accepted set empty; deployment remains exact AutoRound anchor"
    continue
  fi
  FINAL_DIR="$RUN_DIR/final/$lane"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$PILOT_DIR/$lane/combined" --selection "$SELECTION" \
    --output-dir "$FINAL_MODEL" --manifest "$FINAL_DIR/composition_manifest.json"
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
    --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
    --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_six_tasks \
    --model "$FINAL_MODEL" --model-key "tcap_crossmodel_llama31_8b_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method "TCAP-crossmodel-${lane}-Llama31-8B-W3" --bits 3 --group-size 128 \
    --scale-bits 16 --zero-bits 3 --output "$FINAL_DIR/effective_bitwidth.json"
done

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
