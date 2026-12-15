#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="tcap_qwen3_14b_riub_v37_fourway_20260921-0811"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
BASE_RUN="$PROJECT_ROOT/code/research_propagation/results/tcap_finite_resolution_qwen3_14b_20260921-0508"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"

finish_audit() {
  local exit_code="$?"
  local finish_local
  trap - EXIT
  finish_local="$(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "exit_code=$exit_code"
  echo "finish_local=$finish_local"
  exit "$exit_code"
}

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse existing run directory: $RUN_DIR" >&2; exit 73; }
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/console.log") 2>&1
trap finish_audit EXIT

cd "$PROJECT_ROOT"
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
[[ -s "$BASE_RUN/tcap_probe.json" && -s "$BASE_RUN/local_error_diagnostic_probe/probe.json" ]]

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ -n "$GPU_BUS_ID" && -n "$GPU_USED_MIB" && -n "$GPU_UTIL_PCT" ]]
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]]
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]]
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=Qwen3-14B four-way exact-K1 acquisition comparison; two incremental parent trainings"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT; compute_pids=none"

python - "$SOURCE" "$ANCHOR" "$BASE_RUN" "$PILOT_DIR" "$RUN_DIR/anchor_baseline_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, anchor, base, pilot, out = map(Path, sys.argv[1:])
base_run = base
tcap_path = base_run / "tcap_probe.json"
control_path = base_run / "local_error_diagnostic_probe/probe.json"
old_manifest = json.loads((base_run / "pilot/manifest.json").read_text())
tcap = json.loads(tcap_path.read_text())
control = json.loads(control_path.read_text())
source = source.resolve()
anchor = anchor.resolve()
assert tcap["source"] == control["source"] == str(source)
assert tcap["anchor"] == control["anchor"] == str(anchor)
assert tcap["validation_or_test_input"] is None
assert control["validation_or_test_input"] is None
assert tcap["audit"]["deployable_candidate_training_steps"] == 0
assert control["audit"]["optimizer_updates_executed"] == 0
assert tcap["configuration"]["segments"] == control["configuration"]["segments"] == 4
assert tcap["configuration"]["seqlen"] == control["configuration"]["seqlen"] == 2048
assert tcap["configuration"]["bits"] == control["configuration"]["bits"] == 3
assert tcap["configuration"]["group_size"] == control["configuration"]["group_size"] == 128
assert control["configuration"]["parent_training_steps_executed"] == 0
source_hashes = control["source_context_input_hashes"]
task_hashes = control["task_context_input_hashes"]
assert source_hashes == [row["source_input_sha256"] for row in tcap["records"]]
assert task_hashes == [row["task_input_sha256"] for row in tcap["records"]]
assert len(source_hashes) == len(task_hashes) == 4
assert old_manifest["lanes"] == {"tcap": [36], "local_error": [2]}
assert sorted(control["summary"], key=lambda row: (-float(row["repair_upper_bound_mean"]), int(row["block"])))[0]["block"] == 19
assert sorted(control["summary"], key=lambda row: (-float(row["v37_acquisition_score"]), int(row["block"])))[0]["block"] == 39

pilot.mkdir(parents=True)
lane_blocks = {
    "tcap": [int(tcap["selected_blocks"][0])],
    "local_error": [int(old_manifest["lanes"]["local_error"][0])],
    "riub": [19],
    "v37": [39],
}
assert lane_blocks["tcap"] == [36]
rules = {
    "tcap": "top-1 strict-positive mean counterfactual NLL gain minus one-fold standard error; deterministic block-index tie-break",
    "local_error": "lowest local_error_mse, then block index; exact same K=1",
    "riub": "highest repair_upper_bound_mean, then block index; exact same K=1",
    "v37": "highest v37_acquisition_score, then block index; exact same K=1",
}
for lane, blocks in lane_blocks.items():
    (pilot / lane).mkdir()
    (pilot / lane / "selection.json").write_text(json.dumps({
        "anchor": str(anchor),
        "accepted_blocks": blocks,
        "selection_rule": rules[lane],
        "selection_frozen_before_incremental_riub_v37_training": True,
        "source_probe_sha256": hashlib.sha256((tcap_path if lane == "tcap" else control_path).read_bytes()).hexdigest(),
    }, indent=2, ensure_ascii=False) + "\n")

for lane in ("tcap", "local_error"):
    old_combined = base_run / "pilot" / lane / "combined"
    old_candidate = base_run / "pilot" / lane / "candidate"
    assert old_combined.is_dir() and old_candidate.is_dir()
    (pilot / lane / "combined").symlink_to(old_combined, target_is_directory=True)
    (pilot / lane / "candidate").symlink_to(old_candidate, target_is_directory=True)

manifest = {
    "source": str(source), "anchor": str(anchor),
    "method": "four-way exact-K1 acquisition comparison: suffix counterfactual, local error, RIUB, V37",
    "source_probe_paths": {"tcap": str(tcap_path.resolve()), "shared_control": str(control_path.resolve())},
    "source_probe_sha256": {"tcap": hashlib.sha256(tcap_path.read_bytes()).hexdigest(), "shared_control": hashlib.sha256(control_path.read_bytes()).hexdigest()},
    "same_source_and_task_calibration_segments": True,
    "shared_input_hashes": {"source_segments": source_hashes, "task_segments": task_hashes},
    "selection_frozen_before_incremental_parent_training": True,
    "candidate_budget_per_lane": 1,
    "maximum_parent_block_trainings_all_lanes": 4,
    "incremental_parent_block_trainings_this_run": 2,
    "parent_training_steps_per_new_block": 50,
    "lanes": lane_blocks,
    "selection_rules": rules,
    "reuse_provenance": {
        "tcap": str((base_run / "pilot/tcap/candidate").resolve()),
        "local_error": str((base_run / "pilot/local_error/candidate").resolve()),
    },
    "training_config": {
        "dataset": "NeelNanda/pile-10k", "seqlen": 2048, "nsamples": 32, "batch_size": 4,
        "iters": 50, "bits": 3, "group_size": 128, "mode": "loq", "optimizer": "signsgd",
        "seed": 42, "qdq_displacement_budget": 0.1, "export_format": "auto_gptq", "last_block": "model.layers.39",
    },
    "cirs": {
        "dataset": "wikitext-2-raw-v1:validation", "screen_segments": 8, "heldout_segments": 24,
        "gate_mode": "finite_resolution", "family_confidence_delta": 0.05,
        "allocation": "four lanes x two stages union-bound allocation inside select_sparse_pilot",
        "heldout_is_empirical_not_a_formal_certificate": True,
    },
}
(pilot / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

anchor_root = anchor.parent
metric_paths = [anchor_root / name for name in ("wikitext2_ppl_full.json", "c4_ppl_128x2048.json", "six_tasks_full.json", "effective_bitwidth.json")]
assert all(path.is_file() for path in metric_paths)
config = json.loads((source / "config.json").read_text())
qconfig = json.loads((anchor / "quantization_config.json").read_text())
assert config["model_type"] == "qwen3" and config["num_hidden_layers"] == 40
assert int(qconfig["bits"]) == 3 and int(qconfig["group_size"]) == 128
assert qconfig.get("packing_format") == "auto_round:auto_gptq"
provenance = {
    "source": str(source), "anchor": str(anchor), "model_type": "qwen3", "depth": 40,
    "quantization_format": {"bits": 3, "group_size": 128, "packing_format": qconfig["packing_format"]},
    "baseline_files_pre_gate_sha256_only": {str(path.relative_to(Path.cwd())): hashlib.sha256(path.read_bytes()).hexdigest() for path in metric_paths},
    "gate_before_test_metric_policy": "Hashes only before four-lane CIRS; metric JSON values are not read here.",
}
out.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
print("frozen_lanes=" + json.dumps(lane_blocks))
print("shared_train_input_hashes_match=true")
print("prior_candidate_reuse=tcap,local_error; incremental_training=riub,v37; new_block_steps=100")
PY

train_lane() {
  local lane="$1"
  local block="$2"
  python -u code/research_propagation/quantize_consumer_projected.py \
    --model "$SOURCE" --output-dir "$PILOT_DIR/$lane/candidate" \
    --candidate-blocks "$block" --mode loq --dataset NeelNanda/pile-10k \
    --bits 3 --group-size 128 --seqlen 2048 --nsamples 32 --iters 50 --batch-size 4 \
    --device-map 0 --seed 42 --last-block model.layers.39 --middle-lr 0.02 --last-lr 0.01 \
    --optimizer signsgd --enable-alg-ext --huber-delta 1.0 --temperature 0.65 \
    --lambda-fwd-kl 0.1 --anchor-strength 0.05 --qdq-displacement-budget 0.1 \
    --qdq-samples-per-layer 4096 --qdq-grid-steps 16 --lr-scheduler cosine --eta-min-ratio 0.05 \
    --force-llm-mode --export-format auto_gptq --deterministic \
    --experiment-name "tcap_qwen3_14b_fourway_${lane}"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$PILOT_DIR/$lane/candidate" \
    --selection "$PILOT_DIR/$lane/selection.json" \
    --output-dir "$PILOT_DIR/$lane/combined" \
    --manifest "$PILOT_DIR/$lane/combination_manifest.json"
}

train_lane riub 19
train_lane v37 39

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" --output-dir "$PILOT_DIR/selection_finite_resolution" \
  --gate-mode finite_resolution --confidence-delta 0.05

for lane in riub v37; do
  SELECTION="$PILOT_DIR/selection_finite_resolution/${lane}_selection.json"
  ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1])).get("accepted_blocks",[]))))' "$SELECTION")"
  if [[ -z "$ACCEPTED_BLOCKS" ]]; then
    echo "lane=$lane quality_evaluation=skipped; gate rejected; deployment remains exact AutoRound anchor"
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
    --model "$FINAL_MODEL" --model-key "tcap_qwen3_14b_fourway_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method "Qwen3-14B-W3-fourway-${lane}" --bits 3 --group-size 128 \
    --scale-bits 16 --zero-bits 0 --output "$FINAL_DIR/effective_bitwidth.json"
  python - "$ANCHOR_ROOT" "$FINAL_DIR" "$RUN_DIR/anchor_baseline_provenance.json" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

anchor_root, final_dir, provenance_path = map(Path, sys.argv[1:])
provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
anchor_paths = [anchor_root / name for name in (
    "wikitext2_ppl_full.json", "c4_ppl_128x2048.json", "six_tasks_full.json", "effective_bitwidth.json"
)]
final_paths = [final_dir / name for name in (
    "wikitext2_ppl_full.json", "c4_ppl_128x2048.json", "six_tasks_full.json", "effective_bitwidth.json"
)]
assert all(path.is_file() for path in anchor_paths + final_paths)
anchor_wiki, anchor_c4, anchor_six, anchor_bits = [json.loads(path.read_text()) for path in anchor_paths]
wiki, c4, six, bits = [json.loads(path.read_text()) for path in final_paths]
for payload in (anchor_wiki, wiki):
    assert payload["dataset"] == "wikitext-2-raw-v1:test"
    assert payload["seqlen"] == 2048 and payload["dtype"] == "bfloat16"
for payload in (anchor_c4, c4):
    assert payload["dataset"] == "allenai/c4:validation"
    assert payload["seqlen"] == 2048 and payload["dtype"] == "bfloat16" and payload["segments"] == 128
for payload in (anchor_six, six):
    assert payload["dtype"] == "bfloat16" and payload["batch_size"] == 8 and payload["complete"] is True
assert anchor_bits["assumptions"]["weight_bits"] == bits["assumptions"]["weight_bits"] == 3
assert anchor_bits["assumptions"]["group_size"] == bits["assumptions"]["group_size"] == 128
anchor_packed_bits = float(anchor_bits["packed_checkpoint"]["effective_average_bits"])
final_packed_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
bit_delta = final_packed_bits - anchor_packed_bits
assert abs(bit_delta) <= 0.05, f"not a close-bitwidth comparison: delta={bit_delta}"
anchor_values = {
    "wikitext2_ppl": float(anchor_wiki["perplexity"]),
    "c4_ppl_128x2048": float(anchor_c4["perplexity"]),
    "six_task_macro": float(anchor_six["macro_average_accuracy"]),
    "packed_effective_average_bits": anchor_packed_bits,
}
final_values = {
    "wikitext2_ppl": float(wiki["perplexity"]),
    "c4_ppl_128x2048": float(c4["perplexity"]),
    "six_task_macro": float(six["macro_average_accuracy"]),
    "packed_effective_average_bits": final_packed_bits,
}
assert all(math.isfinite(value) for value in (*anchor_values.values(), *final_values.values()))
comparison = {
    "anchor_baseline_reused_post_gate": anchor_values,
    "anchor_baseline_file_sha256_post_gate": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in anchor_paths},
    "pre_gate_provenance": provenance,
    "final": final_values,
    "deltas_final_minus_anchor": {key: final_values[key] - anchor_values[key] for key in final_values},
    "same_or_close_bitwidth_gate": {"max_abs_packed_bit_delta": 0.05, "passed": abs(bit_delta) <= 0.05},
}
(final_dir / "same_bitwidth_comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n")
print(f"lane_same_bitwidth_gate=pass; packed_bit_delta={bit_delta}")
PY
done
