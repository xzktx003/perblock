#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="tcap_finite_resolution_qwen3_14b_20260921-0508"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
LOG_FILE="$RUN_DIR/console.log"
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

[[ ! -e "$RUN_DIR" ]] || {
  echo "refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 73
}
mkdir -p "$RUN_DIR"
[[ ! -e "$LOG_FILE" && ! -e "$PILOT_DIR" && ! -e "$RUN_DIR/final" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT

cd "$PROJECT_ROOT"
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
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
echo "experiment=Qwen3-14B low-candidate-cost TCAP finite-resolution CIRS"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; gpu_prelaunch_used_mib=$GPU_USED_MIB; gpu_prelaunch_util_pct=$GPU_UTIL_PCT; gpu_compute_pids=none"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"
echo "candidate_policy=TCAP top-1 strict-positive gain; local-error exact same K; at most two parent-block trainings"

python - "$SOURCE" "$ANCHOR" "$ANCHOR_ROOT" "$RUN_DIR/anchor_baseline_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

project = Path.cwd()
source = Path(sys.argv[1]).resolve()
anchor = Path(sys.argv[2]).resolve()
anchor_root = Path(sys.argv[3]).resolve()
output = Path(sys.argv[4])


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


source_config = load_json(source / "config.json")
anchor_config = load_json(anchor / "config.json")
assert source_config["model_type"] == anchor_config["model_type"] == "qwen3"
assert source_config["num_hidden_layers"] == anchor_config["num_hidden_layers"] == 40
assert anchor_config["num_hidden_layers"] == 40
assert source_config.get("hidden_size") == anchor_config.get("hidden_size") == 5120
assert source_config.get("intermediate_size") == anchor_config.get("intermediate_size") == 17408

quant_config = load_json(anchor / "quantization_config.json")
assert int(quant_config["bits"]) == 3
assert int(quant_config["group_size"]) == 128
assert quant_config.get("quant_method") == "auto-round"
assert quant_config.get("packing_format") == "auto_round:auto_gptq"
assert quant_config.get("sym") is True

wiki_path = anchor_root / "wikitext2_ppl_full.json"
c4_path = anchor_root / "c4_ppl_128x2048.json"
six_path = anchor_root / "six_tasks_full.json"
bits_path = anchor_root / "effective_bitwidth.json"
protocol_path = anchor_root / "run_protocol.json"
identity_path = anchor_root / "model_identity.json"
for path in (wiki_path, c4_path, six_path, bits_path, protocol_path, identity_path):
    assert path.is_file(), path

protocol = load_json(protocol_path)
identity = load_json(identity_path)

def same_path(value: str, expected: Path) -> bool:
    return Path(value).resolve() == expected.resolve()

assert protocol["model"] == str(source)
assert identity.get("model_path") == str(source)
assert identity.get("model_tag") == "qwen3_14b"
assert identity.get("architecture", {}).get("model_type") == "qwen3"

evaluator_files = [
    project / "code/research_propagation/evaluate_ppl.py",
    project / "code/research_propagation/evaluate_six_tasks.py",
    project / "code/public_baselines/audit_effective_bitwidth.py",
]
summary = {
    "source": str(source),
    "anchor": str(anchor),
    "model_preflight": {
        "model_type": "qwen3",
        "depth": 40,
        "last_block": "model.layers.39",
        "hidden_size": 5120,
        "intermediate_size": 17408,
    },
    "quantization_preflight": {
        "bits": 3,
        "group_size": 128,
        "quant_method": quant_config.get("quant_method"),
        "checkpoint_format": quant_config.get("checkpoint_format"),
        "packing_format": quant_config.get("packing_format"),
    },
    "gate_before_test_metric_policy": (
        "Before finite-resolution CIRS acceptance this script checks anchor metric file existence "
        "and byte hashes only; it does not parse or print stored test metric JSON values. "
        "Metric JSON files are parsed only inside the post-gate final comparison block."
    ),
    "baseline_files_pre_gate_sha256_only": {
        str(path.relative_to(project)): sha256(path)
        for path in (wiki_path, c4_path, six_path, bits_path, protocol_path, identity_path)
    },
    "current_evaluator_files": {
        str(path.relative_to(project)): sha256(path)
        for path in evaluator_files
    },
}
output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("model_preflight=qwen3; depth=40; last_block=model.layers.39")
print("anchor_baseline_provenance_checked=true; metric_values_deferred_until_post_gate=true")
PY

python -u code/research_propagation/probe_lcg_reachable_descent_cone.py \
  --source "$SOURCE" --anchor "$ANCHOR" \
  --output "$RUN_DIR/local_error_diagnostic_probe" \
  --segments 4 --seqlen 2048 --selected-count 1 \
  --selection-method safe_cone --bits 3 --group-size 128

python -u code/research_propagation/probe_tcap_suffix_counterfactual.py \
  --source "$SOURCE" --anchor "$ANCHOR" \
  --output "$RUN_DIR/tcap_probe.json" \
  --segments 4 --seqlen 2048 --bits 3 --group-size 128 --k 1

python - "$RUN_DIR/local_error_diagnostic_probe/probe.json" "$RUN_DIR/tcap_probe.json" "$PILOT_DIR/manifest.json" "$PILOT_DIR" "$SOURCE" "$ANCHOR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

control_path, tcap_path, manifest_path, pilot_dir = map(Path, sys.argv[1:5])
source, anchor = sys.argv[5:7]
control = json.loads(control_path.read_text(encoding="utf-8"))
tcap = json.loads(tcap_path.read_text(encoding="utf-8"))
assert control["source"] == tcap["source"] == str(Path(source).resolve())
assert control["anchor"] == tcap["anchor"] == str(Path(anchor).resolve())
assert control["configuration"]["selection_method"] == "safe_cone"
assert control["configuration"]["segments"] == 4
assert control["configuration"]["seqlen"] == 2048
assert control["configuration"]["bits"] == 3
assert control["configuration"]["group_size"] == 128
assert control["configuration"]["selected_count"] == 1
assert control["configuration"]["parent_training_steps_executed"] == 0
assert control["audit"]["optimizer_updates_executed"] == 0
assert control["audit"]["training_segments_only"] is True
assert len(control["summary"]) == 40
assert all("local_error_mse" in row for row in control["summary"])
assert control["source_context_input_hashes"] == [row["source_input_sha256"] for row in tcap["records"]]
assert control["task_context_input_hashes"] == [row["task_input_sha256"] for row in tcap["records"]]
assert control["audit"]["model_checkpoint_written"] is False
assert control["audit"]["validation_or_test_read"] is False
assert tcap["audit"]["model_checkpoint_written"] is False
assert tcap["audit"]["deployable_candidate_training_steps"] == 0
assert tcap["audit"]["w3_wrapped_source_blocks"] == 40
assert tcap["audit"]["anchor_suffix_replays"] == 160
assert tcap["configuration"]["segments"] == 4
assert tcap["configuration"]["seqlen"] == 2048
assert tcap["configuration"]["bits"] == 3
assert tcap["configuration"]["group_size"] == 128
assert tcap["configuration"]["selected_count"] == 1
assert tcap["validation_or_test_input"] is None

selected_tcap = [int(x) for x in tcap["selected_blocks"]]
assert len(selected_tcap) <= 1 and len(set(selected_tcap)) == len(selected_tcap)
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
    "method": "low-candidate-cost TCAP single-step suffix counterfactual block acquisition; exact-K local-error control",
    "control_probe": str(control_path.resolve()),
    "control_probe_sha256": hashlib.sha256(control_path.read_bytes()).hexdigest(),
    "tcap_probe": str(tcap_path.resolve()),
    "tcap_probe_sha256": hashlib.sha256(tcap_path.read_bytes()).hexdigest(),
    "same_source_and_task_calibration_segments": True,
    "selection_frozen_before_parent_training": True,
    "requested_tcap_top_k": 1,
    "candidate_budget_per_lane": k,
    "maximum_parent_block_trainings": 2,
    "parent_training_steps_per_block": 50,
    "lanes": {"tcap": selected_tcap, "local_error": selected_local},
    "selection_rules": {
        "tcap": "top-1 strict-positive mean counterfactual NLL gain minus one fold standard error; deterministic block-index tie-break; no fallback if non-positive",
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
        "last_block": "model.layers.39",
    },
    "cirs": {
        "dataset": "wikitext-2-raw-v1:validation",
        "screen_segments": 8,
        "heldout_segments": 24,
        "gate_mode": "finite_resolution",
        "family_confidence_delta": 0.05,
        "allocation": "2 lanes x 2 stages union-bound allocation inside select_sparse_pilot",
        "heldout_is_empirical_not_a_formal_certificate": True,
    },
}
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
for lane, blocks in (("tcap", selected_tcap), ("local_error", selected_local)):
    selection = {
        "anchor": str(Path(anchor).resolve()),
        "candidate": str((pilot_dir / lane / "candidate").resolve()),
        "accepted_blocks": blocks,
        "frozen_before_control_training": True,
        "source_probe_sha256": manifest["tcap_probe_sha256"] if lane == "tcap" else manifest["control_probe_sha256"],
        "selection_basis": manifest["selection_rules"][lane],
    }
    (pilot_dir / lane / "selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("frozen_candidate_budget_per_lane=" + str(k))
print("frozen_tcap_blocks=" + json.dumps(selected_tcap))
print("frozen_local_error_blocks=" + json.dumps(selected_local))
print("maximum_parent_block_trainings=" + str(2 * k))
print("identical_source_task_segment_hashes=true")
PY

cat "$PILOT_DIR/manifest.json"

train_lane() {
  local lane="$1"
  local blocks="$2"
  if [[ -z "$blocks" ]]; then
    echo "lane=$lane training_skipped; reason=TCAP top-1 strict-positive selector returned an empty set"
    return
  fi
  python -u code/research_propagation/quantize_consumer_projected.py \
    --model "$SOURCE" --output-dir "$PILOT_DIR/$lane/candidate" \
    --candidate-blocks "$blocks" --mode loq --dataset NeelNanda/pile-10k \
    --bits 3 --group-size 128 --seqlen 2048 --nsamples 32 --iters 50 --batch-size 4 \
    --device-map 0 --seed 42 --last-block model.layers.39 --middle-lr 0.02 --last-lr 0.01 \
    --optimizer signsgd --enable-alg-ext --huber-delta 1.0 --temperature 0.65 \
    --lambda-fwd-kl 0.1 --anchor-strength 0.05 --qdq-displacement-budget 0.1 \
    --qdq-samples-per-layer 4096 --qdq-grid-steps 16 --lr-scheduler cosine --eta-min-ratio 0.05 \
    --force-llm-mode --export-format auto_gptq --deterministic \
    --experiment-name "tcap_finite_resolution_qwen3_14b_${lane}"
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
  python -u -m research_propagation.select_sparse_pilot \
    --pilot "$PILOT_DIR" --output-dir "$PILOT_DIR/selection_finite_resolution" \
    --gate-mode finite_resolution --confidence-delta 0.05
else
  mkdir -p "$PILOT_DIR/selection_finite_resolution"
  for lane in tcap local_error; do
    python - "$PILOT_DIR/selection_finite_resolution/${lane}_selection.json" <<'PY'
import json
import sys
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump({"accepted_blocks": [], "reason": "TCAP top-1 strict-positive selector returned an empty set"}, handle, indent=2)
    handle.write("\n")
PY
  done
fi

for lane in tcap local_error; do
  SELECTION="$PILOT_DIR/selection_finite_resolution/${lane}_selection.json"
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
    --model "$FINAL_MODEL" --model-key "tcap_finite_resolution_qwen3_14b_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method "TCAP-finite-resolution-${lane}-Qwen3-14B-W3" --bits 3 --group-size 128 \
    --scale-bits 16 --zero-bits 0 --output "$FINAL_DIR/effective_bitwidth.json"
  python - "$RUN_DIR/anchor_baseline_provenance.json" "$ANCHOR_ROOT/wikitext2_ppl_full.json" "$ANCHOR_ROOT/c4_ppl_128x2048.json" "$ANCHOR_ROOT/six_tasks_full.json" "$ANCHOR_ROOT/effective_bitwidth.json" "$FINAL_DIR/wikitext2_ppl_full.json" "$FINAL_DIR/c4_ppl_128x2048.json" "$FINAL_DIR/six_tasks_full.json" "$FINAL_DIR/effective_bitwidth.json" "$FINAL_DIR/same_bitwidth_comparison.json" <<'PY'
import json
import math
import hashlib
import sys
from pathlib import Path

anchor = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
anchor_paths = [Path(value) for value in sys.argv[2:6]]
anchor_wiki = json.loads(anchor_paths[0].read_text(encoding="utf-8"))
anchor_c4 = json.loads(anchor_paths[1].read_text(encoding="utf-8"))
anchor_six = json.loads(anchor_paths[2].read_text(encoding="utf-8"))
anchor_bits = json.loads(anchor_paths[3].read_text(encoding="utf-8"))
wiki = json.loads(Path(sys.argv[6]).read_text(encoding="utf-8"))
c4 = json.loads(Path(sys.argv[7]).read_text(encoding="utf-8"))
six = json.loads(Path(sys.argv[8]).read_text(encoding="utf-8"))
bits = json.loads(Path(sys.argv[9]).read_text(encoding="utf-8"))
output = Path(sys.argv[10])

def same_path(value: str, expected: str) -> bool:
    return Path(value).resolve() == Path(expected).resolve()

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

for payload in (anchor_wiki, wiki):
    assert payload["dataset"] == "wikitext-2-raw-v1:test"
    assert payload["seqlen"] == 2048 and payload["dtype"] == "bfloat16"
for payload in (anchor_c4, c4):
    assert payload["dataset"] == "allenai/c4:validation"
    assert payload["seqlen"] == 2048 and payload["dtype"] == "bfloat16" and payload["segments"] == 128
for payload in (anchor_six, six):
    assert payload["dtype"] == "bfloat16" and payload["batch_size"] == 8 and payload["complete"] is True
assert same_path(anchor_wiki["model"], anchor["anchor"])
assert same_path(anchor_c4["model"], anchor["anchor"])
assert same_path(anchor_six["model"], anchor["anchor"])
assert anchor_bits["reference_model"] == anchor["source"]
assert anchor_bits["assumptions"]["weight_bits"] == 3
assert anchor_bits["assumptions"]["group_size"] == 128
assert anchor_bits["algorithmic"]["quantized_matrices"] == 280
assert same_path(anchor_bits["packed_checkpoint"]["path"], anchor["anchor"])
final_packed_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
anchor_packed_bits = float(anchor_bits["packed_checkpoint"]["effective_average_bits"])
packed_bit_delta = final_packed_bits - anchor_packed_bits
assert abs(packed_bit_delta) <= 0.05
anchor_baselines = {
    "wikitext2_ppl": anchor_wiki["perplexity"],
    "c4_ppl_128x2048": anchor_c4["perplexity"],
    "six_task_macro": anchor_six["macro_average_accuracy"],
    "packed_effective_average_bits": anchor_packed_bits,
    "algorithmic_effective_average_bits": anchor_bits["algorithmic"].get("effective_average_bits"),
}
payload = {
    "anchor_baseline_reused_post_gate": anchor_baselines,
    "anchor_baseline_file_sha256_post_gate": {
        str(path): sha256(path) for path in anchor_paths
    },
    "pre_gate_provenance": anchor,
    "final": {
        "wikitext2_ppl": wiki["perplexity"],
        "c4_ppl_128x2048": c4["perplexity"],
        "six_task_macro": six["macro_average_accuracy"],
        "packed_effective_average_bits": final_packed_bits,
    },
    "deltas_final_minus_anchor": {
        "wikitext2_ppl": float(wiki["perplexity"]) - float(anchor_baselines["wikitext2_ppl"]),
        "c4_ppl_128x2048": float(c4["perplexity"]) - float(anchor_baselines["c4_ppl_128x2048"]),
        "six_task_macro": float(six["macro_average_accuracy"]) - float(anchor_baselines["six_task_macro"]),
        "packed_effective_average_bits": packed_bit_delta,
    },
    "same_or_close_bitwidth_gate": {
        "max_abs_packed_bit_delta": 0.05,
        "passed": abs(packed_bit_delta) <= 0.05,
    },
}
for section in ("final",):
    for value in payload[section].values():
        assert math.isfinite(float(value))
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("lane_same_bitwidth_gate=pass; packed_bit_delta=" + str(packed_bit_delta))
PY
done
