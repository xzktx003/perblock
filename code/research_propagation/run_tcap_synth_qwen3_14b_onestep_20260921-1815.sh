#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="tcap_synth_qwen3_14b_onestep_20260921-1815"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
SYNTH_DIR="$PILOT_DIR/tcap_synth"
SELECTION_DIR="$PILOT_DIR/selection"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
HISTORICAL_TCAP_PROBE="$PROJECT_ROOT/code/research_propagation/results/tcap_finite_resolution_qwen3_14b_20260921-0508/tcap_probe.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
LOG_FILE="$RUN_DIR/console.log"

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
mkdir -p "$RUN_DIR" "$SYNTH_DIR"
[[ ! -e "$LOG_FILE" && ! -e "$PILOT_DIR/manifest.json" && ! -e "$SELECTION_DIR" && ! -e "$RUN_DIR/final" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT

cd "$PROJECT_ROOT"
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" ]]
[[ -s "$ANCHOR_ROOT/wikitext2_ppl_full.json" && -s "$ANCHOR_ROOT/c4_ppl_128x2048.json" ]]
[[ -s "$ANCHOR_ROOT/six_tasks_full.json" && -s "$ANCHOR_ROOT/effective_bitwidth.json" ]]
[[ -s "$ANCHOR_ROOT/run_protocol.json" && -s "$ANCHOR_ROOT/model_identity.json" ]]
[[ -s "$HISTORICAL_TCAP_PROBE" && -s "$C4_ARROW" ]]

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ -n "$GPU_BUS_ID" && -n "$GPU_USED_MIB" && -n "$GPU_UTIL_PCT" ]]
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$PHYSICAL_GPU memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]] || {
  echo "GPU preflight found compute PIDs: $GPU_COMPUTE_PIDS" >&2
  exit 75
}
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=TCAP-Synth Qwen3-14B one-step direct deployment"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT; compute_pids=none"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"
echo "expected_frozen_blocks=[36,32,38,15]; segments=4; seqlen=2048; K=4; CIRS=finite_resolution_delta_0.05"
echo "protocol=$PROJECT_ROOT/report/tcap_synth_qwen3_14b_onestep_protocol_20260921-1815.md"

python - "$SOURCE" "$ANCHOR" "$ANCHOR_ROOT" "$HISTORICAL_TCAP_PROBE" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, anchor, anchor_root, historical_probe, output = map(Path, sys.argv[1:])
project = Path.cwd()
expected = [36, 32, 38, 15]

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

source = source.resolve()
anchor = anchor.resolve()
anchor_root = anchor_root.resolve()
historical_probe = historical_probe.resolve()
source_config = load_json(source / "config.json")
anchor_config = load_json(anchor / "config.json")
quant_config = load_json(anchor / "quantization_config.json")
assert source_config["model_type"] == anchor_config["model_type"] == "qwen3"
assert source_config["num_hidden_layers"] == anchor_config["num_hidden_layers"] == 40
assert source_config.get("hidden_size") == anchor_config.get("hidden_size") == 5120
assert source_config.get("intermediate_size") == anchor_config.get("intermediate_size") == 17408
assert int(quant_config["bits"]) == 3
assert int(quant_config["group_size"]) == 128
assert quant_config.get("quant_method") == "auto-round"
assert quant_config.get("packing_format") == "auto_round:auto_gptq"
assert quant_config.get("sym") is True

historical = load_json(historical_probe)
assert historical["source"] == str(source)
assert historical["anchor"] == str(anchor)
assert historical["configuration"]["segments"] == 4
assert historical["configuration"]["seqlen"] == 2048
assert historical["configuration"]["bits"] == 3
assert historical["configuration"]["group_size"] == 128
ranked = sorted(
    historical["summary"],
    key=lambda row: (-float(row["acquisition_score"]), int(row["block"])),
)
historical_top4 = [int(row["block"]) for row in ranked[:4]]
assert historical_top4 == expected, historical_top4
assert all(float(row["acquisition_score"]) > 0 for row in ranked[:4])

metric_files = [
    anchor_root / "wikitext2_ppl_full.json",
    anchor_root / "c4_ppl_128x2048.json",
    anchor_root / "six_tasks_full.json",
    anchor_root / "effective_bitwidth.json",
    anchor_root / "run_protocol.json",
    anchor_root / "model_identity.json",
]
for path in metric_files:
    assert path.is_file(), path
identity = load_json(anchor_root / "model_identity.json")
assert identity.get("model_path") == str(source)
assert identity.get("model_tag") == "qwen3_14b"

code_files = [
    project / "code/research_propagation/probe_tcap_suffix_counterfactual.py",
    project / "code/research_propagation/tcap_synth_export.py",
    project / "code/research_propagation/select_sparse_pilot.py",
    project / "code/research_propagation/compose_gptq_blocks.py",
    project / "code/research_propagation/evaluate_ppl.py",
    project / "code/research_propagation/evaluate_six_tasks.py",
    project / "code/public_baselines/audit_effective_bitwidth.py",
]
payload = {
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
        "sym": quant_config.get("sym"),
    },
    "historical_probe": str(historical_probe),
    "historical_probe_sha256": sha256(historical_probe),
    "historical_top4_by_score": historical_top4,
    "expected_frozen_blocks": expected,
    "gate_before_quality_metric_policy": (
        "Before CIRS acceptance this runner checks anchor metric file existence and byte hashes only; "
        "stored test/C4/lm_eval metric values are not parsed or printed until the post-gate comparison block."
    ),
    "anchor_baseline_files_pre_gate_sha256_only": {
        str(path.relative_to(project)): sha256(path) for path in metric_files
    },
    "current_code_files_sha256": {
        str(path.relative_to(project)): sha256(path) for path in code_files
    },
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("preflight=qwen3_14b_w3_g128_anchor_ok")
print("historical_tcap_top4=" + json.dumps(historical_top4))
print("pre_gate_quality_metrics=hashes_only")
PY

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$SYNTH_DIR/probe.json" \
  --segments 4 \
  --seqlen 2048 \
  --k 4 \
  --bits 3 \
  --group-size 128 \
  --trust-remote-code \
  --materialize-selected-candidate-root "$SYNTH_DIR/combined"

python - "$PILOT_DIR" "$SOURCE" "$ANCHOR" "$SYNTH_DIR/probe.json" "$SYNTH_DIR/combined" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

pilot = Path(sys.argv[1])
source, anchor = map(lambda value: str(Path(value).resolve()), sys.argv[2:4])
probe_path = Path(sys.argv[4])
candidate_path = Path(sys.argv[5])
preflight_path = Path(sys.argv[6])
expected = [36, 32, 38, 15]
probe = json.loads(probe_path.read_text(encoding="utf-8"))
preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
blocks = [int(block) for block in probe["selected_blocks"]]
if blocks != expected:
    raise SystemExit(f"frozen TCAP-Synth selection drifted: expected {expected}, got {blocks}")
audit = probe["audit"]
if audit.get("materialized_blocks") != blocks or audit.get("selected_candidate_materialized") is not True:
    raise SystemExit("selected one-step candidate was not audited as materialized")
if audit.get("parent_candidates_materialized") != len(expected):
    raise SystemExit(f"expected only {len(expected)} selected candidates to be materialized, got {audit.get('parent_candidates_materialized')}")
if probe.get("synthesis_replay_max_abs_gain_delta", float("inf")) > 1e-5:
    raise SystemExit("candidate replay did not reproduce the frozen TCAP gains")
if not (candidate_path / "model.safetensors.index.json").is_file():
    raise SystemExit("materialized candidate has no safetensors index")
if probe["source"] != source or probe["anchor"] != anchor:
    raise SystemExit("probe source/anchor mismatch")

payload = {
    "source": source,
    "anchor": anchor,
    "method": "TCAP-Synth-Qwen3-14B-one-step-direct-deployment",
    "gate0_probe": str(probe_path.resolve()),
    "gate0_probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "preflight_provenance": str(preflight_path.resolve()),
    "preflight_provenance_sha256": hashlib.sha256(preflight_path.read_bytes()).hexdigest(),
    "historical_probe": preflight["historical_probe"],
    "historical_probe_sha256": preflight["historical_probe_sha256"],
    "selection_frozen_before_CIRS": blocks,
    "expected_frozen_blocks": expected,
    "lanes": {"tcap_synth": blocks},
    "selection_rule": "strict-positive top-4 of mean train NLL gain minus one fold-dispersion SE; no fallback",
    "candidate_generation": "materialize only frozen one-step QDQ candidates selected by the same TCAP-Synth probe; no 50-step parent optimizer",
    "materialized_candidate": str(candidate_path.resolve()),
    "cirs": {
        "dataset": "wikitext-2-raw-v1:validation",
        "screen_segments": 8,
        "heldout_segments": 24,
        "gate_mode": "finite_resolution",
        "family_confidence_delta": 0.05,
        "lane_count": 1,
        "quality_evaluation_stop_rule": "skip WikiText-2 test, C4, lm_eval and effective-bitwidth audit if accepted_blocks is empty",
    },
}
(pilot / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"selected_blocks": blocks, "candidate": str(candidate_path), "manifest": str(pilot / "manifest.json")}, indent=2))
PY

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

SELECTION="$SELECTION_DIR/tcap_synth_selection.json"
python - "$SELECTION" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
print("heldout_accepted_blocks=" + json.dumps(payload.get("accepted_blocks", [])))
PY

ACCEPTED_COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("accepted_blocks",[])))' "$SELECTION")"
if [[ "$ACCEPTED_COUNT" -eq 0 ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no one-step candidate; deployment remains exact AutoRound anchor"
  exit 0
fi

FINAL_DIR="$RUN_DIR/final"
FINAL_MODEL="$FINAL_DIR/model"
mkdir -p "$FINAL_DIR"

python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" \
  --candidate "$SYNTH_DIR/combined" \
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
  --c4-arrow "$C4_ARROW" \
  --split validation \
  --max-samples 128 \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_six_tasks \
  --model "$FINAL_MODEL" \
  --model-key tcap_synth_qwen3_14b_onestep \
  --output "$FINAL_DIR/six_tasks_full.json" \
  --samples-dir "$FINAL_DIR/samples" \
  --batch-size 8 \
  --dtype bfloat16 \
  --trust-remote-code

python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$SYNTH_DIR/combined" \
  --method TCAP-Synth-Qwen3-14B-W3-G128-candidate \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --output "$FINAL_DIR/candidate_effective_bitwidth.json"

python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$FINAL_MODEL" \
  --method TCAP-Synth-Qwen3-14B-W3-G128 \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --output "$FINAL_DIR/effective_bitwidth.json"

python - "$ANCHOR_ROOT" "$FINAL_DIR" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

anchor_root, final_dir, preflight_path = map(Path, sys.argv[1:])
preflight = json.loads(preflight_path.read_text(encoding="utf-8"))

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

anchor_wiki = anchor_root / "wikitext2_ppl_full.json"
anchor_c4 = anchor_root / "c4_ppl_128x2048.json"
anchor_six = anchor_root / "six_tasks_full.json"
anchor_bits = anchor_root / "effective_bitwidth.json"
final_wiki = final_dir / "wikitext2_ppl_full.json"
final_c4 = final_dir / "c4_ppl_128x2048.json"
final_six = final_dir / "six_tasks_full.json"
final_bits = final_dir / "effective_bitwidth.json"

for path in (anchor_wiki, anchor_c4, anchor_six, anchor_bits, final_wiki, final_c4, final_six, final_bits):
    if not path.is_file():
        raise SystemExit(f"missing comparison file: {path}")

aw, ac, asix, ab = map(load, (anchor_wiki, anchor_c4, anchor_six, anchor_bits))
fw, fc, fsix, fb = map(load, (final_wiki, final_c4, final_six, final_bits))
macro_delta_pp = 100.0 * (float(fsix["macro_average_accuracy"]) - float(asix["macro_average_accuracy"]))
wiki_rel = 100.0 * (float(fw["perplexity"]) / float(aw["perplexity"]) - 1.0)
c4_rel = 100.0 * (float(fc["perplexity"]) / float(ac["perplexity"]) - 1.0)
anchor_bpw = float(ab["packed_checkpoint"]["effective_average_bits"])
final_bpw = float(fb["packed_checkpoint"]["effective_average_bits"])
payload = {
    "preflight_sha256": sha256(preflight_path),
    "accepted_after_cirs": True,
    "anchor_metrics_now_parsed_post_gate": True,
    "anchor_baseline_files_sha256_rechecked": {
        str(path): sha256(path) for path in (anchor_wiki, anchor_c4, anchor_six, anchor_bits)
    },
    "candidate_files_sha256": {
        str(path): sha256(path) for path in (final_wiki, final_c4, final_six, final_bits)
    },
    "quality": {
        "wikitext2_test_ppl": {"anchor": aw["perplexity"], "candidate": fw["perplexity"], "relative_percent": wiki_rel},
        "c4_validation_128x2048_ppl": {"anchor": ac["perplexity"], "candidate": fc["perplexity"], "relative_percent": c4_rel},
        "six_task_macro_accuracy": {
            "anchor": asix["macro_average_accuracy"],
            "candidate": fsix["macro_average_accuracy"],
            "delta_percentage_points": macro_delta_pp,
        },
        "packed_effective_average_bits": {"anchor": anchor_bpw, "candidate": final_bpw, "gap": final_bpw - anchor_bpw},
    },
    "soft_quality_gate": {
        "wiki_ppl_relative_percent_max": 1.0,
        "c4_ppl_relative_percent_max": 1.0,
        "six_task_macro_delta_pp_min": -0.5,
        "effective_bpw_abs_gap_max": 0.05,
        "passed": wiki_rel <= 1.0 and c4_rel <= 1.0 and macro_delta_pp >= -0.5 and abs(final_bpw - anchor_bpw) <= 0.05,
    },
    "preflight_reference": {
        "historical_probe": preflight["historical_probe"],
        "historical_probe_sha256": preflight["historical_probe_sha256"],
        "historical_top4_by_score": preflight["historical_top4_by_score"],
    },
}
(final_dir / "same_bitwidth_quality_comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("quality_comparison=" + json.dumps(payload["quality"], ensure_ascii=False))
print("soft_quality_gate_passed=" + str(payload["soft_quality_gate"]["passed"]).lower())
PY
