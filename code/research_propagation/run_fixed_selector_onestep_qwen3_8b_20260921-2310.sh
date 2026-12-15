#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID:-fixed_selector_onestep_qwen3_8b_20260921-2310}"
[[ "$RUN_ID" =~ ^fixed_selector_onestep_qwen3_8b_[0-9]{8}-[0-9]{4,6}$ ]] || {
  echo "invalid or unsafe RUN_ID: $RUN_ID" >&2
  exit 72
}
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
SYNTH_DIR="$PILOT_DIR/one_step_union"
SELECTION_DIR="$PILOT_DIR/selection"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
ORIGIN_MANIFEST="$PROJECT_ROOT/code/research_propagation/results/tcap_matched_controls_qwen3_8b_20260920-2045/pilot/manifest.json"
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
[[ -s "$ANCHOR_ROOT/run_protocol.json" && -s "$ORIGIN_MANIFEST" && -s "$C4_ARROW" ]]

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
echo "experiment=fixed-selector one-step Qwen3-8B K=1 CIRS comparison"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT; compute_pids=none"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"
echo "frozen_lanes=tcap:[29],local_error:[2],riub:[6],v37:[35]; union=[2,6,29,35]; segments=4; seqlen=2048; W3/G128; CIRS=finite_resolution_delta_0.05"
echo "protocol=$PROJECT_ROOT/report/fixed_selector_onestep_qwen3_8b_protocol_20260921-2310.md"

python - "$SOURCE" "$ANCHOR" "$ANCHOR_ROOT" "$ORIGIN_MANIFEST" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, anchor, anchor_root, origin_manifest, output = map(Path, sys.argv[1:])
project = Path.cwd()
expected_lanes = {
    "tcap": [29],
    "local_error": [2],
    "riub": [6],
    "v37": [35],
}
expected_union = [2, 6, 29, 35]

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

source = source.resolve()
anchor = anchor.resolve()
anchor_root = anchor_root.resolve()
origin_manifest = origin_manifest.resolve()
source_config = load_json(source / "config.json")
anchor_config = load_json(anchor / "config.json")
quant_config = load_json(anchor / "quantization_config.json")
assert source_config["model_type"] == anchor_config["model_type"] == "qwen3"
assert source_config["num_hidden_layers"] == anchor_config["num_hidden_layers"] == 36
assert source_config.get("hidden_size") == anchor_config.get("hidden_size") == 4096
assert source_config.get("intermediate_size") == anchor_config.get("intermediate_size") == 12288
assert int(quant_config["bits"]) == 3
assert int(quant_config["group_size"]) == 128
assert quant_config.get("quant_method") == "auto-round"
assert quant_config.get("packing_format") == "auto_round:auto_gptq"
assert quant_config.get("sym") is True

origin = load_json(origin_manifest)
assert origin["source"] == str(source)
assert origin["anchor"] == str(anchor)
assert origin["candidate_budget"] == 4
assert origin["training_config"]["bits"] == 3
assert origin["training_config"]["group_size"] == 128
assert origin["training_config"]["seqlen"] == 2048
assert origin["training_config"]["seed"] == 42
assert origin["lanes"]["local_error"][0] == 2
assert origin["lanes"]["riub"][0] == 6
assert origin["lanes"]["v37"][0] == 35

tcap_probe = Path(origin["tcap_probe"]).resolve()
control_probe = Path(origin["control_score_probe"]).resolve()
assert sha256(tcap_probe) == origin["tcap_probe_sha256"]
assert sha256(control_probe) == origin["control_score_probe_sha256"]
tcap_payload = load_json(tcap_probe)
ranked_tcap = sorted(
    tcap_payload["summary"],
    key=lambda row: (-float(row["acquisition_score"]), int(row["block"])),
)
historical_tcap_top1 = int(ranked_tcap[0]["block"])
historical_tcap_top1_score = float(ranked_tcap[0]["acquisition_score"])
assert historical_tcap_top1 == 29, historical_tcap_top1
assert historical_tcap_top1_score > 0.0

metric_files = [
    anchor_root / "wikitext2_ppl_full.json",
    anchor_root / "c4_ppl_128x2048.json",
    anchor_root / "six_tasks_full.json",
    anchor_root / "effective_bitwidth.json",
    anchor_root / "run_protocol.json",
]
for path in metric_files:
    assert path.is_file(), path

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
        "depth": 36,
        "last_block": "model.layers.35",
        "hidden_size": 4096,
        "intermediate_size": 12288,
    },
    "quantization_preflight": {
        "bits": 3,
        "group_size": 128,
        "quant_method": quant_config.get("quant_method"),
        "checkpoint_format": quant_config.get("checkpoint_format"),
        "packing_format": quant_config.get("packing_format"),
        "sym": quant_config.get("sym"),
    },
    "origin_manifest": str(origin_manifest),
    "origin_manifest_sha256": sha256(origin_manifest),
    "origin_manifest_payload": origin,
    "control_score_probe": str(control_probe),
    "control_score_probe_sha256": sha256(control_probe),
    "historical_tcap_probe": str(tcap_probe),
    "historical_tcap_probe_sha256": sha256(tcap_probe),
    "historical_tcap_top1_by_score": [historical_tcap_top1],
    "historical_tcap_top1_score": historical_tcap_top1_score,
    "frozen_lanes": expected_lanes,
    "union_materialized_blocks": expected_union,
    "gate_before_quality_metric_policy": (
        "Before finite-resolution CIRS acceptance this runner checks anchor metric file existence and SHA-256 only; "
        "stored WikiText-2/C4/lm_eval values are parsed only after CIRS accepts a lane."
    ),
    "anchor_baseline_files_pre_gate_sha256_only": {
        str(path.relative_to(project)): sha256(path) for path in metric_files
    },
    "current_code_files_sha256": {
        str(path.relative_to(project)): sha256(path) for path in code_files
    },
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("preflight=qwen3_8b_w3_g128_anchor_ok")
print("origin_manifest_sha256=" + payload["origin_manifest_sha256"])
print("historical_tcap_top1=" + json.dumps(payload["historical_tcap_top1_by_score"]))
print("pre_gate_quality_metrics=hashes_only")
PY

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$SYNTH_DIR/probe.json" \
  --segments 4 \
  --seqlen 2048 \
  --k 1 \
  --bits 3 \
  --group-size 128 \
  --trust-remote-code \
  --blocks 2,6,29,35 \
  --materialize-selected-candidate-root "$SYNTH_DIR/combined" \
  --materialize-blocks 2,6,29,35

python - "$PILOT_DIR" "$SOURCE" "$ANCHOR" "$SYNTH_DIR/probe.json" "$SYNTH_DIR/combined" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

pilot = Path(sys.argv[1])
source, anchor = map(lambda value: str(Path(value).resolve()), sys.argv[2:4])
probe_path = Path(sys.argv[4]).resolve()
candidate_path = Path(sys.argv[5]).resolve()
preflight_path = Path(sys.argv[6]).resolve()
expected_lanes = {
    "tcap": [29],
    "local_error": [2],
    "riub": [6],
    "v37": [35],
}
expected_union = [2, 6, 29, 35]
probe = json.loads(probe_path.read_text(encoding="utf-8"))
preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
materialized = [int(block) for block in probe["audit"]["materialized_blocks"]]
if materialized != expected_union:
    raise SystemExit(f"union materialization drifted: expected {expected_union}, got {materialized}")
if probe["configuration"]["probed_blocks"] != expected_union:
    raise SystemExit(f"probed block set drifted: {probe['configuration']['probed_blocks']}")
if probe["selected_blocks"] != [29]:
    raise SystemExit(f"historical fixed TCAP top-1 drifted under union probe: {probe['selected_blocks']}")
if probe["audit"].get("parent_candidates_materialized") != len(expected_union):
    raise SystemExit("expected exactly four one-step union candidates to be materialized")
if probe["audit"].get("deployable_candidate_training_steps") != 0:
    raise SystemExit("one-step runner must not run parent endpoint training")
if probe.get("synthesis_replay_max_abs_gain_delta", float("inf")) > 1e-5:
    raise SystemExit("candidate replay did not reproduce the frozen one-step gains")
if probe["source"] != source or probe["anchor"] != anchor:
    raise SystemExit("probe source/anchor mismatch")
if not (candidate_path / "model.safetensors.index.json").is_file():
    raise SystemExit("materialized union candidate has no safetensors index")

for lane in expected_lanes:
    lane_dir = pilot / lane
    lane_dir.mkdir(parents=True, exist_ok=True)
    link = lane_dir / "combined"
    if link.exists() or link.is_symlink():
        raise SystemExit(f"refusing to overwrite existing candidate link: {link}")
    os.symlink(os.path.relpath(candidate_path, lane_dir), link)

payload = {
    "source": source,
    "anchor": anchor,
    "method": "fixed-selector-one-step-Qwen3-8B-K1-CIRS-comparison",
    "gate0_probe": str(probe_path),
    "gate0_probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "preflight_provenance": str(preflight_path),
    "preflight_provenance_sha256": hashlib.sha256(preflight_path.read_bytes()).hexdigest(),
    "origin_manifest": preflight["origin_manifest"],
    "origin_manifest_sha256": preflight["origin_manifest_sha256"],
    "historical_tcap_probe": preflight["historical_tcap_probe"],
    "historical_tcap_probe_sha256": preflight["historical_tcap_probe_sha256"],
    "selection_frozen_before_CIRS": expected_lanes,
    "lanes": expected_lanes,
    "union_materialized_blocks": expected_union,
    "historical_fixed_selector_note": (
        "TCAP is frozen to historical K=1 block 29 from the 20260920 matched-controls manifest. "
        "The later TCAP-Synth block 8 is intentionally not used in this protocol."
    ),
    "selection_rule": (
        "Each lane receives exactly one frozen block from the historical selector: "
        "TCAP [29], local_error [2], RIUB [6], V37 [35]."
    ),
    "candidate_generation": (
        "One shared one-step QDQ union checkpoint materializes only blocks [2,6,29,35]; "
        "each lane's CIRS may replace only its own frozen K=1 block."
    ),
    "materialized_candidate": str(candidate_path),
    "cirs": {
        "dataset": "wikitext-2-raw-v1:validation",
        "screen_segments": 8,
        "heldout_segments": 24,
        "gate_mode": "finite_resolution",
        "family_confidence_delta": 0.05,
        "lane_count": len(expected_lanes),
        "quality_evaluation_stop_rule": (
            "For each lane, skip WikiText-2 test, C4, lm_eval and effective-bitwidth audit if accepted_blocks is empty; "
            "preserve every negative CIRS selection JSON."
        ),
    },
}
(pilot / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"lanes": expected_lanes, "union_materialized_blocks": expected_union, "manifest": str(pilot / "manifest.json")}, indent=2))
PY

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

python - "$SELECTION_DIR" <<'PY'
import json
import sys
from pathlib import Path
selection_dir = Path(sys.argv[1])
summary = {}
for lane in ("tcap", "local_error", "riub", "v37"):
    payload = json.loads((selection_dir / f"{lane}_selection.json").read_text(encoding="utf-8"))
    summary[lane] = payload.get("accepted_blocks", [])
print("heldout_accepted_blocks_by_lane=" + json.dumps(summary, sort_keys=True))
PY

ACCEPTED_LANES="$(python - "$SELECTION_DIR" <<'PY'
import json
import sys
from pathlib import Path
selection_dir = Path(sys.argv[1])
lanes = []
for lane in ("tcap", "local_error", "riub", "v37"):
    payload = json.loads((selection_dir / f"{lane}_selection.json").read_text(encoding="utf-8"))
    if payload.get("accepted_blocks"):
        lanes.append(lane)
print(",".join(lanes))
PY
)"
if [[ -z "$ACCEPTED_LANES" ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no fixed-selector one-step lane; all negative lane JSON files preserved"
  exit 0
fi

FINAL_ROOT="$RUN_DIR/final"
mkdir -p "$FINAL_ROOT"
IFS=',' read -ra ACCEPTED_LANE_ARRAY <<< "$ACCEPTED_LANES"
for LANE in "${ACCEPTED_LANE_ARRAY[@]}"; do
  SELECTION="$SELECTION_DIR/${LANE}_selection.json"
  FINAL_DIR="$FINAL_ROOT/$LANE"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"

  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" \
    --candidate "$PILOT_DIR/$LANE/combined" \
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
    --model-key "fixed_selector_onestep_qwen3_8b_${LANE}" \
    --output "$FINAL_DIR/six_tasks_full.json" \
    --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 \
    --dtype bfloat16 \
    --trust-remote-code

  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" \
    --packed-model "$FINAL_MODEL" \
    --method "FixedSelector-OneStep-Qwen3-8B-W3-G128-${LANE}" \
    --bits 3 \
    --group-size 128 \
    --scale-bits 16 \
    --zero-bits 0 \
    --residual-bits 16 \
    --output "$FINAL_DIR/effective_bitwidth.json"

  python - "$LANE" "$ANCHOR_ROOT" "$FINAL_DIR" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

lane = sys.argv[1]
anchor_root, final_dir, preflight_path = map(Path, sys.argv[2:])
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
    "lane": lane,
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
        "origin_manifest": preflight["origin_manifest"],
        "origin_manifest_sha256": preflight["origin_manifest_sha256"],
        "historical_tcap_probe": preflight["historical_tcap_probe"],
        "historical_tcap_probe_sha256": preflight["historical_tcap_probe_sha256"],
        "historical_tcap_top1_by_score": preflight["historical_tcap_top1_by_score"],
    },
}
(final_dir / "same_bitwidth_quality_comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("lane=" + lane + " quality_comparison=" + json.dumps(payload["quality"], ensure_ascii=False))
print("lane=" + lane + " soft_quality_gate_passed=" + str(payload["soft_quality_gate"]["passed"]).lower())
PY
done
