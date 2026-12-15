#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="fixed_selector_onestep_qwen3_14b_20260921-2051"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
PROBE_DIR="$PILOT_DIR/fixed_one_step"
UNION_DIR="$PROBE_DIR/combined"
SELECTION_DIR="$PILOT_DIR/selection_finite_resolution"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
FROZEN="$PROJECT_ROOT/code/research_propagation/results/tcap_qwen3_14b_riub_v37_fourway_20260921-0811/pilot/manifest.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
LOG_FILE="$RUN_DIR/console.log"
EXPECTED_BLOCKS="2,19,36,39"

finish_audit() {
  local exit_code="$?"
  local finish_local
  trap - EXIT
  finish_local="$(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "exit_code=$exit_code"
  echo "finish_local=$finish_local"
  exit "$exit_code"
}

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse run directory: $RUN_DIR" >&2; exit 73; }
mkdir -p "$RUN_DIR" "$PROBE_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT

cd "$PROJECT_ROOT"
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" ]]
[[ -s "$FROZEN" && -s "$C4_ARROW" ]]
[[ -s "$ANCHOR_ROOT/wikitext2_ppl_full.json" && -s "$ANCHOR_ROOT/c4_ppl_128x2048.json" ]]
[[ -s "$ANCHOR_ROOT/six_tasks_full.json" && -s "$ANCHOR_ROOT/effective_bitwidth.json" ]]

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$PHYSICAL_GPU memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2; exit 74;
}
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU preflight found compute PIDs: $GPU_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=fixed-selector matched K=1 one-step QDQ candidate comparison; Qwen3-14B"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT; compute_pids=none"
echo "frozen_arms=tcap:36,local_error:2,riub:19,v37:39; candidate_union=[$EXPECTED_BLOCKS]; W3/G128; segments=4; optimizer_steps_per_candidate=1"

python - "$SOURCE" "$ANCHOR" "$ANCHOR_ROOT" "$FROZEN" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib, json, sys
from pathlib import Path

source, anchor, anchor_root, frozen, output = map(Path, sys.argv[1:])
source, anchor, anchor_root, frozen = map(Path.resolve, (source, anchor, anchor_root, frozen))
def read(path): return json.loads(path.read_text(encoding="utf-8"))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
manifest = read(frozen)
expected = {"tcap": [36], "local_error": [2], "riub": [19], "v37": [39]}
assert manifest.get("lanes") == expected, manifest.get("lanes")
assert manifest.get("candidate_budget_per_lane") == 1
assert manifest.get("same_source_and_task_calibration_segments") is True
assert manifest.get("selection_frozen_before_incremental_parent_training") is True
src_cfg, anc_cfg = read(source / "config.json"), read(anchor / "config.json")
qcfg = read(anchor / "quantization_config.json")
assert src_cfg.get("model_type") == anc_cfg.get("model_type") == "qwen3"
assert src_cfg.get("num_hidden_layers") == anc_cfg.get("num_hidden_layers") == 40
assert src_cfg.get("hidden_size") == anc_cfg.get("hidden_size") == 5120
assert src_cfg.get("intermediate_size") == anc_cfg.get("intermediate_size") == 17408
assert (int(qcfg["bits"]), int(qcfg["group_size"])) == (3, 128)
assert qcfg.get("quant_method") == "auto-round"
assert qcfg.get("packing_format") == "auto_round:auto_gptq"
metric_files = [anchor_root / name for name in (
    "wikitext2_ppl_full.json", "c4_ppl_128x2048.json", "six_tasks_full.json",
    "effective_bitwidth.json", "run_protocol.json", "model_identity.json")]
assert all(path.is_file() for path in metric_files)
payload = {
    "source": str(source), "anchor": str(anchor), "frozen_manifest": str(frozen),
    "frozen_manifest_sha256": sha(frozen), "frozen_selector_lanes": expected,
    "frozen_source_probe_sha256": manifest["source_probe_sha256"],
    "quantization": {"bits": 3, "group_size": 128, "format": qcfg.get("packing_format")},
    "anchor_metric_files_sha256_pre_gate_only": {str(p): sha(p) for p in metric_files},
    "gate_before_full_quality": "anchor metrics are hashed only; values are parsed after a lane passes CIRS",
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("frozen_selector_manifest=validated")
print("pre_gate_quality_metrics=hashes_only")
PY

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$PROBE_DIR/probe.json" \
  --segments 4 \
  --blocks "$EXPECTED_BLOCKS" \
  --seqlen 2048 \
  --k 1 \
  --bits 3 \
  --group-size 128 \
  --trust-remote-code \
  --materialize-selected-candidate-root "$UNION_DIR" \
  --materialize-blocks "$EXPECTED_BLOCKS"

python - "$PILOT_DIR" "$SOURCE" "$ANCHOR" "$PROBE_DIR/probe.json" "$UNION_DIR" "$RUN_DIR/preflight_provenance.json" <<'PY'
import hashlib, json, os, sys
from pathlib import Path

pilot, source, anchor, probe_path, union, preflight_path = map(Path, sys.argv[1:])
pilot, source, anchor, probe_path, union = map(Path.resolve, (pilot, source, anchor, probe_path, union))
expected_lanes = {"tcap": [36], "local_error": [2], "riub": [19], "v37": [39]}
union_blocks = [2, 19, 36, 39]
probe = json.loads(probe_path.read_text(encoding="utf-8"))
assert probe["source"] == str(source) and probe["anchor"] == str(anchor)
assert probe["configuration"]["probed_blocks"] == union_blocks
assert probe["configuration"]["bits"] == 3 and probe["configuration"]["group_size"] == 128
assert probe["configuration"]["segments"] == 4 and probe["configuration"]["seqlen"] == 2048
assert probe["selected_blocks"] == [36], f"frozen TCAP top-1 replay changed: {probe['selected_blocks']}"
assert probe["audit"]["materialized_blocks"] == union_blocks
assert probe["audit"]["selected_candidate_materialized"] is True
assert probe["audit"]["parent_candidates_materialized"] == 4
assert probe["synthesis_replay_max_abs_gain_delta"] <= 1e-5
assert (union / "model.safetensors.index.json").is_file()
for lane in expected_lanes:
    lane_dir = pilot / lane
    lane_dir.mkdir(parents=True, exist_ok=True)
    link = lane_dir / "combined"
    if link.exists() or link.is_symlink():
        raise FileExistsError(link)
    link.symlink_to(os.path.relpath(union, lane_dir), target_is_directory=True)
payload = {
    "source": str(source), "anchor": str(anchor),
    "method": "fixed-selector matched-K1 one-step QDQ candidates; shared union checkpoint",
    "probe": str(probe_path), "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "preflight_provenance": str(preflight_path),
    "selection_frozen_before_candidate_generation": expected_lanes,
    "lanes": expected_lanes,
    "candidate_union_blocks": union_blocks,
    "shared_candidate_checkpoint": str(union),
    "selection_rule": "selectors and K=1 block IDs were frozen in the prior four-way manifest; do not reselect by TCAP score",
    "candidate_generation": "identical one-step SignSGD QDQ W3/G128 for each frozen block; no 50-step parent training",
    "cirs": {"dataset": "wikitext-2-raw-v1:validation", "screen_segments": 8,
             "heldout_segments": 24, "gate_mode": "finite_resolution",
             "family_confidence_delta": 0.05, "lane_count": 4,
             "quality_stop_rule": "skip full quality evaluation for every empty accepted set"},
}
(pilot / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("fixed_lane_map=" + json.dumps(expected_lanes))
print("materialized_union=" + json.dumps(union_blocks))
PY

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

for lane in tcap local_error riub v37; do
  selection="$SELECTION_DIR/${lane}_selection.json"
  accepted="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("accepted_blocks",[])))' "$selection")"
  echo "lane=$lane accepted_blocks=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("accepted_blocks",[]))' "$selection")"
  if [[ "$accepted" -eq 0 ]]; then
    echo "quality_evaluation=skipped lane=$lane reason=CIRS accepted no candidate"
    continue
  fi

  FINAL_DIR="$RUN_DIR/quality/$lane"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$PILOT_DIR/$lane/combined" \
    --selection "$selection" --output-dir "$FINAL_MODEL" \
    --manifest "$FINAL_DIR/composition_manifest.json"
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
    --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
    --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_six_tasks \
    --model "$FINAL_MODEL" --model-key "fixed_selector_onestep_qwen3_14b_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16 --trust-remote-code
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method "fixed-selector-${lane}-Qwen3-14B-W3-G128" \
    --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
    --output "$FINAL_DIR/effective_bitwidth.json"
  python - "$ANCHOR_ROOT" "$FINAL_DIR" <<'PY'
import json, sys
from pathlib import Path

anchor_root, final_dir = map(Path, sys.argv[1:])
def load(path): return json.loads(path.read_text(encoding="utf-8"))
aw = load(anchor_root / "wikitext2_ppl_full.json")
ac = load(anchor_root / "c4_ppl_128x2048.json")
asix = load(anchor_root / "six_tasks_full.json")
ab = load(anchor_root / "effective_bitwidth.json")
fw = load(final_dir / "wikitext2_ppl_full.json")
fc = load(final_dir / "c4_ppl_128x2048.json")
fsix = load(final_dir / "six_tasks_full.json")
fb = load(final_dir / "effective_bitwidth.json")
wiki = 100 * (float(fw["perplexity"]) / float(aw["perplexity"]) - 1)
c4 = 100 * (float(fc["perplexity"]) / float(ac["perplexity"]) - 1)
macro = 100 * (float(fsix["macro_average_accuracy"]) - float(asix["macro_average_accuracy"]))
bpw_a = float(ab["packed_checkpoint"]["effective_average_bits"])
bpw_f = float(fb["packed_checkpoint"]["effective_average_bits"])
payload = {
    "anchor_quality_metrics_parsed_post_cirs": True,
    "quality": {"wiki_test_ppl_relative_percent": wiki, "c4_validation_ppl_relative_percent": c4,
                "six_task_macro_delta_pp": macro, "anchor_effective_bits": bpw_a,
                "candidate_effective_bits": bpw_f, "effective_bitwidth_gap": bpw_f - bpw_a},
    "soft_quality_gate": {"wiki_ppl_max_percent": 1.0, "c4_ppl_max_percent": 1.0,
                          "six_task_macro_min_pp": -0.5, "effective_bits_abs_gap_max": 0.05,
                          "passed": wiki <= 1.0 and c4 <= 1.0 and macro >= -0.5 and abs(bpw_f - bpw_a) <= 0.05},
}
(final_dir / "same_bitwidth_quality_comparison.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("post_cirs_quality=" + json.dumps(payload["quality"]))
print("soft_quality_gate_passed=" + str(payload["soft_quality_gate"]["passed"]).lower())
PY
done

python - "$SELECTION_DIR" "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
selection_dir, run_dir = map(Path, sys.argv[1:])
summary = {"lanes": {}}
for lane in ("tcap", "local_error", "riub", "v37"):
    path = selection_dir / f"{lane}_selection.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    item = {"candidate_blocks": result.get("candidate_blocks"),
            "screen_accepted_blocks": result.get("screen_accepted_blocks"),
            "accepted_blocks": result.get("accepted_blocks"),
            "lane_seconds_including_load": result.get("lane_seconds_including_load"),
            "shared_teacher_seconds": result.get("shared_teacher_seconds_to_charge_each_lane")}
    quality_path = run_dir / "quality" / lane / "same_bitwidth_quality_comparison.json"
    if quality_path.is_file(): item["quality"] = json.loads(quality_path.read_text(encoding="utf-8"))
    summary["lanes"][lane] = item
(run_dir / "matched_selector_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY
