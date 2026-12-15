#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_sketch_ar_v37_matched20_qwen3_8b_20260923-0120"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
PROBE_JSON="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_8b_gate0_20260922-1738/probe.json"
PSRTA_PROBE="$PROJECT_ROOT/code/research_propagation/results/rauba_psrta_qwen3_8b_gate_20260921-1527/probe/probe.json"
OLD_PREP="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_ar_union_quality_qwen3_8b_20260922-1920/preparation_cost.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$PROBE_JSON" && -s "$PSRTA_PROBE" && -s "$C4_ARROW" ]]
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

FUSION_START="$(date +%s.%N)"
python "$PROJECT_ROOT/code/research_propagation/fuse_dcep_sketch_router.py" \
  --input "$PROBE_JSON" --output "$RUN_DIR/fusion_clean.json" --selected-count 6 \
  >"$RUN_DIR/fusion.log" 2>&1
FUSION_END="$(date +%s.%N)"

python - "$RUN_DIR/manifest.json" "$RUN_DIR/fusion_clean.json" "$PROBE_JSON" "$PSRTA_PROBE" "$OLD_PREP" "$FUSION_START" "$FUSION_END" <<'PY'
import hashlib
import json
import os
import sys
import time
from pathlib import Path

manifest_path, fusion_path, probe_path, psrta_path, old_prep_path = map(Path, sys.argv[1:6])
fusion_start, fusion_end = map(float, sys.argv[6:8])
fusion = json.loads(fusion_path.read_text(encoding="utf-8"))
probe = json.loads(probe_path.read_text(encoding="utf-8"))
psrta = json.loads(psrta_path.read_text(encoding="utf-8"))
expected_dcep = [33, 29, 16, 26, 34, 22]
expected_v37 = [35, 9, 10, 19, 33, 0]
expected_riub = [6, 16, 5, 0, 4, 7]
expected_local = [35, 34, 16, 33, 32, 31]
expected_lcb = [33, 22, 15, 29, 26, 23]
expected_signed = [34, 35, 33, 2, 23, 32]
if [int(x) for x in fusion["selected_blocks"]] != expected_dcep:
    raise SystemExit(f"DCEP frozen selection drifted: {fusion['selected_blocks']}")
ranked_v37 = sorted(psrta["summary"], key=lambda row: (-float(row["v37_acquisition_score"]), int(row["block"])))
actual_v37 = [int(row["block"]) for row in ranked_v37[:6]]
if actual_v37 != expected_v37:
    raise SystemExit(f"V37 frozen selection drifted: expected {expected_v37}, got {actual_v37}")
lanes = {
    "dcep_sketch_ar": expected_dcep,
    "dcep_sketch_lcb": expected_lcb,
    "signed_linear": expected_signed,
    "v37": expected_v37,
    "riub_proxy": expected_riub,
    "local_error": expected_local,
}
union = sorted({block for blocks in lanes.values() for block in blocks})
if union != [0, 2, 4, 5, 6, 7, 9, 10, 15, 16, 19, 22, 23, 26, 29, 31, 32, 33, 34, 35]:
    raise SystemExit(f"unexpected shared union: {union}")
old_prep = json.loads(old_prep_path.read_text(encoding="utf-8"))
project = Path.cwd()
code_files = [
    project / "code/research_propagation/run_dcep_sketch_ar_v37_matched20_qwen3_8b_20260923-0110.sh",
    project / "code/research_propagation/fuse_dcep_sketch_router.py",
    project / "code/research_propagation/quantize_consumer_projected.py",
    project / "code/research_propagation/compose_gptq_blocks.py",
    project / "code/research_propagation/evaluate_ppl.py",
    project / "code/research_propagation/evaluate_six_tasks.py",
]
payload = {
    "purpose": "Strict same-union six-lane DCEP/V37/control comparison",
    "method": "RAUBA-DCEP-Sketch-AR and frozen RAUBA-V37 ranking",
    "source": str(Path("/data01/datasets/Qwen3-8B").resolve()),
    "anchor": str((project / "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model").resolve()),
    "probe_json": str(probe_path.resolve()),
    "probe_json_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "psrta_probe": str(psrta_path.resolve()),
    "psrta_probe_sha256": hashlib.sha256(psrta_path.read_bytes()).hexdigest(),
    "fusion_clean_json": str(fusion_path.resolve()),
    "fusion_clean_json_sha256": hashlib.sha256(fusion_path.read_bytes()).hexdigest(),
    "lanes": lanes,
    "union_blocks": union,
    "candidate_training_blocks": len(union),
    "selection_frozen_before_candidate_training": True,
    "selection_files_written_before_candidate_training": True,
    "historical_positive_used_for_ranking": False,
    "test_metrics_used_for_selection": False,
    "anchor_effective_average_bits_reference": 5.10183759617891,
    "candidate_training": {
        "dataset": "NeelNanda/pile-10k", "seqlen": 2048, "nsamples": 32,
        "batch_size": 4, "iterations_per_block": 50, "bits": 3, "group_size": 128,
        "mode": "loq", "optimizer": "signsgd", "qdq_displacement_budget": 0.1,
    },
    "evaluation": {
        "wikitext": "test, seqlen=2048", "c4": "validation, 128 segments, seqlen=2048",
        "six_tasks": ["ARC-C", "ARC-E", "HellaSwag", "LAMBADA", "PIQA", "WinoGrande"],
    },
    "inherited_probe_preparation_cost": old_prep,
    "fusion_wall_seconds": fusion_end - fusion_start,
    "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "visible_gpu_count": 1,
    "code_sha256": {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
    "selection_frozen_at_unix": time.time(),
}
manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
(manifest_path.parent / "union_blocks.txt").write_text(",".join(map(str, union)) + "\n", encoding="utf-8")
for name, blocks in lanes.items():
    (manifest_path.parent / f"{name}_blocks.txt").write_text(",".join(map(str, blocks)) + "\n", encoding="utf-8")

# Write the lane selection files before the shared candidate optimizer starts.
# The candidate directory is intentionally a future path at this point; only
# the frozen block lists and provenance are needed for composition after the
# optimizer finishes.  A separate hash-bound manifest makes the ordering
# auditable without mutating the parent manifest after training starts.
candidate_path = (manifest_path.parent / "candidate").resolve()
selection_records = {}
for name, blocks in lanes.items():
    selection_path = manifest_path.parent / name / "selection.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_payload = {
        "anchor": str(Path(payload["anchor"]).resolve()),
        "candidate": str(candidate_path),
        "accepted_blocks": [int(block) for block in blocks],
        "selection_basis": "frozen before shared-union candidate training",
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "frozen_before_candidate_training": True,
        "test_metrics_used_for_selection": False,
        "frozen_at_unix": float(payload["selection_frozen_at_unix"]),
    }
    selection_path.write_text(
        json.dumps(selection_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    selection_records[name] = {
        "path": str(selection_path.resolve()),
        "sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "accepted_blocks": [int(block) for block in blocks],
    }
frozen_payload = {
    "method": "pretraining_selection_freeze",
    "parent_manifest": str(manifest_path.resolve()),
    "parent_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "frozen_at_unix": float(payload["selection_frozen_at_unix"]),
    "candidate_path": str(candidate_path),
    "candidate_exists_at_freeze": candidate_path.exists(),
    "lanes": selection_records,
    "selection_changes_allowed_after_freeze": False,
    "test_metrics_used_for_selection": False,
}
(manifest_path.parent / "frozen_selection_manifest.json").write_text(
    json.dumps(frozen_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps({"lanes": lanes, "union": union}, ensure_ascii=False))
PY

UNION_BLOCKS="$(tr -d '\n' < "$RUN_DIR/union_blocks.txt")"
date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "physical_gpu=$GPU_ID; concurrent_gpu_experiments=1; union_blocks=$UNION_BLOCKS"

python -u "$PROJECT_ROOT/code/research_propagation/quantize_consumer_projected.py" \
  --model "$SOURCE" --output-dir "$RUN_DIR/candidate" \
  --candidate-blocks "$UNION_BLOCKS" --mode loq --dataset NeelNanda/pile-10k \
  --bits 3 --group-size 128 --seqlen 2048 --nsamples 32 --iters 50 --batch-size 4 \
  --device-map 0 --seed 42 --last-block model.layers.35 --middle-lr 0.02 --last-lr 0.01 \
  --optimizer signsgd --enable-alg-ext --huber-delta 1.0 --temperature 0.65 \
  --lambda-fwd-kl 0.1 --anchor-strength 0.05 --qdq-displacement-budget 0.1 \
  --qdq-samples-per-layer 4096 --qdq-grid-steps 16 --qdq-metric weight \
  --lr-scheduler cosine --eta-min-ratio 0.05 --force-llm-mode \
  --export-format auto_gptq --deterministic \
  --experiment-name "$RUN_ID" >"$RUN_DIR/candidate_train.log" 2>&1

for lane in dcep_sketch_ar dcep_sketch_lcb signed_linear v37 riub_proxy local_error; do
  lane_dir="$RUN_DIR/$lane"
  python -u "$PROJECT_ROOT/code/research_propagation/compose_gptq_blocks.py" \
    --anchor "$ANCHOR" --candidate "$RUN_DIR/candidate" --selection "$lane_dir/selection.json" \
    --output-dir "$lane_dir/model" --manifest "$lane_dir/composition.json" \
    >"$lane_dir/composition.log" 2>&1
  python -u "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
    --model "$lane_dir/model" --output "$lane_dir/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
    >"$lane_dir/wikitext_ppl.log" 2>&1
  python -u "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
    --model "$lane_dir/model" --output "$lane_dir/c4_ppl_128x2048.json" \
    --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
    --seqlen 2048 --device cuda:0 --dtype bfloat16 \
    >"$lane_dir/c4_ppl.log" 2>&1
  python -u "$PROJECT_ROOT/code/research_propagation/evaluate_six_tasks.py" \
    --model "$lane_dir/model" --model-key "${RUN_ID}_${lane}" \
    --output "$lane_dir/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 \
    >"$lane_dir/six_tasks.log" 2>&1
  python "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
    --reference-model "$SOURCE" --packed-model "$lane_dir/model" \
    --method "${RUN_ID}_${lane}" --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 \
    --residual-bits 16 --output "$lane_dir/effective_bitwidth.json" \
    >"$lane_dir/effective_bitwidth.log" 2>&1
done

python - "$RUN_DIR/summary.json" "$RUN_DIR/manifest.json" "$RUN_DIR/candidate/exp_config.json" <<'PY'
import json
import sys
from pathlib import Path

summary_path, manifest_path, exp_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
summary = {"manifest": manifest, "lanes": {}}
for lane, blocks in manifest["lanes"].items():
    root = summary_path.parent / lane
    summary["lanes"][lane] = {
        "selected_blocks": blocks,
        "wikitext2_ppl": json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"],
        "c4_ppl_128x2048": json.loads((root / "c4_ppl_128x2048.json").read_text())["perplexity"],
        "six_task_macro": json.loads((root / "six_tasks_full.json").read_text())["macro_average_accuracy"],
        "effective_average_bits": json.loads((root / "effective_bitwidth.json").read_text())["packed_checkpoint"]["effective_average_bits"],
    }
summary["candidate_generation"] = json.loads(exp_path.read_text()).get("candidate_generation_cost", {})
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=2, ensure_ascii=False))

old_prep = manifest["inherited_probe_preparation_cost"]
candidate = summary["candidate_generation"]
payload = {
    "feature_extraction_seconds_reused": old_prep.get("feature_extraction_seconds"),
    "fusion_seconds_measured": manifest["fusion_wall_seconds"],
    "candidate_generation_seconds_measured": candidate.get("wall_seconds_including_load_cache_optimization_export"),
    "candidate_blocks": manifest["candidate_training_blocks"],
    "candidate_optimizer_steps": candidate.get("executed_block_steps"),
    "quality_evaluation_excluded": True,
}
payload["measured_preparation_seconds_including_reused_probe"] = sum(
    float(payload.get(key) or 0.0) for key in ("feature_extraction_seconds_reused", "fusion_seconds_measured", "candidate_generation_seconds_measured")
)
(summary_path.parent / "preparation_cost.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
