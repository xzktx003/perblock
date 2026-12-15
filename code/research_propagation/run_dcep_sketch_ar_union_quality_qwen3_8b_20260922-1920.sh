#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_sketch_ar_union_quality_qwen3_8b_20260922-1920"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
PROBE_JSON="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_8b_gate0_20260922-1738/probe.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$PROBE_JSON" && -s "$C4_ARROW" ]]
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python "$PROJECT_ROOT/code/research_propagation/fuse_dcep_sketch_router.py" \
  --input "$PROBE_JSON" --output "$RUN_DIR/fusion_clean.json" --selected-count 6 \
  >"$RUN_DIR/fusion.log" 2>&1

python - "$RUN_DIR/manifest.json" "$RUN_DIR/fusion_clean.json" "$PROBE_JSON" <<'PY'
import hashlib
import json
import os
import sys
import time
from pathlib import Path

manifest_path, fusion_path, probe_path = map(Path, sys.argv[1:])
fusion = json.loads(fusion_path.read_text(encoding="utf-8"))
probe = json.loads(probe_path.read_text(encoding="utf-8"))
lanes = {
    "dcep_sketch_ar": [int(x) for x in fusion["selected_blocks"]],
    "dcep_sketch_lcb": [int(x) for x in probe["selected_blocks"]],
    "signed_linear": [int(x) for x in probe["controls"]["signed_linear"]],
    "local_error": [int(x) for x in probe["controls"]["local_error"]],
    "riub_proxy": [int(x) for x in probe["controls"]["riub_proxy"]],
}
if any(len(v) != 6 or len(set(v)) != 6 for v in lanes.values()):
    raise SystemExit(f"all lanes must contain six unique blocks: {lanes}")
union = sorted({block for blocks in lanes.values() for block in blocks})
if len(union) != 17:
    raise SystemExit(f"expected 17-block union, got {len(union)}: {union}")
project = Path.cwd()
code_files = [
    project / "code/research_propagation/run_dcep_sketch_ar_union_quality_qwen3_8b_20260922-1920.sh",
    project / "code/research_propagation/fuse_dcep_sketch_router.py",
    project / "code/research_propagation/quantize_consumer_projected.py",
    project / "code/research_propagation/compose_gptq_blocks.py",
    project / "code/research_propagation/evaluate_ppl.py",
    project / "code/research_propagation/evaluate_six_tasks.py",
]
payload = {
    "purpose": "Matched selector quality comparison with one shared union candidate pool",
    "method": "RAUBA-DCEP-Sketch-AR versus frozen train-only controls",
    "source": "/data01/datasets/Qwen3-8B",
    "anchor": str((project / "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model").resolve()),
    "probe_json": str(probe_path.resolve()),
    "probe_json_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "fusion_clean_json": str(fusion_path.resolve()),
    "fusion_clean_json_sha256": hashlib.sha256(fusion_path.read_bytes()).hexdigest(),
    "lanes": lanes,
    "union_blocks": union,
    "candidate_training_blocks": len(union),
    "selection_frozen_before_candidate_training": True,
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
    "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "visible_gpu_count": 1,
    "code_sha256": {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
    "started_at_unix": time.time(),
}
manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
(manifest_path.parent / "union_blocks.txt").write_text(",".join(map(str, union)) + "\n", encoding="utf-8")
for name, blocks in lanes.items():
    (manifest_path.parent / f"{name}_blocks.txt").write_text(",".join(map(str, blocks)) + "\n", encoding="utf-8")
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

for lane in dcep_sketch_ar dcep_sketch_lcb signed_linear local_error riub_proxy; do
  lane_dir="$RUN_DIR/$lane"
  mkdir -p "$lane_dir"
  blocks="$(tr -d '\n' < "$RUN_DIR/${lane}_blocks.txt")"
  export LANE_BLOCKS="$blocks"
  python - "$lane_dir/selection.json" "$RUN_DIR/candidate" "$ANCHOR" "$RUN_DIR/fusion_clean.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

output, candidate, anchor, fusion = map(Path, sys.argv[1:])
blocks = [int(value) for value in os.environ["LANE_BLOCKS"].split(",")]
payload = {
    "anchor": str(anchor.resolve()),
    "candidate": str(candidate.resolve()),
    "accepted_blocks": blocks,
    "selection_basis": "frozen before union candidate training",
    "source_fusion_clean_json": str(fusion.resolve()),
    "source_fusion_clean_json_sha256": hashlib.sha256(fusion.read_bytes()).hexdigest(),
    "frozen_before_candidate_training": True,
    "historical_positive_used_for_ranking": False,
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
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

python - "$RUN_DIR/summary.json" "$RUN_DIR/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

output, manifest_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
summary = {"manifest": manifest, "lanes": {}}
for lane in manifest["lanes"]:
    root = output.parent / lane
    summary["lanes"][lane] = {
        "selected_blocks": manifest["lanes"][lane],
        "wikitext2_ppl": json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"],
        "c4_ppl_128x2048": json.loads((root / "c4_ppl_128x2048.json").read_text())["perplexity"],
        "six_task_macro": json.loads((root / "six_tasks_full.json").read_text())["macro_average_accuracy"],
        "effective_average_bits": json.loads((root / "effective_bitwidth.json").read_text())["packed_checkpoint"]["effective_average_bits"],
    }
output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
