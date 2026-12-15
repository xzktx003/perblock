#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_sketch_ar_quality_qwen3_8b_20260922-1755"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
FUSION_JSON="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_ar_qwen3_8b_gate0_20260922-175022/fused.json"
SELECTED_BLOCKS="33,29,16,26,34,22"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

SELECTED_BLOCKS="$(python - "$FUSION_JSON" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
blocks = payload.get("selected_blocks")
if not isinstance(blocks, list) or len(blocks) != 6:
    raise SystemExit("fusion JSON must contain exactly six selected_blocks")
blocks = [int(block) for block in blocks]
if len(set(blocks)) != len(blocks) or any(block < 0 or block >= 36 for block in blocks):
    raise SystemExit(f"invalid fused block list: {blocks}")
print(",".join(str(block) for block in blocks))
PY
)"
export DCEP_SELECTED_BLOCKS="$SELECTED_BLOCKS"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$FUSION_JSON" && -s "$C4_ARROW" ]]
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python - "$RUN_DIR/run_protocol.json" <<'PY'
import hashlib
import json
import os
import sys
import time
from pathlib import Path

output = Path(sys.argv[1])
project = Path.cwd()
fusion = project / "code/research_propagation/results/dcep_sketch_ar_qwen3_8b_gate0_20260922-175022/fused.json"
code_files = [
    project / "code/research_propagation/run_dcep_sketch_ar_quality_qwen3_8b_20260922-1755.sh",
    project / "code/research_propagation/quantize_consumer_projected.py",
    project / "code/research_propagation/compose_gptq_blocks.py",
    project / "code/research_propagation/evaluate_ppl.py",
    project / "code/research_propagation/evaluate_six_tasks.py",
]
payload = {
    "purpose": "Exploratory quality validation of a frozen DCEP-Sketch-AR block set",
    "method": "RAUBA-DCEP-Sketch-AR-rank-fusion",
    "source": "/data01/datasets/Qwen3-8B",
    "anchor": str((project / "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model").resolve()),
    "fusion_json": str(fusion.resolve()),
    "fusion_json_sha256": hashlib.sha256(fusion.read_bytes()).hexdigest(),
    "selected_blocks": [int(value) for value in os.environ["DCEP_SELECTED_BLOCKS"].split(",")],
    "selection_frozen_before_candidate_training": True,
    "train_only_selection": True,
    "anchor_effective_average_bits_reference": 5.101838,
    "quantization": {"bits": 3, "group_size": 128, "export_format": "auto_gptq"},
    "candidate_training": {
        "dataset": "NeelNanda/pile-10k", "seqlen": 2048, "nsamples": 32,
        "batch_size": 4, "iterations_per_selected_block": 50,
        "mode": "loq", "optimizer": "signsgd", "seed": 42,
        "qdq_displacement_budget": 0.1, "qdq_metric": "weight",
        "qdq_samples_per_layer": 4096, "qdq_grid_steps": 16,
    },
    "evaluation": {
        "wikitext": "test, seqlen=2048",
        "c4": "validation, 128 segments, seqlen=2048",
        "six_tasks": ["ARC-C", "ARC-E", "HellaSwag", "LAMBADA", "PIQA", "WinoGrande"],
        "test_metrics_used_for_selection": False,
    },
    "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "visible_gpu_count": 1,
    "code_sha256": {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest() for path in code_files},
    "started_at_unix": time.time(),
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

python - "$ANCHOR" <<'PY'
import json
import sys
from pathlib import Path

anchor = Path(sys.argv[1]).resolve()
bits_path = anchor.parent / "effective_bitwidth.json"
payload = json.loads(bits_path.read_text(encoding="utf-8"))
actual = float(payload["packed_checkpoint"]["effective_average_bits"])
if abs(actual - 5.10183759617891) > 1e-6:
    raise SystemExit(f"unexpected anchor effective average bits: {actual}")
print(f"anchor_effective_average_bits={actual:.12f}")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "physical_gpu=$GPU_ID; concurrent_gpu_experiments=1; selected_blocks=$SELECTED_BLOCKS"

python -u "$PROJECT_ROOT/code/research_propagation/quantize_consumer_projected.py" \
  --model "$SOURCE" --output-dir "$RUN_DIR/candidate" \
  --candidate-blocks "$SELECTED_BLOCKS" --mode loq --dataset NeelNanda/pile-10k \
  --bits 3 --group-size 128 --seqlen 2048 --nsamples 32 --iters 50 --batch-size 4 \
  --device-map 0 --seed 42 --last-block model.layers.35 --middle-lr 0.02 --last-lr 0.01 \
  --optimizer signsgd --enable-alg-ext --huber-delta 1.0 --temperature 0.65 \
  --lambda-fwd-kl 0.1 --anchor-strength 0.05 --qdq-displacement-budget 0.1 \
  --qdq-samples-per-layer 4096 --qdq-grid-steps 16 --qdq-metric weight \
  --lr-scheduler cosine --eta-min-ratio 0.05 --force-llm-mode \
  --export-format auto_gptq --deterministic \
  --experiment-name "$RUN_ID" >"$RUN_DIR/candidate_train.log" 2>&1

python - "$RUN_DIR/selection.json" "$RUN_DIR/candidate" "$ANCHOR" "$FUSION_JSON" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

output, candidate, anchor, fusion = map(Path, sys.argv[1:])
payload = {
    "anchor": str(anchor.resolve()),
    "candidate": str(candidate.resolve()),
    "accepted_blocks": [int(value) for value in os.environ["DCEP_SELECTED_BLOCKS"].split(",")],
    "selection_basis": "frozen CPU-only DCEP-Sketch-AR rank fusion; no test/held-out feedback",
    "source_fusion_json": str(fusion.resolve()),
    "source_fusion_json_sha256": hashlib.sha256(fusion.read_bytes()).hexdigest(),
    "frozen_before_candidate_training": True,
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

python -u "$PROJECT_ROOT/code/research_propagation/compose_gptq_blocks.py" \
  --anchor "$ANCHOR" --candidate "$RUN_DIR/candidate" --selection "$RUN_DIR/selection.json" \
  --output-dir "$RUN_DIR/model" --manifest "$RUN_DIR/composition.json" \
  >"$RUN_DIR/composition.log" 2>&1

python -u "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$RUN_DIR/model" --output "$RUN_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  >"$RUN_DIR/wikitext_ppl.log" 2>&1
python -u "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$RUN_DIR/model" --output "$RUN_DIR/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  >"$RUN_DIR/c4_ppl.log" 2>&1
python -u "$PROJECT_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$RUN_DIR/model" --model-key "$RUN_ID" --output "$RUN_DIR/six_tasks_full.json" \
  --device cuda:0 --dtype bfloat16 --batch-size 8 \
  >"$RUN_DIR/six_tasks.log" 2>&1
python "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE" --packed-model "$RUN_DIR/model" \
  --method "$RUN_ID" --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 \
  --residual-bits 16 --output "$RUN_DIR/effective_bitwidth.json" \
  >"$RUN_DIR/effective_bitwidth.log" 2>&1

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
