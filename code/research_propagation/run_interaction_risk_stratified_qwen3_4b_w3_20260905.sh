#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_ROOT="$SCRIPT_DIR/results"
SOURCE_MODEL=/data01/datasets/Qwen3-4B-Instruct-2507
ANCHOR="$BASE_ROOT/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
CANDIDATE="$BASE_ROOT/qwen3_4b_w3_qdq_full_128x2048_i200_20260825/model"
DPRQ_ROOT="$BASE_ROOT/qwen3_4b_w3_full_budget_bihcba_20260825"
CACHE="$BASE_ROOT/qwen3_4b_w3_interaction_risk_8x24_20260905/interaction_risk_selection.json"
RESULT_ROOT="$BASE_ROOT/qwen3_4b_w3_interaction_risk_stratified_8x24_20260905"
MODEL_DIR="$RESULT_ROOT/model"
SELECTION="$RESULT_ROOT/interaction_risk_selection.json"
START_UNIX=$(date +%s)

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in \
  "$SOURCE_MODEL/config.json" \
  "$ANCHOR/config.json" \
  "$CANDIDATE/config.json" \
  "$CACHE" \
  "$DPRQ_ROOT/wikitext2_ppl_full.json" \
  "$DPRQ_ROOT/six_tasks_full.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$GPU_ID" "$CACHE" <<'PY'
import json
import sys
from pathlib import Path

output, gpu, cache = sys.argv[1:]
payload = {
    "purpose": "test cardinality-stratified exact validation of the CIRS quadratic set model",
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "quantization": "W3A16, asymmetric, group_size=128",
    "screen": "WikiText-2 validation segments 0:8",
    "certification": "WikiText-2 validation segments 8:32",
    "test_metrics_used_for_selection": False,
    "controlled_change": "allocate exact checks round-robin across set cardinalities instead of global predicted rank",
    "reused_measurements": cache,
    "repeated_singleton_or_pair_forwards": 0,
    "search": {"shortlist": 36, "max_set_size": 12, "beam_width": 256, "exact_screen_candidates": 36},
    "gates": {"min_nll_improvement": 1e-5, "max_margin_regression": 0.0, "max_confident_flip_increase": 0},
    "seqlen": 2048,
    "seed_ablation": False,
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/select_interaction_risk_blocks.py" \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --teacher "$SOURCE_MODEL" \
  --output-dir "$MODEL_DIR" \
  --selection-output "$SELECTION" \
  --interaction-cache "$CACHE" \
  --seqlen 2048 \
  --screen-segments 8 \
  --certification-segments 24 \
  --shortlist-size 36 \
  --max-set-size 12 \
  --beam-width 256 \
  --exact-screen-candidates 36 \
  --min-nll-improvement 1e-5 \
  --max-margin-violation-regression 0 \
  --max-confident-flip-increase 0 \
  --device cuda:0 \
  --dtype bfloat16 \
  >"$RESULT_ROOT/selection.log" 2>&1

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  >"$RESULT_ROOT/ppl.log" 2>&1

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key qwen3_4b_w3_interaction_risk_stratified \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 --dtype bfloat16 --batch-size 8 \
  >"$RESULT_ROOT/six_tasks.log" 2>&1

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method CIRS-Stratified-W3A16-G128-asymmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  >"$RESULT_ROOT/effective_bitwidth.log" 2>&1

END_UNIX=$(date +%s)
python - \
  "$RESULT_ROOT/run_protocol.json" "$SELECTION" \
  "$RESULT_ROOT/wikitext2_ppl_full.json" "$RESULT_ROOT/six_tasks_full.json" \
  "$RESULT_ROOT/effective_bitwidth.json" \
  "$DPRQ_ROOT/wikitext2_ppl_full.json" "$DPRQ_ROOT/six_tasks_full.json" \
  "$START_UNIX" "$END_UNIX" <<'PY'
import json
import math
import sys
from pathlib import Path

protocol_path, selection_path, ppl_path, tasks_path, bits_path, dprq_ppl_path, dprq_tasks_path = map(Path, sys.argv[1:8])
start, end = map(int, sys.argv[8:10])
protocol = json.loads(protocol_path.read_text())
selection = json.loads(selection_path.read_text())
ppl = float(json.loads(ppl_path.read_text())["perplexity"])
tasks = json.loads(tasks_path.read_text())
bits = json.loads(bits_path.read_text())
dprq_ppl = float(json.loads(dprq_ppl_path.read_text())["perplexity"])
dprq_macro = float(json.loads(dprq_tasks_path.read_text())["macro_average_accuracy"])
macro = float(tasks["macro_average_accuracy"])
actual_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
algorithmic_bits = float(bits["algorithmic"]["effective_average_bits"])
if not math.isfinite(ppl) or not tasks.get("complete"):
    raise SystemExit("incomplete test evaluation")
if abs(actual_bits - algorithmic_bits) > 1e-12:
    raise SystemExit("packed payload does not match algorithmic bit audit")
gate = {
    "comparison": "stratified CIRS versus V15 DPRQ",
    "cirs": {"ppl": ppl, "six_task_macro": macro, "actual_average_bits": actual_bits},
    "dprq": {"ppl": dprq_ppl, "six_task_macro": dprq_macro},
    "ppl_relative_improvement": 1.0 - ppl / dprq_ppl,
    "macro_change_percentage_points": 100.0 * (macro - dprq_macro),
    "strict_dual_metric_win": ppl < dprq_ppl and macro > dprq_macro,
}
(protocol_path.parent / "quality_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
protocol.update({
    "accepted_blocks": selection["accepted_blocks"],
    "proposed_blocks": selection["proposed_blocks"],
    "certification_gate": selection["certification_gate"],
    "quality_gate": gate,
    "elapsed_seconds": end - start,
    "completed": True,
})
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
print(json.dumps(gate, indent=2))
PY
