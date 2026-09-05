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
SOURCE_SELECTION="$BASE_ROOT/qwen3_4b_w3_interaction_risk_stratified_8x24_20260905/interaction_risk_selection.json"
RESULT_ROOT="$BASE_ROOT/qwen3_4b_w3_finite_resolution_cirs_20260906"
MODEL_DIR="$RESULT_ROOT/model"
SELECTION="$RESULT_ROOT/finite_resolution_selection.json"
START_UNIX=$(date +%s)

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in "$SOURCE_MODEL/config.json" "$ANCHOR/config.json" "$CANDIDATE/config.json" "$SOURCE_SELECTION"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done
mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python "$SCRIPT_DIR/certify_finite_resolution_risk.py" \
  --input "$SOURCE_SELECTION" --output "$SELECTION" \
  --confidence-delta 0.05 --margin-cap 4.0 --min-nll-improvement 1e-5 \
  >"$RESULT_ROOT/certification.log" 2>&1

python "$SCRIPT_DIR/compose_gptq_blocks.py" \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" --selection "$SELECTION" \
  --output-dir "$MODEL_DIR" --manifest "$RESULT_ROOT/composition.json" \
  >"$RESULT_ROOT/composition.log" 2>&1

python "$SCRIPT_DIR/evaluate_ppl.py" --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" --seqlen 2048 --split test \
  --device cuda:0 --dtype bfloat16 >"$RESULT_ROOT/ppl.log" 2>&1

python "$SCRIPT_DIR/evaluate_six_tasks.py" --model "$MODEL_DIR" \
  --model-key qwen3_4b_w3_finite_resolution_cirs \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 8 >"$RESULT_ROOT/six_tasks.log" 2>&1

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" --method FiniteResolution-CIRS-W3A16-G128 \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --packed-model "$MODEL_DIR" --output "$RESULT_ROOT/effective_bitwidth.json" \
  >"$RESULT_ROOT/effective_bitwidth.log" 2>&1

END_UNIX=$(date +%s)
python - "$RESULT_ROOT" "$DPRQ_ROOT" "$START_UNIX" "$END_UNIX" <<'PY'
import json, math, sys
from pathlib import Path
root, dprq = map(Path, sys.argv[1:3]); start, end = map(int, sys.argv[3:5])
selection=json.loads((root/'finite_resolution_selection.json').read_text())
ppl=float(json.loads((root/'wikitext2_ppl_full.json').read_text())['perplexity'])
tasks=json.loads((root/'six_tasks_full.json').read_text()); macro=float(tasks['macro_average_accuracy'])
bits=json.loads((root/'effective_bitwidth.json').read_text()); actual=float(bits['packed_checkpoint']['effective_average_bits'])
dp=float(json.loads((dprq/'wikitext2_ppl_full.json').read_text())['perplexity'])
dm=float(json.loads((dprq/'six_tasks_full.json').read_text())['macro_average_accuracy'])
if not math.isfinite(ppl) or not tasks.get('complete'): raise SystemExit('incomplete evaluation')
gate={'accepted_blocks':selection['accepted_blocks'],'ppl':ppl,'six_task_macro':macro,'actual_average_bits':actual,'dprq_ppl':dp,'dprq_macro':dm,'ppl_relative_improvement':1-ppl/dp,'macro_change_percentage_points':100*(macro-dm),'strict_dual_metric_win':ppl<dp and macro>dm,'elapsed_seconds':end-start}
(root/'quality_gate.json').write_text(json.dumps(gate,indent=2)+'\n'); print(json.dumps(gate,indent=2))
PY
