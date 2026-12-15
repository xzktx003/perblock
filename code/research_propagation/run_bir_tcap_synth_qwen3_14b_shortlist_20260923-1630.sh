#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN_ID="${RUN_ID_OVERRIDE:-bir_tcap_synth_qwen3_14b_shortlist_20260923-1630}"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
PREFILTER_DIR="$PILOT_DIR/bir_prefilter"
TCAP_DIR="$PILOT_DIR/tcap_prefilter"
SELECTION_DIR="$PILOT_DIR/selection_finite_resolution"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
BIR_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_bir_qwen3_14b_matched6_risk_20260923-1530/bir_probe.json"
HISTORICAL_PROBE="$PROJECT_ROOT/code/research_propagation/results/tcap_finite_resolution_qwen3_14b_20260921-0508/tcap_probe.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
REPORT="$PROJECT_ROOT/report/${REPORT_NAME:-bir_tcap_synth_qwen3_14b_shortlist_result_20260923-1630.md}"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" && -s "$BIR_PROBE" && -s "$HISTORICAL_PROBE" && -s "$C4_ARROW" ]]
mkdir -p "$PREFILTER_DIR" "$TCAP_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || { echo "GPU preflight failed" >&2; exit 74; }
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU preflight found compute PIDs: $GPU_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
PY

python -u "$PROJECT_ROOT/code/research_propagation/select_bir_tcap_prefilter.py" \
  --probe "$BIR_PROBE" --output "$PREFILTER_DIR/selection.json" --shortlist-size 20
SHORTLIST="$(python - "$PREFILTER_DIR/selection.json" <<'PY'
import json
import sys
print(",".join(str(x) for x in sorted(json.load(open(sys.argv[1]))["selected_blocks"])))
PY
)"
python - "$PREFILTER_DIR/selection.json" "$HISTORICAL_PROBE" <<'PY'
import json
import sys
sel = json.load(open(sys.argv[1]))
hist = json.load(open(sys.argv[2]))
expected = {int(x) for x in hist["selected_blocks"]}
missing = sorted(expected - set(sel["selected_blocks"]))
if missing:
    raise SystemExit(f"BIR shortlist misses historical TCAP candidates: {missing}")
print("shortlist_contains_historical_tcap_top4=true")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=$RUN_ID; physical_gpu=$GPU_ID; concurrent_gpu_experiments=1; shortlist=$SHORTLIST"
python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$TCAP_DIR/probe.json" \
  --blocks "$SHORTLIST" --segments 4 --seqlen 2048 --k 4 --bits 3 --group-size 128 \
  --trust-remote-code --materialize-selected-candidate-root "$TCAP_DIR/combined" \
  >"$TCAP_DIR/probe.log" 2>&1

python "$PROJECT_ROOT/code/research_propagation/prepare_bir_tcap_synth_pilot.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --bir-probe "$BIR_PROBE" \
  --historical-probe "$HISTORICAL_PROBE" --prefilter "$PREFILTER_DIR/selection.json" \
  --tcap-probe "$TCAP_DIR/probe.json" --candidate "$TCAP_DIR/combined" \
  --pilot-dir "$PILOT_DIR"
python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution --confidence-delta 0.05 \
  >"$RUN_DIR/cirs.log" 2>&1
ACCEPTED_COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("accepted_blocks",[])))' "$SELECTION_DIR/tcap_prefilter_selection.json")"
if [[ "$ACCEPTED_COUNT" -eq 0 ]]; then
  echo "quality_evaluation=skipped; reason=CIRS rejected shortlist candidate"
  exit 0
fi

FINAL_DIR="$RUN_DIR/final"
FINAL_MODEL="$FINAL_DIR/model"
mkdir -p "$FINAL_DIR"
python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" --candidate "$TCAP_DIR/combined" \
  --selection "$SELECTION_DIR/tcap_prefilter_selection.json" \
  --output-dir "$FINAL_MODEL" --manifest "$FINAL_DIR/composition_manifest.json"
python -u -m research_propagation.evaluate_ppl --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/wikitext2_ppl_full.json" --dataset wikitext2 --split test \
  --seqlen 2048 --dtype bfloat16
python -u -m research_propagation.evaluate_ppl --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/c4_ppl_128x2048.json" --dataset c4 --c4-arrow "$C4_ARROW" \
  --split validation --max-samples 128 --seqlen 2048 --dtype bfloat16
python -u -m research_propagation.evaluate_six_tasks --model "$FINAL_MODEL" \
  --model-key "$RUN_ID" --output "$FINAL_DIR/six_tasks_full.json" \
  --samples-dir "$FINAL_DIR/samples" --batch-size 8 --dtype bfloat16 --trust-remote-code
python code/public_baselines/audit_effective_bitwidth.py --reference-model "$SOURCE" \
  --packed-model "$TCAP_DIR/combined" --method "$RUN_ID-candidate" --bits 3 \
  --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --output "$FINAL_DIR/candidate_effective_bitwidth.json"
python code/public_baselines/audit_effective_bitwidth.py --reference-model "$SOURCE" \
  --packed-model "$FINAL_MODEL" --method "$RUN_ID" --bits 3 --group-size 128 \
  --scale-bits 16 --zero-bits 0 --residual-bits 16 --output "$FINAL_DIR/effective_bitwidth.json"
python "$PROJECT_ROOT/code/research_propagation/summarize_bir_tcap_synth.py" \
  --run-dir "$RUN_DIR" --anchor-root "$ANCHOR_ROOT" --report "$REPORT"
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
