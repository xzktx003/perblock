#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="tcap_qwen3_14b_budget_controls_20260921-0815"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
CONTROL_PROBE="$PROJECT_ROOT/code/research_propagation/results/tcap_finite_resolution_qwen3_14b_20260921-0508/local_error_diagnostic_probe/probe.json"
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
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT

cd "$PROJECT_ROOT"
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$CONTROL_PROBE" && -s "$C4_ARROW" ]]
GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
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
echo "experiment=Qwen3-14B budget-matched control lanes for TCAP K=1"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; gpu_prelaunch_used_mib=$GPU_USED_MIB; gpu_prelaunch_util_pct=$GPU_UTIL_PCT; gpu_compute_pids=none"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"
echo "control_probe=$CONTROL_PROBE"
echo "candidate_policy=RIUB top-1 and V37 top-1 from frozen Qwen3-14B diagnostic; same 50-step parent budget per lane as TCAP top-1"

python - "$CONTROL_PROBE" "$PILOT_DIR/manifest.json" "$SOURCE" "$ANCHOR" <<'PY'
import json
import sys
from pathlib import Path

probe_path = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
source = str(Path(sys.argv[3]).resolve())
anchor = str(Path(sys.argv[4]).resolve())
probe = json.loads(probe_path.read_text(encoding="utf-8"))
assert probe["source"] == source
assert probe["anchor"] == anchor
summary = probe["summary"]
riub = sorted(summary, key=lambda row: (-float(row["repair_upper_bound_mean"]), int(row["block"])))[:1]
v37 = sorted(summary, key=lambda row: (-float(row["v37_acquisition_score"]), int(row["block"])))[:1]
lanes = {"riub": [int(riub[0]["block"])], "v37": [int(v37[0]["block"])]}
manifest = {
    "source": source,
    "anchor": anchor,
    "method": "Qwen3-14B budget-matched controls for low-candidate-cost TCAP",
    "control_probe": str(probe_path.resolve()),
    "candidate_budget_per_lane": 1,
    "training_steps_per_block": 50,
    "lanes": lanes,
    "selection_basis": {
        "riub": "highest repair_upper_bound_mean, then block index",
        "v37": "highest v37_acquisition_score, then block index",
    },
    "frozen_scores": {
        "riub": {"block": lanes["riub"][0], "repair_upper_bound_mean": float(riub[0]["repair_upper_bound_mean"])},
        "v37": {"block": lanes["v37"][0], "v37_acquisition_score": float(v37[0]["v37_acquisition_score"])},
    },
}
manifest_path.parent.mkdir(parents=True, exist_ok=True)
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("frozen_control_lanes=" + json.dumps(lanes, sort_keys=True))
print("frozen_scores=" + json.dumps(manifest["frozen_scores"], sort_keys=True))
PY

train_lane() {
  local lane="$1"
  local blocks="$2"
  python -u code/research_propagation/quantize_consumer_projected.py \
    --model "$SOURCE" \
    --output-dir "$PILOT_DIR/$lane/candidate" \
    --candidate-blocks "$blocks" \
    --mode loq \
    --dataset NeelNanda/pile-10k \
    --bits 3 \
    --group-size 128 \
    --seqlen 2048 \
    --nsamples 32 \
    --iters 50 \
    --batch-size 4 \
    --device-map 0 \
    --seed 42 \
    --last-block model.layers.39 \
    --middle-lr 0.02 \
    --last-lr 0.01 \
    --optimizer signsgd \
    --enable-alg-ext \
    --huber-delta 1.0 \
    --temperature 0.65 \
    --lambda-fwd-kl 0.1 \
    --anchor-strength 0.05 \
    --qdq-displacement-budget 0.1 \
    --qdq-samples-per-layer 4096 \
    --qdq-grid-steps 16 \
    --lr-scheduler cosine \
    --eta-min-ratio 0.05 \
    --force-llm-mode \
    --export-format auto_gptq \
    --deterministic \
    --experiment-name "tcap_qwen3_14b_control_${lane}"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" \
    --candidate "$PILOT_DIR/$lane/candidate" \
    --selection "$PILOT_DIR/$lane/selection.json" \
    --output-dir "$PILOT_DIR/$lane/combined" \
    --manifest "$PILOT_DIR/$lane/combination_manifest.json"
}

RIUB_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["lanes"]["riub"])))' "$PILOT_DIR/manifest.json")"
V37_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["lanes"]["v37"])))' "$PILOT_DIR/manifest.json")"
train_lane riub "$RIUB_BLOCKS"
train_lane v37 "$V37_BLOCKS"

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$PILOT_DIR/selection_finite_resolution" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

for lane in riub v37; do
  SELECTION="$PILOT_DIR/selection_finite_resolution/${lane}_selection.json"
  ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["accepted_blocks"])))' "$SELECTION")"
  if [[ -z "$ACCEPTED_BLOCKS" ]]; then
    echo "lane=$lane quality_evaluation=skipped; reason=CIRS accepted no block; final behavior remains exact AutoRound anchor"
    continue
  fi

  FINAL_DIR="$RUN_DIR/final/$lane"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" \
    --candidate "$PILOT_DIR/$lane/combined" \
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
    --model-key "tcap_qwen3_14b_control_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" \
    --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 \
    --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" \
    --packed-model "$FINAL_MODEL" \
    --method "Qwen3-14B-control-${lane}-W3" \
    --bits 3 \
    --group-size 128 \
    --scale-bits 16 \
    --zero-bits 0 \
    --output "$FINAL_DIR/effective_bitwidth.json"
done

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
