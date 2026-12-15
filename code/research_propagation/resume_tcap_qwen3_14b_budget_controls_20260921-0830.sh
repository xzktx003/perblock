#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="tcap_qwen3_14b_budget_controls_20260921-0815"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
LOG_FILE="$RUN_DIR/resume_console_20260921-0830.log"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"

finish_audit() {
  local exit_code="$?"
  local finish_local
  trap - EXIT
  finish_local="$(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "resume_exit_code=$exit_code"
  echo "resume_finish_local=$finish_local"
  exit "$exit_code"
}

[[ -s "$PILOT_DIR/manifest.json" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]]
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]]

date '+resume_start_local=%Y-%m-%dT%H:%M:%S%z'
echo "resume_experiment=Qwen3-14B budget-matched control lanes"
echo "physical_gpu=$PHYSICAL_GPU; gpu_bus_id=$GPU_BUS_ID; concurrent_gpu_experiments=1; gpu_prelaunch_used_mib=$GPU_USED_MIB; gpu_prelaunch_util_pct=$GPU_UTIL_PCT"

lane_blocks() {
  local lane="$1"
  python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["lanes"][sys.argv[2]])))' "$PILOT_DIR/manifest.json" "$lane"
}

write_selection() {
  local lane="$1"
  local blocks="$2"
  python - "$PILOT_DIR/$lane/selection.json" "$lane" "$blocks" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
lane = sys.argv[2]
blocks = [int(x) for x in sys.argv[3].split(",") if x]
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({
    "accepted_blocks": blocks,
    "selection_basis": f"frozen {lane} top-1 control before held-out evaluation",
}, indent=2) + "\n", encoding="utf-8")
print(f"selection_written lane={lane} blocks={blocks}")
PY
}

train_lane_if_missing() {
  local lane="$1"
  local blocks="$2"
  if [[ -s "$PILOT_DIR/$lane/candidate/config.json" && -s "$PILOT_DIR/$lane/candidate/model.safetensors.index.json" ]]; then
    echo "lane=$lane train=skipped; reason=existing_candidate"
    return
  fi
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
}

compose_lane_if_missing() {
  local lane="$1"
  if [[ -s "$PILOT_DIR/$lane/combined/config.json" && -s "$PILOT_DIR/$lane/combined/model.safetensors.index.json" ]]; then
    echo "lane=$lane compose=skipped; reason=existing_combined"
    return
  fi
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" \
    --candidate "$PILOT_DIR/$lane/candidate" \
    --selection "$PILOT_DIR/$lane/selection.json" \
    --output-dir "$PILOT_DIR/$lane/combined" \
    --manifest "$PILOT_DIR/$lane/combination_manifest.json"
}

for lane in riub v37; do
  blocks="$(lane_blocks "$lane")"
  write_selection "$lane" "$blocks"
  train_lane_if_missing "$lane" "$blocks"
  compose_lane_if_missing "$lane"
done

if [[ ! -e "$PILOT_DIR/selection_finite_resolution" ]]; then
  python -u -m research_propagation.select_sparse_pilot \
    --pilot "$PILOT_DIR" \
    --output-dir "$PILOT_DIR/selection_finite_resolution" \
    --gate-mode finite_resolution \
    --confidence-delta 0.05
else
  echo "finite_resolution_selection=skipped; reason=existing_output_dir"
fi

for lane in riub v37; do
  SELECTION="$PILOT_DIR/selection_finite_resolution/${lane}_selection.json"
  ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["accepted_blocks"])))' "$SELECTION")"
  if [[ -z "$ACCEPTED_BLOCKS" ]]; then
    echo "lane=$lane quality_evaluation=skipped; reason=CIRS accepted no block; final behavior remains exact AutoRound anchor"
    continue
  fi

  FINAL_DIR="$RUN_DIR/final/$lane"
  FINAL_MODEL="$FINAL_DIR/model"
  if [[ ! -s "$FINAL_MODEL/config.json" ]]; then
    mkdir -p "$FINAL_DIR"
    python -m research_propagation.compose_gptq_blocks \
      --anchor "$ANCHOR" \
      --candidate "$PILOT_DIR/$lane/combined" \
      --selection "$SELECTION" \
      --output-dir "$FINAL_MODEL" \
      --manifest "$FINAL_DIR/composition_manifest.json"
  fi
  [[ -s "$FINAL_DIR/wikitext2_ppl_full.json" ]] || python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" \
    --output "$FINAL_DIR/wikitext2_ppl_full.json" \
    --dataset wikitext2 \
    --split test \
    --seqlen 2048 \
    --dtype bfloat16
  [[ -s "$FINAL_DIR/c4_ppl_128x2048.json" ]] || python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" \
    --output "$FINAL_DIR/c4_ppl_128x2048.json" \
    --dataset c4 \
    --c4-arrow "$C4_ARROW" \
    --split validation \
    --max-samples 128 \
    --seqlen 2048 \
    --dtype bfloat16
  [[ -s "$FINAL_DIR/six_tasks_full.json" ]] || python -u -m research_propagation.evaluate_six_tasks \
    --model "$FINAL_MODEL" \
    --model-key "tcap_qwen3_14b_control_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" \
    --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 \
    --dtype bfloat16
  [[ -s "$FINAL_DIR/effective_bitwidth.json" ]] || python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" \
    --packed-model "$FINAL_MODEL" \
    --method "Qwen3-14B-control-${lane}-W3" \
    --bits 3 \
    --group-size 128 \
    --scale-bits 16 \
    --zero-bits 0 \
    --output "$FINAL_DIR/effective_bitwidth.json"
done

date '+resume_finish_local_success=%Y-%m-%dT%H:%M:%S%z'
