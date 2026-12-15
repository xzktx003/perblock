#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_qwen3_14b_k6_quality_20260923-1040"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_14b_gate0_20260923-0830/probe.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
REPORT="$PROJECT_ROOT/report/dcep_qwen3_14b_k6_quality_result_20260923-1040.md"
SELECTED_BLOCKS="35,0,2,12,5,10"
TRAIN_BLOCKS="0,2,5,10,12,35"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" && -s "$PROBE" && -s "$C4_ARROW" ]]
mkdir -p "$RUN_DIR/dcep"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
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

python "$PROJECT_ROOT/code/research_propagation/freeze_single_selection_manifest.py" \
  --run-dir "$RUN_DIR" --source "$SOURCE" --anchor "$ANCHOR" --probe "$PROBE" \
  --blocks "$SELECTED_BLOCKS" --gpu "$GPU_ID" --gpu-bus "$GPU_BUS_ID" \
  --gpu-memory-mib "$GPU_USED_MIB" --gpu-utilization-pct "$GPU_UTIL_PCT"

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=$RUN_ID; physical_gpu=$GPU_ID; concurrent_gpu_experiments=1; selected=$SELECTED_BLOCKS; train_union=$TRAIN_BLOCKS"
python -u "$PROJECT_ROOT/code/research_propagation/quantize_consumer_projected.py" \
  --model "$SOURCE" --output-dir "$RUN_DIR/candidate" --candidate-blocks "$TRAIN_BLOCKS" \
  --mode loq --dataset NeelNanda/pile-10k --bits 3 --group-size 128 --seqlen 2048 \
  --nsamples 32 --iters 50 --batch-size 4 --device-map 0 --seed 42 \
  --last-block model.layers.39 --middle-lr 0.02 --last-lr 0.01 --optimizer signsgd \
  --enable-alg-ext --huber-delta 1.0 --temperature 0.65 --lambda-fwd-kl 0.1 \
  --anchor-strength 0.05 --qdq-displacement-budget 0.1 --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 --qdq-metric weight --lr-scheduler cosine --eta-min-ratio 0.05 \
  --force-llm-mode --export-format auto_gptq --deterministic \
  --experiment-name "$RUN_ID" >"$RUN_DIR/candidate_train.log" 2>&1

python -u "$PROJECT_ROOT/code/research_propagation/compose_gptq_blocks.py" \
  --anchor "$ANCHOR" --candidate "$RUN_DIR/candidate" --selection "$RUN_DIR/dcep/selection.json" \
  --output-dir "$RUN_DIR/dcep/model" --manifest "$RUN_DIR/dcep/composition.json" \
  >"$RUN_DIR/dcep/composition.log" 2>&1
python -u "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$RUN_DIR/dcep/model" --output "$RUN_DIR/dcep/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  >"$RUN_DIR/dcep/wikitext_ppl.log" 2>&1
python -u "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$RUN_DIR/dcep/model" --output "$RUN_DIR/dcep/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 --seqlen 2048 \
  --device cuda:0 --dtype bfloat16 >"$RUN_DIR/dcep/c4_ppl.log" 2>&1
python -u "$PROJECT_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$RUN_DIR/dcep/model" --model-key "$RUN_ID" --output "$RUN_DIR/dcep/six_tasks_full.json" \
  --device cuda:0 --dtype bfloat16 --batch-size 8 >"$RUN_DIR/dcep/six_tasks.log" 2>&1
python "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE" --packed-model "$RUN_DIR/dcep/model" --method "$RUN_ID" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --output "$RUN_DIR/dcep/effective_bitwidth.json" >"$RUN_DIR/dcep/effective_bitwidth.log" 2>&1
python "$PROJECT_ROOT/code/research_propagation/summarize_dcep_quality.py" \
  --run-dir "$RUN_DIR" \
  --anchor-root "$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825" \
  --blocks "$SELECTED_BLOCKS" --label "DCEP-Sketch" --report "$REPORT"
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
