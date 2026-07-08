#!/usr/bin/env bash
set -euo pipefail

# Experiment 2: Reverse KL Loss
# Replaces overlap loss with RKL: q*log(q/p) where q=student (quantized)
# Uses default pile-10k calibration, completely independent from exp1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESEARCH_ROOT="$(cd "$ROOT/.." && pwd)"
WORKSPACE_ROOT="$(cd "$RESEARCH_ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-6}

EVAL_SCRIPT="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
QUANT_SCRIPT="$ROOT/scripts/quantize_rkl.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODELS=(
  "qwen3_8b=/data01/datasets/Qwen3-8B"
  "qwen35_9b=/data01/datasets/Qwen3.5-9B"
)

TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs" "$ROOT/results"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

for model_entry in "${MODELS[@]}"; do
  model_id="${model_entry%%=*}"
  model_path="${model_entry#*=}"
  log "=== Processing $model_id ==="

  model_results="$ROOT/results/$model_id"
  mkdir -p "$model_results/bit4/models"

  # FP evaluation
  fp_eval_file="$model_results/fp_eval.json"
  if [ ! -f "$fp_eval_file" ]; then
    log "Evaluating FP baseline for $model_id..."
    "$PY" "$EVAL_SCRIPT" \
      --out-file "$fp_eval_file" \
      --tasks "$TASKS" \
      --device cuda:0 \
      --dtype bfloat16 \
      --batch-size 8 \
      --max-batch-size 16 \
      --trust-remote-code \
      --transformers-src "$TRANSFORMERS_SRC" \
      --model-spec "fp=$model_path" \
      --task-by-task \
      2>&1 | tee "$ROOT/logs/${model_id}_fp_eval.log"
  fi

  # MSE baseline
  mse_dir="$model_results/bit4/models/mse"
  if [ ! -f "$mse_dir/config.json" ]; then
    log "Quantizing $model_id with MSE..."
    "$PY" "$QUANT_SCRIPT" \
      --model "$model_path" \
      --output-dir "$mse_dir" \
      --objective mse \
      --bits 4 \
      --group-size 128 \
      --seqlen 512 \
      --nsamples 128 \
      --iters 200 \
      --batch-size 8 \
      --device-map 0 \
      --trust-remote-code \
      --force-llm-mode \
      2>&1 | tee "$ROOT/logs/${model_id}_mse_quant.log"
  fi

  # RKL objective
  rkl_dir="$model_results/bit4/models/rkl"
  if [ ! -f "$rkl_dir/config.json" ]; then
    log "Quantizing $model_id with RKL..."
    "$PY" "$QUANT_SCRIPT" \
      --model "$model_path" \
      --output-dir "$rkl_dir" \
      --objective rkl \
      --bits 4 \
      --group-size 128 \
      --seqlen 512 \
      --nsamples 128 \
      --iters 200 \
      --batch-size 8 \
      --device-map 0 \
      --topk 64 \
      --temperature 1.0 \
      --rkl-clip-min 1e-8 \
      --num-positions 32 \
      --trust-remote-code \
      --force-llm-mode \
      2>&1 | tee "$ROOT/logs/${model_id}_rkl_quant.log"
  fi

  # Evaluate
  eval_file="$model_results/bit4/eval.json"
  log "Evaluating $model_id..."
  "$PY" "$EVAL_SCRIPT" \
    --out-file "$eval_file" \
    --reuse-fp-results-file "$fp_eval_file" \
    --tasks "$TASKS" \
    --device cuda:0 \
    --dtype bfloat16 \
    --batch-size 8 \
    --max-batch-size 16 \
    --trust-remote-code \
    --transformers-src "$TRANSFORMERS_SRC" \
    --task-by-task \
    --interleave-models-by-task \
    --model-spec "w4_mse=$mse_dir" \
    --model-spec "w4_rkl=$rkl_dir" \
    2>&1 | tee "$ROOT/logs/${model_id}_eval.log"
done

log "Experiment 2 complete."
