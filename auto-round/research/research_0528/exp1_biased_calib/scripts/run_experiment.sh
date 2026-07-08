#!/usr/bin/env bash
set -euo pipefail

# Experiment 1: Biased Calibration + Overlap Recovery
# Tests whether overlap+head_focus metric can recover downstream performance
# when calibration data is heavily biased (math-only, Arabic-only)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESEARCH_ROOT="$(cd "$ROOT/.." && pwd)"
WORKSPACE_ROOT="$(cd "$RESEARCH_ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}

EVAL_SCRIPT="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
QUANT_SCRIPT="$ROOT/scripts/quantize_biased.py"
DATA_SCRIPT="$ROOT/scripts/prepare_biased_data.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODELS=(
  "qwen3_8b=/data01/datasets/Qwen3-8B"
  "qwen35_9b=/data01/datasets/Qwen3.5-9B"
)

TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/data"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# Step 1: Prepare biased calibration data (use first model's tokenizer)
log "Preparing biased calibration datasets..."
"$PY" "$DATA_SCRIPT" \
  --model /data01/datasets/Qwen3-8B \
  --output-dir "$ROOT/data" \
  --nsamples 256 \
  --seqlen 512 \
  2>&1 | tee "$ROOT/logs/prepare_data.log"

# Step 2: For each model, quantize with each (calib_set x objective) combination
for model_entry in "${MODELS[@]}"; do
  model_id="${model_entry%%=*}"
  model_path="${model_entry#*=}"
  log "=== Processing $model_id ==="

  model_results="$ROOT/results/$model_id"
  mkdir -p "$model_results"

  # FP evaluation (shared baseline)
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

  # Calibration sets to test
  declare -A CALIB_SETS=(
    ["pile10k"]="NeelNanda/pile-10k"
    ["gsm8k_math"]="$ROOT/data/gsm8k_math_calib.jsonl"
    ["arabic"]="$ROOT/data/arabic_calib.jsonl"
  )

  for calib_name in pile10k gsm8k_math arabic; do
    calib_path="${CALIB_SETS[$calib_name]}"
    log "--- Calib: $calib_name ---"

    for objective in mse dist_overlap; do
      obj_label="${objective}"
      if [ "$objective" = "dist_overlap" ]; then
        obj_label="overlap_hf"
      fi
      out_dir="$model_results/bit4/models/${calib_name}_${obj_label}"

      if [ -f "$out_dir/config.json" ]; then
        log "Skip existing: $out_dir"
        continue
      fi

      log "Quantizing $model_id | calib=$calib_name | obj=$obj_label"
      "$PY" "$QUANT_SCRIPT" \
        --model "$model_path" \
        --output-dir "$out_dir" \
        --dataset "$calib_path" \
        --objective "$objective" \
        --bits 4 \
        --group-size 128 \
        --seqlen 512 \
        --nsamples 128 \
        --iters 200 \
        --batch-size 8 \
        --device-map 0 \
        --topk 64 \
        --num-positions 32 \
        --head-focus-regularization 0.15 \
        --head-focus-topk 64 \
        --trust-remote-code \
        --force-llm-mode \
        2>&1 | tee "$ROOT/logs/${model_id}_${calib_name}_${obj_label}_quant.log"
    done
  done

  # Evaluate all quantized models
  eval_file="$model_results/bit4/eval.json"
  log "Evaluating all variants for $model_id..."
  eval_cmd=("$PY" "$EVAL_SCRIPT"
    --out-file "$eval_file"
    --reuse-fp-results-file "$fp_eval_file"
    --tasks "$TASKS"
    --device cuda:0
    --dtype bfloat16
    --batch-size 8
    --max-batch-size 16
    --trust-remote-code
    --transformers-src "$TRANSFORMERS_SRC"
    --task-by-task
    --interleave-models-by-task
  )

  for calib_name in pile10k gsm8k_math arabic; do
    for obj_label in mse overlap_hf; do
      model_dir="$model_results/bit4/models/${calib_name}_${obj_label}"
      if [ -f "$model_dir/config.json" ]; then
        eval_cmd+=(--model-spec "w4_${calib_name}_${obj_label}=$model_dir")
      fi
    done
  done

  "${eval_cmd[@]}" 2>&1 | tee "$ROOT/logs/${model_id}_eval.log"
done

log "Experiment 1 complete."
