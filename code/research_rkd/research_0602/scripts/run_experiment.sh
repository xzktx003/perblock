#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}

EVAL_SCRIPT="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
QUANT_SCRIPT="$ROOT/scripts/quantize_advanced.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
MSE_REUSE_ROOT="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results"
FP_REUSE_ROOT="$MSE_REUSE_ROOT"

MODELS=(
  "qwen3_8b=/data01/datasets/Qwen3-8B"
  "qwen35_9b=/data01/datasets/Qwen3.5-9B"
)

OBJECTIVES=(mse trunc_rkl chrkl mse_chrkl mse_rca)
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs" "$ROOT/results"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

for model_entry in "${MODELS[@]}"; do
  model_id="${model_entry%%=*}"
  model_path="${model_entry#*=}"
  log "=== $model_id ==="
  model_results="$ROOT/results/$model_id"
  mkdir -p "$model_results/bit4/models"

  fp_eval="$model_results/fp_eval.json"
  if [ ! -f "$fp_eval" ] && [ -f "$FP_REUSE_ROOT/$model_id/fp_eval.json" ]; then
    log "Reuse FP eval from exp2 for $model_id"
    cp "$FP_REUSE_ROOT/$model_id/fp_eval.json" "$fp_eval"
  fi
  if [ ! -f "$fp_eval" ]; then
    log "FP eval $model_id"
    "$PY" "$EVAL_SCRIPT" \
      --out-file "$fp_eval" \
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

  for obj in "${OBJECTIVES[@]}"; do
    out_dir="$model_results/bit4/models/$obj"
    if [ "$obj" = "mse" ] && [ -f "$MSE_REUSE_ROOT/$model_id/bit4/models/mse/config.json" ]; then
      if [ ! -f "$out_dir/config.json" ]; then
        log "Reuse MSE from exp2 for $model_id"
        mkdir -p "$(dirname "$out_dir")"
        ln -sfn "$MSE_REUSE_ROOT/$model_id/bit4/models/mse" "$out_dir"
      fi
      continue
    fi
    if [ -f "$out_dir/config.json" ]; then
      log "skip existing $model_id/$obj"
      continue
    fi
    log "Quantize $model_id objective=$obj"
    "$PY" "$QUANT_SCRIPT" \
      --model "$model_path" \
      --output-dir "$out_dir" \
      --objective "$obj" \
      --bits 4 \
      --group-size 128 \
      --seqlen 512 \
      --nsamples 128 \
      --iters 200 \
      --batch-size 8 \
      --device-map 0 \
      --topk 64 \
      --temperature 0.65 \
      --rel-p-floor 0.001 \
      --log-cap 4.0 \
      --lambda-chrkl 0.05 \
      --lambda-rca 0.08 \
      --num-positions 32 \
      --trust-remote-code \
      --force-llm-mode \
      2>&1 | tee "$ROOT/logs/${model_id}_${obj}_quant.log"
  done

  eval_file="$model_results/bit4/eval.json"
  specs="w4_mse=$model_results/bit4/models/mse"
  for obj in trunc_rkl chrkl mse_chrkl mse_rca; do
    specs="$specs,w4_${obj}=$model_results/bit4/models/$obj"
  done
  log "Evaluate $model_id"
  IFS=',' read -ra SPEC_ARR <<< "$specs"
  eval_args=(--out-file "$eval_file" --reuse-fp-results-file "$fp_eval" --tasks "$TASKS"
    --device cuda:0 --dtype bfloat16 --batch-size 8 --max-batch-size 16
    --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" --task-by-task --interleave-models-by-task)
  for spec in "${SPEC_ARR[@]}"; do
    eval_args+=(--model-spec "$spec")
  done
  "$PY" "$EVAL_SCRIPT" "${eval_args[@]}" \
    2>&1 | tee "$ROOT/logs/${model_id}_eval.log"
done

log "Building report..."
"$PY" "$ROOT/scripts/build_report.py"
log "Done."
