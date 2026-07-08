#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}

QUANT="$ROOT/scripts/quantize_proper_rkl.py"
EVAL_SCRIPT="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
MSE_REUSE="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results"
NAIVE_REUSE="$MSE_REUSE/qwen3_8b/bit4/models/rkl"

MODEL_ID=qwen3_8b
MODEL_PATH=/data01/datasets/Qwen3-8B
OBJECTIVES=(naive_rkl band_rkl band_rkl_lr025 band_rkl_rel mse_band_rkl)
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs" "$ROOT/results/$MODEL_ID/bit4/models"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# MSE baseline symlink
mse_dir="$ROOT/results/$MODEL_ID/bit4/models/mse"
if [ ! -e "$mse_dir" ] && [ -f "$MSE_REUSE/$MODEL_ID/bit4/models/mse/config.json" ]; then
  log "symlink MSE baseline"
  ln -sfn "$MSE_REUSE/$MODEL_ID/bit4/models/mse" "$mse_dir"
fi

# Naive-RKL reuse (same checkpoint as exp2) unless forced re-run
naive_dir="$ROOT/results/$MODEL_ID/bit4/models/naive_rkl"
if [ ! -e "$naive_dir" ] && [ -f "$NAIVE_REUSE/config.json" ]; then
  log "symlink Naive-RKL from exp2"
  ln -sfn "$NAIVE_REUSE" "$naive_dir"
fi

for obj in "${OBJECTIVES[@]}"; do
  out_dir="$ROOT/results/$MODEL_ID/bit4/models/$obj"
  if [ -f "$out_dir/config.json" ] || { [ -L "$out_dir" ] && [ -f "$out_dir/config.json" ]; }; then
    log "skip existing $obj"
    continue
  fi
  log "quantize objective=$obj"
  "$PY" "$QUANT" \
    --model "$MODEL_PATH" \
    --output-dir "$out_dir" \
    --objective "$obj" \
    --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
    --batch-size 8 --device-map 0 --topk 64 --temperature 0.65 \
    --rel-p-floor 0.001 --lambda-mse-rkl 0.05 --num-positions 32 \
    --trust-remote-code --force-llm-mode \
    2>&1 | tee "$ROOT/logs/${MODEL_ID}_${obj}_quant.log"
done

log "parse quant logs"
"$PY" "$ROOT/scripts/parse_quant_logs.py" \
  --logs-dir "$ROOT/logs" \
  --out "$ROOT/results/loss_dynamics.json"

fp_eval="$ROOT/results/$MODEL_ID/fp_eval.json"
if [ ! -f "$fp_eval" ] && [ -f "$MSE_REUSE/$MODEL_ID/fp_eval.json" ]; then
  cp "$MSE_REUSE/$MODEL_ID/fp_eval.json" "$fp_eval"
fi

eval_file="$ROOT/results/$MODEL_ID/bit4/eval.json"
specs="w4_mse=$ROOT/results/$MODEL_ID/bit4/models/mse"
for obj in naive_rkl band_rkl band_rkl_lr025 band_rkl_rel mse_band_rkl; do
  specs="$specs,w4_${obj}=$ROOT/results/$MODEL_ID/bit4/models/$obj"
done

log "lm-eval $MODEL_ID"
IFS=',' read -ra SPEC_ARR <<< "$specs"
eval_args=(
  --out-file "$eval_file"
  --reuse-fp-results-file "$fp_eval"
  --reuse-results-file "$MSE_REUSE/$MODEL_ID/bit4/eval.json"
  --tasks "$TASKS"
  --device cuda:0 --dtype bfloat16 --batch-size 4 --max-batch-size 8
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC"
  --task-by-task --interleave-models-by-task
)
for spec in "${SPEC_ARR[@]}"; do
  eval_args+=(--model-spec "$spec")
done
"$PY" "$EVAL_SCRIPT" "${eval_args[@]}" \
  2>&1 | tee "$ROOT/logs/${MODEL_ID}_eval.log"

log "build report"
"$PY" "$ROOT/scripts/build_report.py"
log "done"
