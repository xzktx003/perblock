#!/usr/bin/env bash
# Resolve model paths for LOQ pipelines. Usage: source lib_model.sh && resolve_model qwen3_8b
resolve_model() {
  local model_id="${1:?model id}"
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
  PY_QUANT=/data01/home/chenzx/anaconda3/envs/xhquant_22/bin/python
  PY_EVAL=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
  QUANT_MSE="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/quantize_with_objective.py"
  QUANT_LOQ="$ROOT/scripts/quantize_loq.py"
  MERGE="$ROOT/scripts/merge_last_block.py"
  CALIB_DATA="$WORKSPACE_ROOT/research/research_0528/exp1_biased_calib/data"
  TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
  EVAL_SCRIPT="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"

  case "$model_id" in
    qwen3_8b)
      MODEL_PATH=/data01/datasets/Qwen3-8B
      LAST_BLOCK=model.layers.35
      FP_EVAL_SRC="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/fp_eval.json"
      ;;
    qwen35_9b)
      MODEL_PATH=/data01/datasets/Qwen3.5-9B
      LAST_BLOCK=model.layers.31
      FP_EVAL_SRC="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen35_9b/fp_eval.json"
      ;;
    *)
      echo "unknown model_id: $model_id" >&2
      return 1
      ;;
  esac

  MODEL_ID="$model_id"
  BIT4_DIR="$ROOT/results/${model_id}/bit4"
  MODELS_DIR="$BIT4_DIR/models"
  MODELS_CALIB_PREFIX="$BIT4_DIR/models_calib"
  FP_EVAL_LOCAL="$ROOT/results/${model_id}/fp_eval.json"

  COMMON_QUANT=(
    --model "$MODEL_PATH"
    --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200
    --batch-size 8 --device-map 0 --trust-remote-code --force-llm-mode
  )
  COMMON_LOQ=(
    "${COMMON_QUANT[@]}"
    --topk 64 --num-positions 32
    --last-block "$LAST_BLOCK"
    --lr-scheduler cosine --eta-min-ratio 0.05 --gamma-cos 0.1
  )
}
