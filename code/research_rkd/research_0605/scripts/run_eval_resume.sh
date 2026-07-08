#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}

EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
EVAL_FILE="$ROOT/results/qwen3_8b/bit4/eval.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval.json"
MSE_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "resume lm-eval on GPU $CUDA_VISIBLE_DEVICES (sequential per model)"

"$PY" "$EVAL" \
  --out-file "$EVAL_FILE" \
  --reuse-fp-results-file "$FP_EVAL" \
  --reuse-results-file "$EVAL_FILE" \
  --reuse-results-file "$MSE_EVAL" \
  --tasks "$TASKS" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 4 \
  --max-batch-size 8 \
  --trust-remote-code \
  --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "w4_mse=$ROOT/results/qwen3_8b/bit4/models/mse" \
  --model-spec "w4_naive_rkl=$ROOT/results/qwen3_8b/bit4/models/naive_rkl" \
  --model-spec "w4_band_rkl=$ROOT/results/qwen3_8b/bit4/models/band_rkl" \
  --model-spec "w4_band_rkl_lr025=$ROOT/results/qwen3_8b/bit4/models/band_rkl_lr025" \
  --model-spec "w4_band_rkl_rel=$ROOT/results/qwen3_8b/bit4/models/band_rkl_rel" \
  --model-spec "w4_mse_band_rkl=$ROOT/results/qwen3_8b/bit4/models/mse_band_rkl" \
  2>&1 | tee -a "$ROOT/logs/qwen3_8b_eval.log"

log "build report"
"$PY" "$ROOT/scripts/build_report.py"
log "done"
