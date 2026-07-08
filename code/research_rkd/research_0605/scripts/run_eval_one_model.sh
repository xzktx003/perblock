#!/usr/bin/env bash
# Evaluate a single 0605 model; write to eval.partial.<key>.json (safe for parallel GPUs).
set -euo pipefail

GPU="${1:?gpu index}"
MODEL_KEY="${2:?e.g. band_rkl}"
MODEL_PATH="${3:?checkpoint path}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

EVAL_KEY="w4_${MODEL_KEY}"
PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.${EVAL_KEY}.json"
MAIN="$ROOT/results/qwen3_8b/bit4/eval.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval.json"
MSE_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
LOG="$ROOT/logs/eval_${MODEL_KEY}_gpu${GPU}.log"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [gpu${GPU}/${MODEL_KEY}] $*" | tee -a "$LOG"; }

log "start eval -> $PARTIAL"

REUSE_ARGS=(--reuse-fp-results-file "$FP_EVAL")
if [[ -f "$PARTIAL" ]]; then
  REUSE_ARGS+=(--reuse-results-file "$PARTIAL")
fi
if [[ -f "$MAIN" ]]; then
  REUSE_ARGS+=(--reuse-results-file "$MAIN")
fi
if [[ -f "$MSE_EVAL" ]]; then
  REUSE_ARGS+=(--reuse-results-file "$MSE_EVAL")
fi

"$PY" "$EVAL" \
  --out-file "$PARTIAL" \
  "${REUSE_ARGS[@]}" \
  --tasks "$TASKS" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 4 \
  --max-batch-size 8 \
  --trust-remote-code \
  --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "${EVAL_KEY}=${MODEL_PATH}" \
  2>&1 | tee -a "$LOG"

log "done; merging partial"
"$PY" "$ROOT/scripts/merge_eval_partials.py"
log "finished"
