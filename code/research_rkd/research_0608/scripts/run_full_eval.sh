#!/usr/bin/env bash
set -euo pipefail

NAME="${1:?variant name}"
GPU="${2:-0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODEL_PATH="$ROOT/results/qwen3_8b/bit4/models/band_rkl_${NAME}"
EVAL_KEY="w4_band_rkl_${NAME}"
PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.${EVAL_KEY}.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval.json"
MSE_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
LOG="$ROOT/logs/eval_${NAME}_gpu${GPU}.log"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

REUSE_ARGS=(--reuse-fp-results-file "$FP_EVAL")
# Full eval uses 10 tasks; do not reuse 2-task early partial (task list mismatch).
if [[ -f "$PARTIAL" ]]; then
  REUSE_ARGS+=(--reuse-results-file "$PARTIAL")
fi
[[ -f "$MSE_EVAL" ]] && REUSE_ARGS+=(--reuse-results-file "$MSE_EVAL")

"$PY" "$EVAL" \
  --out-file "$PARTIAL" \
  "${REUSE_ARGS[@]}" \
  --tasks "$TASKS" \
  --device cuda:0 --dtype bfloat16 --batch-size 4 --max-batch-size 8 \
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "${EVAL_KEY}=${MODEL_PATH}" \
  2>&1 | tee "$LOG"

"$PY" "$ROOT/scripts/merge_eval_partials.py"
"$PY" "$ROOT/scripts/collect_results.py"
