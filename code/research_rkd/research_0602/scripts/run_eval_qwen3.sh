#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANS="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
MID=qwen3_8b
RES="$ROOT/results/$MID"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"
"$PY" "$EVAL" \
  --out-file "$RES/bit4/eval.json" \
  --reuse-fp-results-file "$RES/fp_eval.json" \
  --tasks "$TASKS" --device cuda:0 --dtype bfloat16 --batch-size 8 --max-batch-size 16 \
  --trust-remote-code --transformers-src "$TRANS" --task-by-task --interleave-models-by-task \
  --model-spec "w4_mse=$RES/bit4/models/mse" \
  --model-spec "w4_trunc_rkl=$RES/bit4/models/trunc_rkl" \
  --model-spec "w4_chrkl=$RES/bit4/models/chrkl" \
  --model-spec "w4_mse_chrkl=$RES/bit4/models/mse_chrkl" \
  --model-spec "w4_mse_rca=$RES/bit4/models/mse_rca" \
  2>&1 | tee "$ROOT/logs/${MID}_eval.log"
