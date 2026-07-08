#!/usr/bin/env bash
# Evaluate one W4 model at a time to avoid GPU OOM from interleaved loading.
# Default order (qwen3_8b): MSE+CH → MSE+RCA → CH-RKL → T-RKL (baselines imported, no MSE re-run).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES=${1:-0}
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANS="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
MODEL_ID=${2:-qwen3_8b}
RES="$ROOT/results/$MODEL_ID"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"
OUT="$RES/bit4/eval.json"
EXP2_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/$MODEL_ID/bit4/eval.json"

# W4-MSE / Naive-RKL：与 exp2 同权重或仅作对照，直接导入完整评测，不重复跑
"$PY" "$ROOT/scripts/import_baseline_scores.py" "$MODEL_ID"

# Priority: hybrid targets first, then pure CH-RKL, then T-RKL.
for spec in \
  "w4_mse_chrkl=$RES/bit4/models/mse_chrkl" \
  "w4_mse_rca=$RES/bit4/models/mse_rca" \
  "w4_chrkl=$RES/bit4/models/chrkl" \
  "w4_trunc_rkl=$RES/bit4/models/trunc_rkl"; do
  name="${spec%%=*}"
  path="${spec#*=}"
  [ -f "$path/config.json" ] || { echo "skip missing $path"; continue; }
  echo "[$(date '+%H:%M:%S')] eval $name"
  "$PY" "$EVAL" \
    --out-file "$OUT" \
    --reuse-fp-results-file "$RES/fp_eval.json" \
    --reuse-results-file "$OUT" \
    --reuse-results-file "$EXP2_EVAL" \
    --tasks "$TASKS" \
    --device cuda:0 --dtype bfloat16 --batch-size 4 --max-batch-size 8 \
    --trust-remote-code --transformers-src "$TRANS" \
    --task-by-task \
    --model-spec "$spec" \
    2>&1 | tee -a "$ROOT/logs/${MODEL_ID}_eval_seq.log"
done
"$PY" "$ROOT/scripts/build_report.py"
