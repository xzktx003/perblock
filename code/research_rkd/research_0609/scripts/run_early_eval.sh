#!/usr/bin/env bash
# Early screen: agieval + mmlu vs W4-MSE on same tasks.
set -euo pipefail

NAME="${1:?variant name}"
GPU="${2:-0}"
MARGIN="${3:-0.005}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODEL_PATH="$ROOT/results/qwen3_8b/bit4/models/${NAME}"
EVAL_KEY="w4_loq_${NAME}"
PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.early.${EVAL_KEY}.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval_early.json"
MSE_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
LOG="$ROOT/logs/early_eval_${NAME}_gpu${GPU}.log"
TASKS="agieval,mmlu"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

[[ -f "$ROOT/results/qwen3_8b/fp_eval.json" ]] || \
  cp "$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/fp_eval.json" \
     "$ROOT/results/qwen3_8b/fp_eval.json"

"$PY" "$ROOT/scripts/make_fp_subset.py" --tasks "$TASKS"

REUSE_ARGS=(--reuse-fp-results-file "$FP_EVAL")
[[ -f "$PARTIAL" ]] && REUSE_ARGS+=(--reuse-results-file "$PARTIAL")

"$PY" "$EVAL" \
  --out-file "$PARTIAL" \
  "${REUSE_ARGS[@]}" \
  --tasks "$TASKS" \
  --device cuda:0 --dtype bfloat16 --batch-size 4 --max-batch-size 8 \
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "${EVAL_KEY}=${MODEL_PATH}" \
  2>&1 | tee "$LOG"

"$PY" - "$NAME" "$MARGIN" "$PARTIAL" "$MSE_EVAL" <<'PY'
import json, sys
from pathlib import Path
name, margin, partial_p, mse_p = sys.argv[1:5]
part = json.load(open(partial_p))
key = f"w4_loq_{name}"
scores = part["results"][key]["task_metrics"]
mean = sum(v["primary_score"] for v in scores.values()) / len(scores)
print(f"early_mean={mean:.4f} tasks={list(scores)}")
mse = json.load(open(mse_p))["results"]["w4_mse"]["task_metrics"]
common = [t for t in scores if t in mse]
mse_mean = sum(mse[t]["primary_score"] for t in common) / len(common)
print(f"w4_mse_mean={mse_mean:.4f} delta={mean-mse_mean:+.4f}")
if mean < mse_mean - float(margin):
    print(f"REJECT: {name} below W4-MSE by >{margin}")
    sys.exit(2)
print(f"PASS: {name}")
PY
