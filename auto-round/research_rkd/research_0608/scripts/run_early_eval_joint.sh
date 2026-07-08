#!/usr/bin/env bash
set -euo pipefail

NAME="${1:?model dir name}"
GPU="${2:-6}"
LAMBDA_FWD="${3:-0.05}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODEL_PATH="$ROOT/results/qwen3_8b/bit4/models/${NAME}"
EVAL_KEY="w4_${NAME}"
PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.${EVAL_KEY}.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval_early.json"
LOG="$ROOT/logs/early_eval_${NAME}_gpu${GPU}.log"
TASKS="agieval,mmlu"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"
"$PY" "$ROOT/scripts/make_fp_subset.py" --tasks "$TASKS"

"$PY" "$EVAL" \
  --out-file "$PARTIAL" \
  --reuse-fp-results-file "$FP_EVAL" \
  --tasks "$TASKS" \
  --device cuda:0 --dtype bfloat16 --batch-size 4 --max-batch-size 8 \
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" \
  --task-by-task \
  --model-spec "${EVAL_KEY}=${MODEL_PATH}" \
  2>&1 | tee "$LOG"

"$PY" - "$NAME" "$PARTIAL" <<'PY'
import json, sys
name, partial_p = sys.argv[1:3]
part = json.load(open(partial_p))
key = f"w4_{name}"
scores = part["results"][key]["task_metrics"]
mean = sum(v["primary_score"] for v in scores.values()) / len(scores)
mse_p = "/data01/home/chenzx/project/auto-round/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
mse = json.load(open(mse_p))["results"]["w4_mse"]["task_metrics"]
mse_mean = sum(mse[t]["primary_score"] for t in scores) / len(scores)
base_p = "/data01/home/chenzx/project/auto-round/research_rkd/research_0605/results/qwen3_8b/bit4/eval.json"
mb = json.load(open(base_p))["results"]["w4_mse_band_rkl"]["task_metrics"]
mb_mean = sum(mb[t]["primary_score"] for t in scores) / len(scores)
print(f"early_mean={mean:.4f} vs_mse={mean-mse_mean:+.4f} vs_mse_band={mean-mb_mean:+.4f}")
PY
