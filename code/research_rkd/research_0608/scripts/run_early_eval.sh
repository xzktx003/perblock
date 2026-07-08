#!/usr/bin/env bash
# Early screen: agieval + mmlu only. Returns non-zero if mean < baseline - margin.
set -euo pipefail

NAME="${1:?variant name}"
GPU="${2:-0}"
MARGIN="${3:-0.015}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"

MODEL_PATH="$ROOT/results/qwen3_8b/bit4/models/band_rkl_${NAME}"
EVAL_KEY="w4_band_rkl_${NAME}"
PARTIAL="$ROOT/results/qwen3_8b/bit4/eval.partial.early.${EVAL_KEY}.json"
FP_EVAL="$ROOT/results/qwen3_8b/fp_eval_early.json"
MSE_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
BASELINE_PARTIAL="$WORKSPACE_ROOT/research_rkd/research_0605/results/qwen3_8b/bit4/eval.partial.w4_band_rkl_lr025.json"
LOG="$ROOT/logs/early_eval_${NAME}_gpu${GPU}.log"
TASKS="agieval,mmlu"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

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

# Compare vs 0605 baseline on same 2 tasks
"$PY" - "$NAME" "$MARGIN" "$PARTIAL" "$BASELINE_PARTIAL" <<'PY'
import json, sys
name, margin, partial_p, base_p = sys.argv[1:5]
part = json.load(open(partial_p))
key = f"w4_band_rkl_{name}"
scores = part["results"][key]["task_metrics"]
mean = sum(v["primary_score"] for v in scores.values()) / len(scores)
print(f"early_mean={mean:.4f} tasks={list(scores)}")

screen_tasks = set(scores)
if base_p and __import__("pathlib").Path(base_p).is_file():
    base_all = json.load(open(base_p))["results"]["w4_band_rkl_lr025"]["task_metrics"]
    base = {k: v for k, v in base_all.items() if k in screen_tasks}
    base_mean = sum(v["primary_score"] for v in base.values()) / len(base)
    print(f"baseline_lr025_mean={base_mean:.4f} delta={mean-base_mean:+.4f}")
    if mean < base_mean - float(margin):
        print(f"REJECT: {name} below baseline by >{margin}")
        sys.exit(2)
else:
    if mean < 0.60:
        print(f"REJECT: {name} early_mean < 0.60")
        sys.exit(2)
print(f"PASS: {name}")
PY
