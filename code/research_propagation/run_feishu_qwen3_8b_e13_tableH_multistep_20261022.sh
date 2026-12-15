#!/usr/bin/env bash
set -euo pipefail

# Table H: two fixed-rate source-reconstruction updates per candidate.
# Args: physical-gpu timestamped-run-label
GPU=${1:?physical GPU index required}
LABEL=${2:?timestamped run label required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "GPU must be 0..7" >&2; exit 2; }

COMMON_TIME_CAP_SECONDS=100
RUNTIME_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/table_fill_runtime_20261021
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
OUT="$RESULT_ROOT/$LABEL"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SELECTOR="$PROJECT_ROOT/code/research_propagation/results/rauba_rc2a_ace_tcapsynth_qwen3_8b_soft3_hard4_20260928-1500/frozen/selector.json"
MANIFEST="$PROJECT_ROOT/code/research_propagation/configs/data_roles/qwen3_8b_spcr_roles_split42_seed42_source4x2048.json"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow

for path in "$SOURCE/config.json" "$ANCHOR/config.json" "$SELECTOR" "$MANIFEST" "$C4_ARROW"; do
  [[ -e "$path" ]] || { echo "missing Table H input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
mkdir -p "$OUT" "$RESULT_ROOT/logs"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

STARTED_AT=$(date --iso-8601=seconds)
printf 'gpu=%s\ncondition=source_reconstruction_lambda0_multistep\noptimizer=SignSGD\noptimizer_steps_per_candidate=2\nlearning_rate_policy=fixed_first_step_lr_for_both_updates\nseed=42\ncandidate_budget=4\nqdq_displacement_ratio=0.10\ncommon_time_cap_seconds=%s\ntime_cap_scope=candidate-construction-and-validation-runner-excluding-final-quality\n' \
  "$GPU" "$COMMON_TIME_CAP_SECONDS" > "$OUT.config.txt"

RUNNER_START_EPOCH=$(date +%s)
"$PYTHON" -u -m research_propagation.run_spcr_fused_tableH_multistep_20261022 \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --train-selector "$SELECTOR" \
  --run-dir "$OUT/run" \
  --lane "$LABEL" \
  --validation-folds 1,2,3,4 \
  --min-folds 2 \
  --candidate-limit 4 \
  --fixed-budget \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --source-fold-count 4 \
  --suffix-linear-weight 0 \
  --suffix-norm-matching \
  --anchor-proximal-weight 0 \
  --trust-remote-code \
  --execute \
  --data-role-manifest "$MANIFEST" \
  --candidate-objective joint \
  --suffix-objective fused_band \
  --fused-nu 1 \
  --fused-gamma 1 \
  --fused-beta 0.1 \
  --fused-temperature 0.65 \
  --fused-topk 64 \
  --fused-bucket-floor 1e-12 \
  --qdq-displacement-ratio 0.10 \
  --terminal-feedback exact \
  --optimizer-steps 2 \
  > "$OUT.screen.log" 2>&1
RUNNER_WALL_SECONDS=$(( $(date +%s) - RUNNER_START_EPOCH ))
printf '%s\n' "$RUNNER_WALL_SECONDS" > "$OUT/runner_wall_seconds.txt"

SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SUMMARY" ]] || { echo "runner finished without result summary: $SUMMARY" >&2; exit 1; }
cp "$SUMMARY" "$OUT.screen_result_summary.json"
if "$PYTHON" - "$RUNNER_WALL_SECONDS" "$COMMON_TIME_CAP_SECONDS" "$OUT" <<'PY'
import json
import sys
from pathlib import Path

elapsed = float(sys.argv[1])
cap = float(sys.argv[2])
out = Path(sys.argv[3])
status = "within_time_cap" if elapsed <= cap else "over_budget"
payload = {
    "status": status,
    "time_cap_seconds": cap,
    "runner_wall_seconds": elapsed,
    "quality_metrics_run": False,
    "time_cap_scope": "candidate construction and validation runner; excludes final quality evaluation",
}
(out / "time_cap_result.json").write_text(json.dumps(payload, indent=2) + "\n")
print(status)
raise SystemExit(0 if status == "within_time_cap" else 3)
PY
then
  "$PYTHON" -u code/research_propagation/run_budget_control_quality.py \
    --source "$SOURCE" \
    --anchor "$ANCHOR" \
    --source-run-dir "$OUT/run" \
    --lane "$LABEL" \
    --run-dir "$OUT/quality" \
    --c4-arrow "$C4_ARROW" \
    --model-key qwen3_8b_e13_tableH_lambda0_multistep \
    --bitwidth-method Qwen3-8B-E13-TableH-lambda0-two-step-W3A16-G128 \
    --bits 3 \
    --group-size 128 \
    --data-role-manifest "$MANIFEST" \
    > "$RESULT_ROOT/logs/${LABEL}.quality.log" 2>&1
  STATUS=complete
else
  STATUS=over_budget
fi

END_TIME=$(date --iso-8601=seconds)
if [[ "$STATUS" == complete ]]; then
  printf 'status=%s\nstarted_at=%s\ncompleted_at=%s\nrunner_wall_seconds=%s\ntime_cap_seconds=%s\nquality_summary=%s\n' \
    "$STATUS" "$STARTED_AT" "$END_TIME" "$RUNNER_WALL_SECONDS" "$COMMON_TIME_CAP_SECONDS" "$OUT/quality/result_summary.json" \
    > "$OUT/COMPLETED.txt"
else
  printf 'status=%s\nstarted_at=%s\ncompleted_at=%s\nrunner_wall_seconds=%s\ntime_cap_seconds=%s\nquality_metrics=not_run_over_budget\n' \
    "$STATUS" "$STARTED_AT" "$END_TIME" "$RUNNER_WALL_SECONDS" "$COMMON_TIME_CAP_SECONDS" > "$OUT/OVER_BUDGET.txt"
fi
