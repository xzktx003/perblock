#!/usr/bin/env bash
set -euo pipefail

# Evaluate one fused-objective parameter pair against the frozen Llama-2 selector.
# Args: physical-gpu fused-beta fused-gamma run-label
GPU=${1:?physical GPU index required}
FUSED_BETA=${2:?fused beta required}
FUSED_GAMMA=${3:?fused gamma required}
LABEL=${4:?timestamped run label required}

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
OUT="$RESULT_ROOT/$LABEL"
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--NousResearch--Llama-2-7b-hf/snapshots/8efe6c9b93655b934e27bd9981e3ec13e55aee9d
ANCHOR="$RESULT_ROOT/llama2_7b_autoround_w3a16g128_20261021-1850"
ROLE_MANIFEST="$CODE_ROOT/research_propagation/configs/data_roles/llama2_7b_spcr_roles_split42_seed42_source4x2048_20261023.json"
SELECTOR=${LLAMA2_SELECTOR_PATH:-"$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_selector_20261023-0501.json"}
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

for path in "$SOURCE/config.json" "$ANCHOR/config.json" "$SELECTOR" "$ROLE_MANIFEST" "$C4_ARROW"; do
  [[ -s "$path" ]] || { echo "missing Llama-2 SPCR input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
mkdir -p "$OUT" "$RESULT_ROOT/logs"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$CODE_ROOT/research_propagation/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

START_EPOCH=$(date +%s)
printf 'gpu=%s\nfused_beta=%s\nfused_gamma=%s\nseed=42\ncandidate_budget=4\nmethod=RAUBA-SPCR-fused-topk-band-v1\nselector=%s\n' \
  "$GPU" "$FUSED_BETA" "$FUSED_GAMMA" "$SELECTOR" > "$OUT/config.txt"

"$PYTHON" -u -m research_propagation.run_spcr_fused_objective_ablation_20261021 \
  --source "$SOURCE" --anchor "$ANCHOR" --train-selector "$SELECTOR" \
  --run-dir "$OUT/run" --lane "$LABEL" \
  --validation-folds 1,2,3,4 --min-folds 2 --candidate-limit 4 --fixed-budget \
  --bits 3 --group-size 128 --seqlen 2048 --source-fold-count 4 \
  --suffix-linear-weight 1 --anchor-proximal-weight 0 --trust-remote-code --execute \
  --data-role-manifest "$ROLE_MANIFEST" --candidate-objective joint \
  --suffix-objective fused_band --fused-nu 1 --fused-gamma "$FUSED_GAMMA" \
  --fused-beta "$FUSED_BETA" --fused-temperature 0.65 --fused-topk 64 \
  --fused-bucket-floor 1e-12 --qdq-displacement-ratio 0.10 \
  > "$OUT/screen.log" 2>&1

SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SUMMARY" ]] || { echo "SPCR runner finished without result summary: $SUMMARY" >&2; exit 1; }
cp "$SUMMARY" "$OUT/screen_result_summary.json"

BETA_KEY=${FUSED_BETA//./p}
GAMMA_KEY=${FUSED_GAMMA//./p}
QUALITY_EXIT=0
if "$PYTHON" -u "$CODE_ROOT/research_propagation/run_budget_control_quality.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --source-run-dir "$OUT/run" \
  --lane "$LABEL" --run-dir "$OUT/quality" --c4-arrow "$C4_ARROW" \
  --model-key "llama2_7b_spcr_e13_b${BETA_KEY}_g${GAMMA_KEY}" \
  --bitwidth-method "Llama2-7B-SPCR-E13-beta${FUSED_BETA}-gamma${FUSED_GAMMA}-W3A16-G128" \
  --bits 3 --group-size 128 --data-role-manifest "$ROLE_MANIFEST" \
  > "$OUT/quality.log" 2>&1; then
  QUALITY_EXIT=0
else
  QUALITY_EXIT=$?
fi

QUALITY_SUMMARY="$OUT/quality/result_summary.json"
[[ -s "$QUALITY_SUMMARY" ]] || { echo "quality runner returned $QUALITY_EXIT without summary" >&2; exit 1; }
QUALITY_STATUS=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$QUALITY_SUMMARY")
case "$QUALITY_STATUS" in
  complete|stopped_after_cirs_rejection|no_positive_candidate) ;;
  *) echo "unusable quality status: $QUALITY_STATUS (exit=$QUALITY_EXIT)" >&2; exit 1 ;;
esac

if [[ "$QUALITY_STATUS" == complete ]]; then
  FINAL_MODEL="$OUT/quality/quality/final/model"
  LLAMA8_JSON="$OUT/quality/llama8_tasks_full.json"
  "$PYTHON" -u "$CODE_ROOT/research_propagation/evaluate_llama8_tasks.py" \
    --model "$FINAL_MODEL" \
    --model-key "llama2_7b_spcr_e13_b${BETA_KEY}_g${GAMMA_KEY}" \
    --output "$LLAMA8_JSON" --device cuda:0 --batch-size 8 --dtype bfloat16 \
    > "$OUT/quality/llama8_tasks.log" 2>&1
  "$PYTHON" - "$QUALITY_SUMMARY" "$LLAMA8_JSON" <<'PY'
import json
import sys
from pathlib import Path

summary_path, llama8_path = map(Path, sys.argv[1:])
summary = json.loads(summary_path.read_text())
llama8 = json.loads(llama8_path.read_text())
if llama8.get("complete") is not True or int(llama8.get("completed_tasks", 0)) != 8:
    raise SystemExit("Llama-2 main-table evaluation is incomplete")
summary["table_main_task_suite"] = "llama8"
summary["table_main_macro_accuracy"] = llama8["macro_average_accuracy"]
summary["llama8_macro_accuracy"] = llama8["macro_average_accuracy"]
summary["llama8_task_metrics"] = llama8["task_metrics"]
summary["llama8_completed_tasks"] = 8
summary["llama8_evaluation"] = str(llama8_path.resolve())
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"table_main_task_suite": "llama8",
                  "table_main_macro_accuracy": summary["table_main_macro_accuracy"]}, ensure_ascii=False))
PY
fi

END_EPOCH=$(date +%s)
printf 'completed_at=%s\ntotal_wall_seconds=%s\nscreen_summary=%s\nquality_summary=%s\nquality_status=%s\nquality_exit_code=%s\n' \
  "$(date --iso-8601=seconds)" "$((END_EPOCH - START_EPOCH))" "$SUMMARY" "$QUALITY_SUMMARY" "$QUALITY_STATUS" "$QUALITY_EXIT" \
  > "$OUT/COMPLETED.txt"
