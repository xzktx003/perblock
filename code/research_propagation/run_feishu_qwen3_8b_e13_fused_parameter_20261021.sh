#!/usr/bin/env bash
set -euo pipefail

# Exploratory effect-priority sensitivity around the frozen E13 objective.
# Args: physical-gpu parameter value run-label [candidate-limit]
GPU=${1:?physical GPU index required}
PARAMETER=${2:?parameter must be beta or gamma}
VALUE=${3:?parameter value required}
LABEL=${4:?timestamped run label required}
CANDIDATE_LIMIT=${5:-4}
GAMMA_OVERRIDE=${6:-}
if [[ "$PARAMETER" != beta && "$PARAMETER" != gamma ]]; then
  echo "supported fused parameters: beta or gamma" >&2
  exit 2
fi
if [[ "$PARAMETER" == beta && "$VALUE" != 0.025 && "$VALUE" != 0.04 && "$VALUE" != 0.05 && "$VALUE" != 0.06 && "$VALUE" != 0.075 && "$VALUE" != 0.09 && "$VALUE" != 0.1 && "$VALUE" != 0.11 && "$VALUE" != 0.125 && "$VALUE" != 0.15 && "$VALUE" != 0.20 && "$VALUE" != 0.25 && "$VALUE" != 0.30 && "$VALUE" != 0.35 && "$VALUE" != 0.365 && "$VALUE" != 0.375 && "$VALUE" != 0.38 && "$VALUE" != 0.385 && "$VALUE" != 0.39 && "$VALUE" != 0.395 && "$VALUE" != 0.3975 && "$VALUE" != 0.4 && "$VALUE" != 0.4025 && "$VALUE" != 0.405 && "$VALUE" != 0.41 && "$VALUE" != 0.42 && "$VALUE" != 0.425 && "$VALUE" != 0.45 && "$VALUE" != 0.5 ]]; then
  echo "unsupported beta sensitivity point: $VALUE" >&2
  exit 2
fi
if [[ ! "$CANDIDATE_LIMIT" =~ ^[0-9]+$ ]] || (( CANDIDATE_LIMIT < 1 || CANDIDATE_LIMIT > 36 )); then
  echo "candidate-limit must be an integer from 1 to 36" >&2
  exit 2
fi
if [[ "$PARAMETER" == gamma && "$VALUE" != 0 && "$VALUE" != 0.25 && "$VALUE" != 0.4 && "$VALUE" != 0.45 && "$VALUE" != 0.5 && "$VALUE" != 0.55 && "$VALUE" != 0.575 && "$VALUE" != 0.6 && "$VALUE" != 0.625 && "$VALUE" != 0.65 && "$VALUE" != 0.7 && "$VALUE" != 0.75 && "$VALUE" != 1 ]]; then
  echo "unsupported gamma sensitivity point: $VALUE" >&2
  exit 2
fi
FUSED_BETA=0.1
FUSED_GAMMA=1
if [[ "$PARAMETER" == beta ]]; then FUSED_BETA=$VALUE; else FUSED_GAMMA=$VALUE; fi
if [[ -n "$GAMMA_OVERRIDE" ]]; then
  case "$GAMMA_OVERRIDE" in 0|0.25|0.4|0.45|0.5|0.55|0.575|0.6|0.625|0.65|0.7|0.75|1) FUSED_GAMMA=$GAMMA_OVERRIDE ;; *) echo "unsupported gamma override: $GAMMA_OVERRIDE" >&2; exit 2 ;; esac
fi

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
  [[ -e "$path" ]] || { echo "missing E13 input: $path" >&2; exit 2; }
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
printf 'gpu=%s\nparameter=%s\nvalue=%s\nfused_beta=%s\nfused_gamma=%s\nseed=42\ncandidate_budget=%s\nqdq_displacement_ratio=0.10\n' \
  "$GPU" "$PARAMETER" "$VALUE" "$FUSED_BETA" "$FUSED_GAMMA" "$CANDIDATE_LIMIT" > "$OUT.config.txt"

"$PYTHON" -u -m research_propagation.run_spcr_fused_objective_ablation_20261021 \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --train-selector "$SELECTOR" \
  --run-dir "$OUT/run" \
  --lane "$LABEL" \
  --validation-folds 1,2,3,4 \
  --min-folds 2 \
  --candidate-limit "$CANDIDATE_LIMIT" \
  --fixed-budget \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --suffix-linear-weight 1 \
  --anchor-proximal-weight 0 \
  --trust-remote-code \
  --execute \
  --data-role-manifest "$MANIFEST" \
  --source-fold-count 4 \
  --candidate-objective joint \
  --suffix-objective fused_band \
  --fused-nu 1 \
  --fused-gamma "$FUSED_GAMMA" \
  --fused-beta "$FUSED_BETA" \
  --fused-temperature 0.65 \
  --fused-topk 64 \
  --fused-bucket-floor 1e-12 \
  --qdq-displacement-ratio 0.10 \
  > "$OUT.screen.log" 2>&1

SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SUMMARY" ]] || { echo "runner finished without result summary: $SUMMARY" >&2; exit 1; }
cp "$SUMMARY" "$OUT.screen_result_summary.json"

QUALITY_EXIT=0
if "$PYTHON" -u code/research_propagation/run_budget_control_quality.py \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --source-run-dir "$OUT/run" \
  --lane "$LABEL" \
  --run-dir "$OUT/quality" \
  --c4-arrow "$C4_ARROW" \
  --model-key "qwen3_8b_e13_${PARAMETER}${VALUE//./p}" \
  --bitwidth-method "Qwen3-8B-E13-${PARAMETER}${VALUE}-W3A16-G128" \
  --bits 3 \
  --group-size 128 \
  --data-role-manifest "$MANIFEST" \
  > "$RESULT_ROOT/logs/${LABEL}.quality.log" 2>&1; then
  QUALITY_EXIT=0
else
  QUALITY_EXIT=$?
fi

QUALITY_SUMMARY="$OUT/quality/result_summary.json"
[[ -s "$QUALITY_SUMMARY" ]] || { echo "quality runner returned $QUALITY_EXIT without a result summary" >&2; exit 1; }
QUALITY_STATUS=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$QUALITY_SUMMARY")
case "$QUALITY_STATUS" in
  complete|stopped_after_cirs_rejection|no_positive_candidate) ;;
  *) echo "quality runner returned $QUALITY_EXIT with unusable summary status: $QUALITY_STATUS" >&2; exit 1 ;;
esac

END_EPOCH=$(date +%s)
printf 'completed_at=%s\ntotal_wall_seconds=%s\nscreen_summary=%s\nquality_summary=%s\nquality_summary_status=%s\nquality_command_exit_code=%s\n' \
  "$(date --iso-8601=seconds)" "$((END_EPOCH - START_EPOCH))" "$SUMMARY" "$QUALITY_SUMMARY" "$QUALITY_STATUS" "$QUALITY_EXIT" \
  > "$OUT/COMPLETED.txt"
