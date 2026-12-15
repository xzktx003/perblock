#!/usr/bin/env bash
set -euo pipefail

# Table E: replace source RTN quantizer initialization with an anchor-coordinate
# warm start. The coordinate mode determines whether packed anchor scales also
# replace the source RTN init_scale reference.
# Args: physical-gpu run-label coordinate-mode warm-start-atol
GPU=${1:?physical GPU index required}
LABEL=${2:?timestamped run label required}
COORD_MODE=${3:-source_init_scale_ratio}
WARM_START_ATOL=${4:-0.0}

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
printf 'gpu=%s\ncandidate_initialization=anchor_coordinate_warm_start\nwarm_start_coordinate_mode=%s\nseed=42\ncandidate_budget=4\nqdq_displacement_ratio=0.10\nfused_beta=0.1\nfused_gamma=1\n' \
  "$GPU" "$COORD_MODE" > "$OUT.config.txt"
printf 'warm_start_atol=%s\n' "$WARM_START_ATOL" >> "$OUT.config.txt"

"$PYTHON" -u -m research_propagation.run_spcr_fused_anchor_warmstart_ablation_20261022 \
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
  --suffix-linear-weight 1 \
  --anchor-proximal-weight 0 \
  --trust-remote-code \
  --execute \
  --data-role-manifest "$MANIFEST" \
  --source-fold-count 4 \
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
  --candidate-initialization anchor_coordinate_warm_start \
  --warm-start-coordinate-mode "$COORD_MODE" \
  --warm-start-atol "$WARM_START_ATOL" \
  > "$OUT.screen.log" 2>&1

SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SUMMARY" ]] || { echo "runner finished without result summary: $SUMMARY" >&2; exit 1; }
cp "$SUMMARY" "$OUT.screen_result_summary.json"

"$PYTHON" -u code/research_propagation/run_budget_control_quality.py \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --source-run-dir "$OUT/run" \
  --lane "$LABEL" \
  --run-dir "$OUT/quality" \
  --c4-arrow "$C4_ARROW" \
  --model-key qwen3_8b_e13_anchor_warmstart \
  --bitwidth-method Qwen3-8B-E13-anchor-coordinate-warmstart-W3A16-G128 \
  --bits 3 \
  --group-size 128 \
  --data-role-manifest "$MANIFEST" \
  > "$RESULT_ROOT/logs/${LABEL}.quality.log" 2>&1

END_EPOCH=$(date +%s)
printf 'completed_at=%s\ntotal_wall_seconds=%s\nscreen_summary=%s\nquality_summary=%s\n' \
  "$(date --iso-8601=seconds)" "$((END_EPOCH - START_EPOCH))" "$SUMMARY" "$OUT/quality/result_summary.json" \
  > "$OUT/COMPLETED.txt"
