#!/usr/bin/env bash
set -Eeuo pipefail

# Args: physical GPU list and frozen Qwen3-32B SPCR candidate label.
GPU_LIST=${1:?physical GPU list required}
LABEL=${2:?candidate label required}

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen32_lm_eval044_rescore_20261025"
OUT="$QUEUE_ROOT/$LABEL"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SOURCE=/data01/home/zukang.xu/.cache/models/Qwen3-32B
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"
CANDIDATE="$RESULT_ROOT/$LABEL"

case "$LABEL" in
  qwen3_32b_spcr_e13_b035g055_canary2p2_20261023-211500)
    MODEL_KEY=qwen3_32b_spcr_e13_b0p35_g0p55
    ;;
  qwen3_32b_spcr_e13_b035g060_20261024-032418)
    MODEL_KEY=qwen3_32b_spcr_e13_b0p35_g0p60
    ;;
  *)
    echo "unsupported frozen candidate label: $LABEL" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT"
if [[ -e "$OUT/COMPLETED.txt" ]]; then
  echo "candidate already rescored under lm-eval 0.4.4: $LABEL" >&2
  exit 0
fi
trap 'rc=$?; printf "status=failed\nexit_code=%s\nfailed_at=%s\n" "$rc" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"; exit "$rc"' ERR

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$RUNTIME_ROOT/code:$RUNTIME_ROOT/code/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

printf 'gpus=%s\nlabel=%s\nmodel_key=%s\nmodel=%s\nstarted_at=%s\n' \
  "$GPU_LIST" "$LABEL" "$MODEL_KEY" "$CANDIDATE/quality/quality/final/model" "$(date --iso-8601=seconds)" > "$OUT/config.txt"

"$PYTHON" -u "$PROJECT_ROOT/code/research_propagation/rescore_qwen32_six_tasks_lm_eval_0_4_4_20261025.py" \
  --candidate-dir "$CANDIDATE" --lane "$LABEL" --model-key "$MODEL_KEY" \
  --source "$SOURCE" --anchor "$ANCHOR" --max-memory-per-gpu 24GiB --batch-size 1 \
  > "$OUT/stdout.log" 2>&1

RESULT_DIR=$(find "$CANDIDATE/quality" -maxdepth 1 -type d -name 'rescore_lm_eval_0_4_4_*' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d ' ' -f 2-)
printf 'status=complete\ncompleted_at=%s\nresult_dir=%s\nresult_summary=%s\n' \
  "$(date --iso-8601=seconds)" "$RESULT_DIR" "$RESULT_DIR/result_summary.json" > "$OUT/COMPLETED.txt"
