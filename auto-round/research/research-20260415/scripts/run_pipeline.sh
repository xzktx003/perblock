#!/usr/bin/env bash
set -euo pipefail

# ====================================================================
# research-20260415:  Weight-Gradient Observation Pipeline
#
# 1) compute_weight_gradients.py — collect ∂L/∂W for each model×dataset
# 2) plot_weight_grad_heatmaps.py — generate heatmap figures
# 3) analyze_metrics.py           — compute WGI and candidate metrics
# ====================================================================

PYTHON="/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${SCRIPT_DIR}/../data"
FIG_DIR="${SCRIPT_DIR}/../figures"
RESULT_DIR="${SCRIPT_DIR}/../results"
CALIB_ROOT="/data01/home/chenzx/project/auto-round/calib_dataset_128samples_512seqlen"
MODEL_ROOT="/data01/home/chenzx/model"
TRANSFORMERS_SRC="/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main"

declare -a MODELS=(
    "Qwen3-0.6B"
    "Qwen3-4B-Instruct-2507"
    "Qwen3-8B"
    "Qwen3.5-9B"
)

declare -a DS_ARGS=(
    "gpqa:${CALIB_ROOT}/gpqa_calib.json"
    "gsm8k:${CALIB_ROOT}/gsm8k_train_calib.json"
    "humaneval:${CALIB_ROOT}/humaneval_calib.json"
    "mmlu:${CALIB_ROOT}/mmlu_val_calib.json"
)

DEVICE="${1:-cuda:0}"
MAX_SAMPLES=128
MAX_LENGTH=512

echo "============================================================"
echo " Step 1: Compute weight gradients"
echo "============================================================"
for model in "${MODELS[@]}"; do
    echo ""
    echo ">>> Model: ${model}"

    ds_flags=()
    for ds in "${DS_ARGS[@]}"; do
        ds_flags+=("--dataset" "${ds}")
    done

    extra_flags=()
    if [[ "${model}" == "Qwen3.5-9B" ]]; then
        extra_flags+=("--transformers-src" "${TRANSFORMERS_SRC}")
    fi

    $PYTHON "${SCRIPT_DIR}/compute_weight_gradients.py" \
        --model "${MODEL_ROOT}/${model}" \
        "${ds_flags[@]}" \
        --out-dir "${DATA_DIR}/${model}" \
        --max-samples ${MAX_SAMPLES} \
        --max-length ${MAX_LENGTH} \
        --device "${DEVICE}" \
        --dtype bfloat16 \
        --trust-remote-code \
        "${extra_flags[@]}"
done

echo ""
echo "============================================================"
echo " Step 2: Generate heatmap figures"
echo "============================================================"
$PYTHON "${SCRIPT_DIR}/plot_weight_grad_heatmaps.py" \
    --data-root "${DATA_DIR}" \
    --fig-dir "${FIG_DIR}"

echo ""
echo "============================================================"
echo " Step 3: Metric analysis"
echo "============================================================"
$PYTHON "${SCRIPT_DIR}/analyze_metrics.py" \
    --data-root "${DATA_DIR}" \
    --out-dir "${RESULT_DIR}"

echo ""
echo "============================================================"
echo " Pipeline complete."
echo " Data:    ${DATA_DIR}"
echo " Figures: ${FIG_DIR}"
echo " Results: ${RESULT_DIR}"
echo "============================================================"
