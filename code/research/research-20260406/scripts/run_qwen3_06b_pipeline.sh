#!/bin/bash
# End-to-end pipeline for Qwen3-0.6B: quantize + evaluate
# Usage: bash run_qwen3_06b_pipeline.sh
set -e

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
SCRIPTS_DIR=$(dirname "$0")
RESEARCH_DIR=$(dirname "$SCRIPTS_DIR")
RESULTS_DIR="${RESEARCH_DIR}/results"
DATA_DIR="${RESEARCH_DIR}/data"
MODEL=/data01/home/chenzx/model/Qwen3-0.6B
SUITE_DIR="${DATA_DIR}/benchmark_suite"

# GPU assignments
GPU_AR=4    # AutoRound quantization
GPU_GPTQ=5  # GPTQ quantization
GPU_EVAL=6  # Benchmark evaluation

echo "=== Qwen3-0.6B Pipeline ==="
echo "Model: ${MODEL}"
echo "Results: ${RESULTS_DIR}"

# Define calibration datasets to compare
declare -A CALIB_DATASETS
CALIB_DATASETS[existing_mix4]="${DATA_DIR}/existing_calibration_sets/existing_mix4_128x512.jsonl"
CALIB_DATASETS[gep_pool]="${DATA_DIR}/qwen3_06b/gep_pool_128x512.jsonl"
CALIB_DATASETS[random_gen]="${DATA_DIR}/qwen3_06b/random_128x512.jsonl"

for DS_NAME in "${!CALIB_DATASETS[@]}"; do
    DS_PATH="${CALIB_DATASETS[$DS_NAME]}"
    if [ ! -f "$DS_PATH" ]; then
        echo "SKIP ${DS_NAME}: ${DS_PATH} not found"
        continue
    fi
    
    echo ""
    echo "=== Processing ${DS_NAME} ==="
    
    # --- AutoRound Quantization ---
    AR_OUT="${RESULTS_DIR}/qwen3_06b_${DS_NAME}/autoround"
    if [ ! -d "$AR_OUT" ]; then
        echo "[AutoRound] Quantizing ${DS_NAME}..."
        cd "${SCRIPTS_DIR}"
        CUDA_VISIBLE_DEVICES=${GPU_AR} ${PYTHON} quantize_calib_dataset.py \
            --model "${MODEL}" \
            --dataset "${DS_PATH}" \
            --output-dir "${AR_OUT}" \
            --seqlen 512 --nsamples 128 --iters 200 --batch-size 8 \
            --device-map 0 --trust-remote-code \
            2>&1 | tee "${RESULTS_DIR}/qwen3_06b_${DS_NAME}/autoround.log"
    else
        echo "[AutoRound] ${DS_NAME} already quantized, skipping."
    fi
    
    # --- GPTQ Quantization ---
    GPTQ_OUT="${RESULTS_DIR}/qwen3_06b_${DS_NAME}/gptq"
    if [ ! -d "$GPTQ_OUT" ]; then
        echo "[GPTQ] Quantizing ${DS_NAME}..."
        cd "${SCRIPTS_DIR}"
        CUDA_VISIBLE_DEVICES=${GPU_GPTQ} ${PYTHON} quantize_with_gptqmodel.py \
            --model "${MODEL}" \
            --dataset "${DS_PATH}" \
            --output-dir "${GPTQ_OUT}" \
            --bits 4 --group-size 128 --batch-size 1 \
            --device cuda:0 --trust-remote-code \
            2>&1 | tee "${RESULTS_DIR}/qwen3_06b_${DS_NAME}/gptq.log"
    else
        echo "[GPTQ] ${DS_NAME} already quantized, skipping."
    fi
done

echo ""
echo "=== All quantizations complete. Now run evaluations. ==="

# --- Benchmark Evaluation ---
for DS_NAME in "${!CALIB_DATASETS[@]}"; do
    AR_OUT="${RESULTS_DIR}/qwen3_06b_${DS_NAME}/autoround"
    GPTQ_OUT="${RESULTS_DIR}/qwen3_06b_${DS_NAME}/gptq"
    
    # Evaluate AutoRound
    EVAL_AR="${RESULTS_DIR}/qwen3_06b_${DS_NAME}/benchmark_autoround.json"
    if [ -d "$AR_OUT" ] && [ ! -f "$EVAL_AR" ]; then
        echo "[Eval] ${DS_NAME} AutoRound..."
        cd "${SCRIPTS_DIR}"
        CUDA_VISIBLE_DEVICES=${GPU_EVAL} ${PYTHON} evaluate_benchmark_suite.py \
            --suite-dir "${SUITE_DIR}" \
            --model-spec "${DS_NAME}_autoround|hf|${AR_OUT}" \
            --out-file "${EVAL_AR}" \
            --device cuda:0 --dtype bfloat16 --trust-remote-code
    fi
    
    # Evaluate GPTQ
    EVAL_GPTQ="${RESULTS_DIR}/qwen3_06b_${DS_NAME}/benchmark_gptq.json"
    if [ -d "$GPTQ_OUT" ] && [ ! -f "$EVAL_GPTQ" ]; then
        echo "[Eval] ${DS_NAME} GPTQ..."
        cd "${SCRIPTS_DIR}"
        CUDA_VISIBLE_DEVICES=${GPU_EVAL} ${PYTHON} evaluate_benchmark_suite.py \
            --suite-dir "${SUITE_DIR}" \
            --model-spec "${DS_NAME}_gptq|gptqmodel|${GPTQ_OUT}" \
            --out-file "${EVAL_GPTQ}" \
            --device cuda:0 --trust-remote-code
    fi
done

echo ""
echo "=== Pipeline complete ==="
