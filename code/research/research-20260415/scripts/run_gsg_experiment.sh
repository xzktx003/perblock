#!/usr/bin/env bash
set -euo pipefail

# GSG Experiment Pipeline:
#   Phase 2: Quantize with each calib set + evaluate on benchmarks
#   Phase 3: Collect + compare results
#
# Usage:
#   bash run_gsg_experiment.sh              # run quant+eval+compare
#   bash run_gsg_experiment.sh quant        # only quant+eval
#   bash run_gsg_experiment.sh compare      # only comparison

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
RESEARCH_DIR="$SCRIPT_DIR/.."
DATA_DIR="$RESEARCH_DIR/data"
RESULTS_DIR="$RESEARCH_DIR/results"

PYTHON="/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python"
MODEL_DIR="/data01/home/chenzx/model"
CALIB_DIR="$PROJECT_ROOT/calib_dataset_128samples_512seqlen"
TRANSFORMERS_SRC="$PROJECT_ROOT/research/research-20260403/third_party/transformers_main"

PHASE="${1:-all}"

mkdir -p "$DATA_DIR" "$RESULTS_DIR"

# Fair comparison requires a shorter context than the folder name suggests.
QUANT_SEQLEN=256

MODELS=("Qwen3-8B" "Qwen3.5-9B")
CALIB_NAMES=("gpqa" "gsm8k" "humaneval" "mmlu" "gsg")
EVAL_TASKS="arc_challenge,hellaswag,piqa,mmlu,winogrande,openbookqa"
EVAL_BS=32

declare -A CALIB_PATHS
CALIB_PATHS["gpqa"]="$CALIB_DIR/gpqa_calib.json"
CALIB_PATHS["gsm8k"]="$CALIB_DIR/gsm8k_train_calib.json"
CALIB_PATHS["humaneval"]="$CALIB_DIR/humaneval_calib.json"
CALIB_PATHS["mmlu"]="$CALIB_DIR/mmlu_val_calib.json"


model_batch_size() {
    local model_name="$1"
    if [[ "$model_name" == "Qwen3.5-9B" ]]; then
        echo 1
    else
        echo 8
    fi
}


run_quant_eval() {
    echo ""
    echo "============================================================"
    echo " Phase 2: Quantize + Evaluate"
    echo "============================================================"

    local pids=()
    local gpu_idx=0

    for model_name in "${MODELS[@]}"; do
        local model_path="$MODEL_DIR/$model_name"
        local gpu="cuda:${gpu_idx}"
        local log="$RESULTS_DIR/quant_eval_${model_name}.log"
        local batch_size
        batch_size="$(model_batch_size "$model_name")"
        local extra_args=()

        if [[ "$model_name" == "Qwen3.5-9B" ]]; then
            extra_args=(--transformers-src "$TRANSFORMERS_SRC" --force-llm-mode)
        fi

        (
            echo "[$model_name] Starting on $gpu"
            for calib_name in "${CALIB_NAMES[@]}"; do
                local eval_out="$RESULTS_DIR/eval_${model_name}_${calib_name}.json"

                if [[ -f "$eval_out" ]]; then
                    echo "[$model_name/$calib_name] SKIP - already exists"
                    continue
                fi

                local calib_path
                if [[ "$calib_name" == "gsg" ]]; then
                    calib_path="$DATA_DIR/gsg_calib_${model_name}.json"
                    if [[ ! -f "$calib_path" ]]; then
                        echo "[$model_name/gsg] SKIP - GSG calib data not found"
                        continue
                    fi

                    local n_lines
                    n_lines=$(wc -l < "$calib_path")
                    if [[ "$n_lines" -lt 128 ]]; then
                        echo "[$model_name/gsg] SKIP - only $n_lines/128 samples"
                        continue
                    fi
                else
                    calib_path="${CALIB_PATHS[$calib_name]}"
                fi

                echo ""
                echo ">>> [$model_name/$calib_name] Quantize + Eval on $gpu"

                "$PYTHON" "$SCRIPT_DIR/quantize_and_eval.py" \
                    --model "$model_path" \
                    --calib-path "$calib_path" \
                    --calib-name "$calib_name" \
                    --output-dir "$RESULTS_DIR" \
                    --device "$gpu" \
                    --tasks "$EVAL_TASKS" \
                    --eval-bs "$EVAL_BS" \
                    --scheme W4A16 \
                    --iters 200 \
                    --seqlen "$QUANT_SEQLEN" \
                    --nsamples 128 \
                    --batch-size "$batch_size" \
                    "${extra_args[@]}" \
                    || echo "[WARN] Failed: ${model_name}/${calib_name}"

                echo "[DONE] ${model_name}/${calib_name}"
            done
            echo "[$model_name] All calibration sets completed"
        ) > "$log" 2>&1 &

        pids+=("$!")
        echo "Launched ${model_name} on $gpu (PID $!) -> $log"
        gpu_idx=$((gpu_idx + 1))
    done

    echo ""
    echo "Waiting for ${#pids[@]} model pipelines to complete..."

    local failed=0
    local idx
    for idx in "${!pids[@]}"; do
        if ! wait "${pids[$idx]}"; then
            echo "[ERROR] ${MODELS[$idx]} pipeline failed (PID ${pids[$idx]})"
            failed=$((failed + 1))
        else
            echo "[OK] ${MODELS[$idx]} pipeline completed"
        fi
    done

    if [[ "$failed" -gt 0 ]]; then
        echo "[WARN] $failed pipeline(s) failed. Check logs in $RESULTS_DIR/"
    fi

    echo ""
    echo "[Phase 2 DONE]"
}


run_compare() {
    echo ""
    echo "============================================================"
    echo " Phase 3: Compare Results"
    echo "============================================================"

    "$PYTHON" "$SCRIPT_DIR/collect_results.py" \
        --results-dir "$RESULTS_DIR" \
        --models "${MODELS[@]}" \
        --calibs "${CALIB_NAMES[@]}"
}


case "$PHASE" in
    quant|quantize)
        run_quant_eval
        ;;
    compare)
        run_compare
        ;;
    all)
        run_quant_eval
        run_compare
        ;;
    *)
        echo "Usage: $0 {quant|compare|all}"
        exit 1
        ;;
esac

echo ""
echo "============================================================"
echo " Experiment finished: $PHASE"
echo " Results: $RESULTS_DIR"
echo "============================================================"
