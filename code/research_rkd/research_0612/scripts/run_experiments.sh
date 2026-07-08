#!/usr/bin/env bash
# Run adaptive LOQ quantization experiments on GPU 7 (research_0612)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

GPU=7
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
MODEL=/data01/datasets/Qwen3-8B
LAST_BLOCK=model.layers.35
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
QUANT_SCRIPT="$SCRIPT_DIR/quantize_adaptive.py"
ANALYSIS_SCRIPT="$SCRIPT_DIR/analyze_weight_distribution.py"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
MODELS_DIR="$RESULTS_DIR/models"
ANALYSIS_PATH="$ROOT/results/weight_distribution_analysis.json"

COMMON_QUANT=(
    --model "$MODEL"
    --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200
    --batch-size 8 --seed 42 --trust-remote-code --force-llm-mode
    --topk 64 --num-positions 32
    --last-block "$LAST_BLOCK"
    --lr-scheduler cosine --eta-min-ratio 0.05
    --temperature 0.65 --lambda-fwd-kl 0.1
    --huber-delta 1.0
)

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# Step 1: Analyze weight distribution (CPU, fast)
analyze_weights() {
    if [[ -f "$ANALYSIS_PATH" ]]; then
        log "Weight analysis already exists: $ANALYSIS_PATH"
        return 0
    fi
    log "Analyzing weight distribution..."
    CUDA_VISIBLE_DEVICES="" $PY "$ANALYSIS_SCRIPT" \
        --model "$MODEL" --output "$ROOT/results" --device cpu
}

# Step 2: Quantize with different adaptive modes
quantize_one() {
    local name="$1" mode="$2" dataset="$3" mid_obj="${4:-huber}"
    local out_dir="$MODELS_DIR/$name"
    if [[ -d "$out_dir" && -f "$out_dir/exp_config.json" ]]; then
        log "SKIP $name (already exists)"
        return 0
    fi
    log "Quantizing: $name (mode=$mode, dataset=$dataset, mid=$mid_obj)"
    CUDA_VISIBLE_DEVICES=$GPU $PY "$QUANT_SCRIPT" \
        "${COMMON_QUANT[@]}" \
        --output-dir "$out_dir" \
        --dataset "$dataset" \
        --middle-objective "$mid_obj" \
        --last-objective band_rkl_kl_joint \
        --adaptive-mode "$mode" \
        --analysis-path "$ANALYSIS_PATH" \
        --device-map 0 \
        --experiment-name "$name"
}

# Step 3: Evaluate
evaluate_one() {
    local name="$1" tasks="$2"
    local model_dir="$MODELS_DIR/$name"
    local out_json="$RESULTS_DIR/eval.${name}.json"
    if [[ -f "$out_json" ]]; then
        log "SKIP eval $name (already exists)"
        return 0
    fi
    if [[ ! -d "$model_dir" ]]; then
        log "ERROR: model dir not found: $model_dir"
        return 1
    fi
    log "Evaluating: $name on [$tasks]"

    # Prepare FP reference
    local FP_REF="$WORKSPACE/research_rkd/research_0609/results/qwen3_8b/fp_eval.json"
    local REUSE_ARGS=""
    if [[ -f "$FP_REF" ]]; then
        REUSE_ARGS="--reuse-fp-results-file $FP_REF"
    fi

    CUDA_VISIBLE_DEVICES=$GPU $PY "$EVAL_SCRIPT" \
        --model-spec "${name}=${model_dir}" \
        --tasks "$tasks" \
        --out-file "$out_json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        $REUSE_ARGS
}

EVAL_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

run_pile_experiments() {
    local dataset="NeelNanda/pile-10k"

    # Base LOQ (Huber + Band-RKL, no adaptive — same as 0609 ⑤ but re-run for consistency)
    quantize_one "base_loq_pile" "none" "$dataset" "huber"

    # LALW only
    quantize_one "lalw_pile" "lalw" "$dataset" "huber"

    # ALS only
    quantize_one "als_pile" "als" "$dataset" "huber"

    # LALW + ALS
    quantize_one "lalw_als_pile" "lalw_als" "$dataset" "huber"
}

run_gsm8k_experiments() {
    local dataset="gsm8k"

    quantize_one "base_loq_gsm8k" "none" "$dataset" "huber"
    quantize_one "lalw_gsm8k" "lalw" "$dataset" "huber"
    quantize_one "lalw_als_gsm8k" "lalw_als" "$dataset" "huber"
}

run_arabic_experiments() {
    local dataset="arabic"

    quantize_one "base_loq_arabic" "none" "$dataset" "huber"
    quantize_one "lalw_arabic" "lalw" "$dataset" "huber"
    quantize_one "lalw_als_arabic" "lalw_als" "$dataset" "huber"
}

run_evaluations() {
    for name in base_loq_pile lalw_pile als_pile lalw_als_pile \
                base_loq_gsm8k lalw_gsm8k lalw_als_gsm8k \
                base_loq_arabic lalw_arabic lalw_als_arabic; do
        evaluate_one "$name" "$EVAL_TASKS" || true
    done
}

# Main
case "${1:-all}" in
    analyze) analyze_weights ;;
    pile) analyze_weights && run_pile_experiments ;;
    gsm8k) analyze_weights && run_gsm8k_experiments ;;
    arabic) analyze_weights && run_arabic_experiments ;;
    eval) run_evaluations ;;
    all)
        analyze_weights
        run_pile_experiments
        run_gsm8k_experiments
        run_arabic_experiments
        run_evaluations
        ;;
    *) echo "Usage: $0 {analyze|pile|gsm8k|arabic|eval|all}" ;;
esac
