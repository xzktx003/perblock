#!/usr/bin/env bash
# Master pipeline: quantize all methods sequentially on GPU 7, then evaluate
# Usage: setsid -f bash scripts/run_master_pipeline.sh >> logs/master_pipeline.log 2>&1 &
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
ANALYSIS_PATH="$ROOT/results/weight_distribution_analysis.json"

RESULTS_DIR="$ROOT/results/qwen3_8b/bit4"
MODELS_DIR="$RESULTS_DIR/models"
mkdir -p "$MODELS_DIR" "$ROOT/logs"

# Calibration data paths
CALIB_DATA="$WORKSPACE/research/research_0528/exp1_biased_calib/data"
ARABIC_DATASET="${CALIB_DATA}/arabic_calib.jsonl:concat=True"
GSM8K_DATASET="${CALIB_DATA}/gsm8k_math_calib.jsonl:concat=True"
PILE_DATASET="NeelNanda/pile-10k"

# FP reference for eval
FP_REF="$WORKSPACE/research_rkd/research_0609/results/qwen3_8b/fp_eval.json"
EVAL_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

export CUDA_VISIBLE_DEVICES=$GPU

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

quantize() {
    local name="$1" mode="$2" dataset="$3" mid_obj="${4:-huber}"
    local out_dir="$MODELS_DIR/$name"
    if [[ -d "$out_dir" && -f "$out_dir/exp_config.json" ]]; then
        log "SKIP quant $name (exists)"
        return 0
    fi
    log "START quant: $name (mode=$mode, calib=$dataset)"
    $PY "$QUANT_SCRIPT" \
        --model "$MODEL" \
        --output-dir "$out_dir" \
        --dataset "$dataset" \
        --middle-objective "$mid_obj" \
        --last-objective band_rkl_kl_joint \
        --last-block "$LAST_BLOCK" \
        --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
        --batch-size 8 --device-map 0 --seed 42 \
        --trust-remote-code --force-llm-mode \
        --topk 64 --num-positions 32 \
        --lr-scheduler cosine --eta-min-ratio 0.05 \
        --temperature 0.65 --lambda-fwd-kl 0.1 \
        --huber-delta 1.0 \
        --adaptive-mode "$mode" \
        --analysis-path "$ANALYSIS_PATH" \
        --experiment-name "$name"
    log "DONE quant: $name"
}

evaluate() {
    local name="$1" tasks="$2"
    local model_dir="$MODELS_DIR/$name"
    local out_json="$RESULTS_DIR/eval.${name}.json"
    if [[ -f "$out_json" ]]; then
        log "SKIP eval $name (exists)"
        return 0
    fi
    if [[ ! -d "$model_dir" ]]; then
        log "ERROR: model not found $model_dir"
        return 1
    fi
    log "START eval: $name"

    $PY "$EVAL_SCRIPT" \
        --model-spec "${name}=${model_dir}" \
        --tasks "$tasks" \
        --out-file "$out_json" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --allow-missing-fp
    log "DONE eval: $name"
}

# === Phase 1: Pile-10k calibration ===
log "=== PHASE 1: Pile-10k calibration ==="
quantize "lalw_pile" "lalw" "NeelNanda/pile-10k" "huber"
quantize "als_pile" "als" "NeelNanda/pile-10k" "huber"
quantize "lalw_als_pile" "lalw_als" "NeelNanda/pile-10k" "huber"

# === Phase 2: Arabic calibration (data shift) ===
log "=== PHASE 2: Arabic calibration ==="
quantize "lalw_arabic" "lalw" "$ARABIC_DATASET" "huber"
quantize "als_arabic" "als" "$ARABIC_DATASET" "huber"
quantize "lalw_als_arabic" "lalw_als" "$ARABIC_DATASET" "huber"

# === Phase 3: GSM8K calibration ===
log "=== PHASE 3: GSM8K calibration ==="
quantize "lalw_gsm8k" "lalw" "$GSM8K_DATASET" "huber"
quantize "lalw_als_gsm8k" "lalw_als" "$GSM8K_DATASET" "huber"

# === Phase 4: Evaluations ===
log "=== PHASE 4: Evaluations ==="
for name in lalw_pile als_pile lalw_als_pile \
            lalw_arabic als_arabic lalw_als_arabic \
            lalw_gsm8k lalw_als_gsm8k; do
    evaluate "$name" "$EVAL_TASKS" || true
done

log "=== ALL DONE ==="
