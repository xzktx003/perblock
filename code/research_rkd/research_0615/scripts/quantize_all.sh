#!/usr/bin/env bash
# Quantize Qwen3.5-9B: W4-MSE + LOQ + LALW+ALS on pile/arabic/gsm8k
# Uses GPU 0 and GPU 7 in parallel
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
QUANTIZE_MSE="$WORKSPACE/research_rkd/research_0609/scripts/quantize_mse_scheduled.py"
QUANTIZE_LOQ="$WORKSPACE/research_rkd/research_0609/scripts/quantize_loq.py"
QUANTIZE_ADAPTIVE="$WORKSPACE/research_rkd/research_0612/scripts/quantize_adaptive.py"

MODEL=/data01/datasets/Qwen3.5-9B
MODELS_DIR="$ROOT/results/qwen3.5_9b/bit4/models"
LAST_BLOCK="model.language_model.layers.31"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

export PYTHONPATH="${TRANSFORMERS_SRC}/src:${PYTHONPATH:-}"

ITERS=200
NSAMPLES=128
SEQLEN=512
BATCH=1

DATASET_PILE="NeelNanda/pile-10k"
DATASET_ARABIC="$WORKSPACE/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True"
DATASET_GSM8K="$WORKSPACE/research/research_0528/exp1_biased_calib/data/gsm8k_math_calib.jsonl:concat=True"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

quantize_mse() {
    local gpu=$1 dataset=$2 name=$3
    local outdir="$MODELS_DIR/$name"
    if [[ -f "$outdir/model.safetensors.index.json" ]]; then
        log "SKIP $name (exists)"
        return 0
    fi
    log "START W4-MSE: $name (GPU $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$QUANTIZE_MSE" \
        --model "$MODEL" \
        --output-dir "$outdir" \
        --dataset "$dataset" \
        --iters $ITERS --nsamples $NSAMPLES --seqlen $SEQLEN --batch-size $BATCH \
        --device-map 0 --trust-remote-code --force-llm-mode \
        --experiment-name "$name"
    log "DONE W4-MSE: $name"
}

quantize_loq() {
    local gpu=$1 dataset=$2 name=$3
    local outdir="$MODELS_DIR/$name"
    if [[ -f "$outdir/model.safetensors.index.json" ]]; then
        log "SKIP $name (exists)"
        return 0
    fi
    log "START LOQ: $name (GPU $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$QUANTIZE_LOQ" \
        --model "$MODEL" \
        --output-dir "$outdir" \
        --dataset "$dataset" \
        --last-block "$LAST_BLOCK" \
        --middle-objective huber \
        --last-objective band_rkl_kl_joint \
        --iters $ITERS --nsamples $NSAMPLES --seqlen $SEQLEN --batch-size $BATCH \
        --device-map 0 --trust-remote-code --force-llm-mode \
        --transformers-src "$TRANSFORMERS_SRC" \
        --experiment-name "$name"
    log "DONE LOQ: $name"
}

quantize_lalw_als() {
    local gpu=$1 dataset=$2 name=$3
    local outdir="$MODELS_DIR/$name"
    if [[ -f "$outdir/model.safetensors.index.json" ]]; then
        log "SKIP $name (exists)"
        return 0
    fi
    log "START LALW+ALS: $name (GPU $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$QUANTIZE_ADAPTIVE" \
        --model "$MODEL" \
        --output-dir "$outdir" \
        --dataset "$dataset" \
        --last-block "$LAST_BLOCK" \
        --middle-objective huber \
        --last-objective band_rkl_kl_joint \
        --adaptive-mode lalw_als \
        --iters $ITERS --nsamples $NSAMPLES --seqlen $SEQLEN --batch-size $BATCH \
        --device-map 0 --trust-remote-code --force-llm-mode \
        --transformers-src "$TRANSFORMERS_SRC" \
        --experiment-name "$name"
    log "DONE LALW+ALS: $name"
}

# === GPU 0: MSE(pile, arabic, gsm8k) + LOQ(pile) + LALW+ALS(pile) ===
run_gpu0() {
    quantize_mse 0 "$DATASET_PILE" "mse_pile"
    quantize_mse 0 "$DATASET_ARABIC" "mse_arabic"
    quantize_mse 0 "$DATASET_GSM8K" "mse_gsm8k"
    quantize_loq 0 "$DATASET_PILE" "loq_pile"
    quantize_lalw_als 0 "$DATASET_PILE" "lalw_als_pile"
}

# === GPU 7: LOQ(arabic, gsm8k) + LALW+ALS(arabic, gsm8k) ===
run_gpu7() {
    quantize_loq 7 "$DATASET_ARABIC" "loq_arabic"
    quantize_loq 7 "$DATASET_GSM8K" "loq_gsm8k"
    quantize_lalw_als 7 "$DATASET_ARABIC" "lalw_als_arabic"
    quantize_lalw_als 7 "$DATASET_GSM8K" "lalw_als_gsm8k"
}

"$@"
