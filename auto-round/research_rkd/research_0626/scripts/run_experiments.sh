#!/usr/bin/env bash
# Hidden-state similarity-selective LOQ quantization (research_0626, redesigned).
#
# Step 1: For each calib set (pile-10k, arabic, gsm8k), run the FP model once,
#         record every block's post-residual hidden states, and rank blocks by
#         cosine similarity to the last block's output hidden states.
# Step 2: Quantize each calib set with its OWN band layers (last + top-k most
#         similar middle layers) using Band-RKL; other middle layers use
#         LALW+ALS (reused from 0612).
#
# All runs go on GPU 7 (per user request to free GPU 0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
MODEL=/data01/datasets/Qwen3-8B
LAST_BLOCK=model.layers.35
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"
ANALYZE_SCRIPT="$SCRIPT_DIR/analyze_hiddenstate_similarity.py"
QUANT_SCRIPT="$SCRIPT_DIR/quantize_simselect.py"

CALIB_DATA="$WORKSPACE/research/research_0528/exp1_biased_calib/data"
PILE_DATASET="NeelNanda/pile-10k"
ARABIC_DATASET="${CALIB_DATA}/arabic_calib.jsonl:concat=True"
GSM8K_DATASET="${CALIB_DATA}/gsm8k_math_calib.jsonl:concat=True"

LALW_ANALYSIS="$WORKSPACE/research_rkd/research_0612/results/weight_distribution_analysis.json"

RESULTS_DIR="$ROOT/results"
MODELS_DIR="$ROOT/results/qwen3_8b/bit4/models"
LOGS_DIR="$ROOT/logs"
mkdir -p "$RESULTS_DIR" "$MODELS_DIR" "$LOGS_DIR"

GPU=7
SIM_TOPK=1   # only the single most-similar middle layer (L34) + last layer (L35) use Band-RKL

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# --------------------------------------------------------------------------- #
# Step 1: hidden-state similarity analysis per calib set
# --------------------------------------------------------------------------- #
analyze_one() {
    local name="$1" dataset="$2"
    local json_out="$RESULTS_DIR/hiddenstate_sim_${name}.json"
    local log_file="$LOGS_DIR/hs_sim.${name}.log"
    if [[ -f "$json_out" ]]; then
        log "SKIP analyze $name (JSON exists: $json_out)"
        return 0
    fi
    log "Analyzing hidden-state similarity: $name (dataset=$dataset, GPU=$GPU)"
    CUDA_VISIBLE_DEVICES=$GPU $PY "$ANALYZE_SCRIPT" \
        --model "$MODEL" --dataset "$dataset" --output-name "hiddenstate_sim_${name}" \
        --results-dir "$RESULTS_DIR" --last-block "$LAST_BLOCK" \
        --seqlen 512 --nsamples 128 --batch-size 8 --seed 42 \
        --device-map 0 --sim-topk "$SIM_TOPK" --dtype fp16 \
        --trust-remote-code --force-llm-mode \
        --transformers-src "$TRANSFORMERS_SRC" \
        > "$log_file" 2>&1
    log "Done analyzing $name -> $json_out"
}

log "=== STEP 1: hidden-state similarity analysis ==="
analyze_one "pile"   "$PILE_DATASET"
analyze_one "arabic" "$ARABIC_DATASET"
analyze_one "gsm8k"  "$GSM8K_DATASET"

# --------------------------------------------------------------------------- #
# Step 2: quantization per calib set with its own band layers
# --------------------------------------------------------------------------- #
quantize_one() {
    local name="$1" dataset="$2"
    local out_dir="$MODELS_DIR/simselect_${name}"
    local sim_json="$RESULTS_DIR/hiddenstate_sim_${name}.json"
    local log_file="$LOGS_DIR/quant.simselect_${name}.log"
    if [[ -d "$out_dir" && -f "$out_dir/exp_config.json" ]]; then
        log "SKIP quantize $name (model dir exists)"
        return 0
    fi
    log "Quantizing: simselect_${name} (dataset=$dataset, GPU=$GPU) using $sim_json"
    CUDA_VISIBLE_DEVICES=$GPU $PY "$QUANT_SCRIPT" \
        --model "$MODEL" \
        --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
        --batch-size 8 --seed 42 --trust-remote-code --force-llm-mode \
        --topk 64 --num-positions 32 \
        --last-block "$LAST_BLOCK" \
        --lr-scheduler cosine --eta-min-ratio 0.05 \
        --temperature 0.65 --lambda-fwd-kl 0.1 --huber-delta 1.0 \
        --similarity-path "$sim_json" \
        --sim-topk "$SIM_TOPK" --sim-primary cos_hiddenstate \
        --analysis-path "$LALW_ANALYSIS" \
        --output-dir "$out_dir" \
        --dataset "$dataset" \
        --middle-objective huber \
        --last-objective band_rkl_kl_joint \
        --device-map 0 \
        --experiment-name "simselect_${name}" \
        --transformers-src "$TRANSFORMERS_SRC" \
        > "$log_file" 2>&1
    log "Done quantizing simselect_${name} -> $out_dir"
}

log "=== STEP 2: per-calib quantization with hidden-state band layers ==="
quantize_one "pile"   "$PILE_DATASET"
quantize_one "arabic" "$ARABIC_DATASET"
quantize_one "gsm8k"  "$GSM8K_DATASET"

log "=== ALL DONE ==="
