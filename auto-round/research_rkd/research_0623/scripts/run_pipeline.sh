#!/usr/bin/env bash
# research_0623 pipeline: structure analysis -> theory verify -> quantize -> eval
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
MODEL=/data01/datasets/Qwen3.5-9B
MODELS_DIR="$ROOT/results/qwen3.5_9b/bit4/models"
RESULTS_DIR="$ROOT/results/qwen3.5_9b/bit4"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$MODELS_DIR" "$RESULTS_DIR"

export PYTHONPATH="${TRANSFORMERS_SRC}/src:${PYTHONPATH:-}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/pipeline.log"; }

phase_analysis() {
    log "Phase 1: linear structure analysis"
    $PY "$SCRIPT_DIR/analyze_linear_structure.py" \
        --model "$MODEL" \
        --output "$ROOT/results/linear_structure_analysis.json" \
        2>&1 | tee "$LOG_DIR/analyze_structure.log"
}

phase_verify() {
    log "Phase 2: mathematical verification"
    $PY "$SCRIPT_DIR/verify_theory.py" 2>&1 | tee "$LOG_DIR/verify_theory.log"
}

phase_quantize() {
    local gpu=${1:-0}
    local name=${2:-tlas_pile}
    local force=${3:-0}
    local outdir="$MODELS_DIR/$name"
    if [[ "$force" != "1" && -f "$outdir/model.safetensors.index.json" ]]; then
        log "SKIP quantize $name (exists; set force=1 to overwrite)"
        return 0
    fi
    if [[ "$force" == "1" && -d "$outdir" ]]; then
        log "Removing existing $outdir for re-quantize"
        rm -rf "$outdir"
    fi
    log "Phase 3: RLAS quantization $name on GPU $gpu"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$SCRIPT_DIR/quantize_linear_aware.py" \
        --model "$MODEL" \
        --output-dir "$outdir" \
        --dataset "NeelNanda/pile-10k" \
        --last-block "model.layers.31" \
        --middle-objective huber \
        --last-objective band_rkl_kl_joint \
        --iters 200 --nsamples 128 --seqlen 512 --batch-size 1 \
        --device-map 0 --trust-remote-code --force-llm-mode \
        --transformers-src "$TRANSFORMERS_SRC" \
        --analysis-path "$ROOT/results/linear_structure_analysis.json" \
        --experiment-name "$name" \
        2>&1 | tee "$LOG_DIR/quantize_${name}.log"
    log "DONE quantize $name"
}

phase_eval() {
    log "Phase 4: launch eval on GPUs 0,2,7"
    bash "$SCRIPT_DIR/run_eval.sh" start
}

case "${1:-all}" in
    analysis) phase_analysis ;;
    verify) phase_verify ;;
    quantize) phase_quantize "${2:-0}" "${3:-tlas_pile}" "${4:-0}" ;;
    eval) phase_eval ;;
    all)
        phase_analysis
        phase_verify
        phase_quantize 0 tlas_pile 1
        phase_eval
        ;;
    *) echo "Usage: $0 {analysis|verify|quantize|eval|all}"; exit 1 ;;
esac
