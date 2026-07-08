#!/usr/bin/env bash
# Master pipeline: Quantize + Evaluate Qwen3.5-9B
# Phase 1: quantization (GPU 0 + GPU 7 parallel)
# Phase 2: evaluation (GPU 0 + GPU 7 parallel)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [MASTER] $*"; }

log "=== Phase 1: Quantization (GPU 0 + GPU 7) ==="

# Launch GPU 0 and GPU 7 quantization in parallel
bash "$SCRIPT_DIR/quantize_all.sh" run_gpu0 &
PID_GPU0=$!
bash "$SCRIPT_DIR/quantize_all.sh" run_gpu7 &
PID_GPU7=$!

log "Waiting for quantization... GPU0=$PID_GPU0 GPU7=$PID_GPU7"
wait $PID_GPU0 || { log "ERROR: GPU0 quantization failed"; exit 1; }
wait $PID_GPU7 || { log "ERROR: GPU7 quantization failed"; exit 1; }
log "=== Phase 1 DONE ==="

log "=== Phase 2: Evaluation (GPU 0 + GPU 7) ==="

# Standard tasks: GPU0=FP+MSE, GPU7=LOQ+LALW_ALS
bash "$SCRIPT_DIR/eval_all.sh" eval_standard_g1 &
PID_STD_G1=$!
bash "$SCRIPT_DIR/eval_all.sh" eval_standard_g2 &
PID_STD_G2=$!

log "Waiting for standard eval... G1=$PID_STD_G1 G2=$PID_STD_G2"
wait $PID_STD_G1 || { log "ERROR: standard eval G1 failed"; exit 1; }
wait $PID_STD_G2 || { log "ERROR: standard eval G2 failed"; exit 1; }
log "=== Standard eval DONE ==="

# Hard tasks: GPU0=FP+MSE, GPU7=LOQ+LALW_ALS
bash "$SCRIPT_DIR/eval_all.sh" eval_hard_g1 &
PID_HARD_G1=$!
bash "$SCRIPT_DIR/eval_all.sh" eval_hard_g2 &
PID_HARD_G2=$!

log "Waiting for hard eval... G1=$PID_HARD_G1 G2=$PID_HARD_G2"
wait $PID_HARD_G1 || { log "ERROR: hard eval G1 failed"; exit 1; }
wait $PID_HARD_G2 || { log "ERROR: hard eval G2 failed"; exit 1; }
log "=== Hard eval DONE ==="

log "=== ALL PHASES COMPLETE ==="
