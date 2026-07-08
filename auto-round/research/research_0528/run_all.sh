#!/usr/bin/env bash
set -euo pipefail

# Master orchestration script for research_0528
# Runs both experiments sequentially (or in parallel on different GPUs)

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python

MODE="${1:-sequential}"  # sequential | parallel

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

case "$MODE" in
  sequential)
    log "Running experiments sequentially..."
    log "=== Experiment 1: Biased Calibration (GPU 0) ==="
    bash "$ROOT/exp1_biased_calib/scripts/run_experiment.sh" 0
    log "=== Experiment 2: RKL Loss (GPU 6) ==="
    bash "$ROOT/exp2_rkl_loss/scripts/run_experiment.sh" 6
    ;;
  parallel)
    log "Running experiments in parallel (exp1 on GPU 0, exp2 on GPU 6)..."
    bash "$ROOT/exp1_biased_calib/scripts/run_experiment.sh" 0 &
    PID1=$!
    bash "$ROOT/exp2_rkl_loss/scripts/run_experiment.sh" 6 &
    PID2=$!
    log "Waiting for exp1 (PID=$PID1) and exp2 (PID=$PID2)..."
    wait $PID1 && log "Exp1 done." || log "Exp1 FAILED."
    wait $PID2 && log "Exp2 done." || log "Exp2 FAILED."
    ;;
  exp1)
    log "Running only Experiment 1 (GPU ${2:-0})..."
    bash "$ROOT/exp1_biased_calib/scripts/run_experiment.sh" "${2:-0}"
    ;;
  exp2)
    log "Running only Experiment 2 (GPU ${2:-6})..."
    bash "$ROOT/exp2_rkl_loss/scripts/run_experiment.sh" "${2:-6}"
    ;;
  report)
    log "Building reports only..."
    ;;
  *)
    echo "Usage: $0 {sequential|parallel|exp1|exp2|report} [gpu_id]"
    exit 1
    ;;
esac

# Build individual reports
log "Building experiment reports..."
"$PY" "$ROOT/exp1_biased_calib/scripts/build_report.py"
"$PY" "$ROOT/exp2_rkl_loss/scripts/build_report.py"

# Build final combined report
log "Building combined report..."
"$PY" "$ROOT/shared/build_final_report.py"

log "All done. Final report: $ROOT/report.md"
