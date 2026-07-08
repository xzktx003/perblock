#!/usr/bin/env bash
# Full 0608 pipeline: simulate -> probe -> quant -> early screen -> full eval
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU="${1:-0}"

mkdir -p "$ROOT/logs" "$ROOT/results/qwen3_8b/bit4/models"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# Symlink MSE + fp_eval + baseline
MSE_SRC="$ROOT/../../research/research_0528/exp2_rkl_loss/results/qwen3_8b"
BASE_SRC="$ROOT/../research_0605/results/qwen3_8b/bit4/models/band_rkl_lr025"
mse_link="$ROOT/results/qwen3_8b/bit4/models/mse"
fp_eval="$ROOT/results/qwen3_8b/fp_eval.json"
base_link="$ROOT/results/qwen3_8b/bit4/models/band_rkl_a025_t065"

[[ ! -e "$mse_link" && -f "$MSE_SRC/bit4/models/mse/config.json" ]] && ln -sfn "$MSE_SRC/bit4/models/mse" "$mse_link"
[[ ! -f "$fp_eval" && -f "$MSE_SRC/fp_eval.json" ]] && cp "$MSE_SRC/fp_eval.json" "$fp_eval"
[[ ! -e "$base_link" && -f "$BASE_SRC/config.json" ]] && ln -sfn "$BASE_SRC" "$base_link"

log "Step 1: analytic simulation"
"$PY" "$ROOT/scripts/simulate_band_rkl_tune.py"

log "Step 2: GPU probe top candidates"
"$PY" "$ROOT/scripts/simulate_band_rkl_tune.py" --gpu-probe --probe-top 4 --probe-iters 80 --probe-nsamples 64

SELECTED=$("$PY" -c "
import json
d=json.load(open('$ROOT/results/simulation.json'))
print(' '.join(d['selected_for_full_run']))
")

log "Selected for full run: $SELECTED"

PASSED=()
for name in $SELECTED; do
  if [[ "$name" == "a025_t065" ]]; then
    log "Reuse baseline $name"
    PASSED+=("$name")
    continue
  fi
  log "Quantize $name"
  bash "$ROOT/scripts/run_quant_one.sh" "$name" "$GPU" || { log "quant failed $name"; continue; }

  log "Early eval $name"
  if bash "$ROOT/scripts/run_early_eval.sh" "$name" "$GPU" 0.012; then
    PASSED+=("$name")
  else
    log "REJECT $name after early screen"
  fi
done

log "Passed early screen: ${PASSED[*]}"
for name in "${PASSED[@]}"; do
  log "Full eval $name"
  bash "$ROOT/scripts/run_full_eval.sh" "$name" "$GPU"
done

log "Build report"
"$PY" "$ROOT/scripts/build_report.py"
log "Pipeline done"
