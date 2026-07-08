#!/usr/bin/env bash
# qwen3_8b eval on GPU 0 (hybrids first). Set RUN_QWEN35=1 to also start GPU6 qwen35 pipeline.
#
# Usage: bash run_parallel.sh [gpu_qwen3]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU_QWEN3=${1:-0}
GPU_QWEN35=${2:-6}
MSE_REUSE="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results"
FP_REUSE="$MSE_REUSE"

log() { echo "[$(date '+%F %T')] $*"; }

setup_model_assets() {
  local model_id=$1
  local res="$ROOT/results/$model_id"
  mkdir -p "$res/bit4/models"
  if [ ! -f "$res/fp_eval.json" ] && [ -f "$FP_REUSE/$model_id/fp_eval.json" ]; then
    log "copy fp_eval for $model_id"
    cp "$FP_REUSE/$model_id/fp_eval.json" "$res/fp_eval.json"
  fi
  if [ ! -e "$res/bit4/models/mse/config.json" ] && [ -f "$MSE_REUSE/$model_id/bit4/models/mse/config.json" ]; then
    log "link mse for $model_id"
    ln -sfn "$MSE_REUSE/$model_id/bit4/models/mse" "$res/bit4/models/mse"
  fi
}

chmod +x "$ROOT/scripts/run_eval_sequential.sh"

setup_model_assets qwen3_8b

if [ "${RUN_QWEN35:-0}" = "1" ]; then
  setup_model_assets qwen35_9b
  log "start GPU${GPU_QWEN35} pipeline: qwen35_9b quant + eval"
  (
    CUDA_VISIBLE_DEVICES="$GPU_QWEN35" bash "$ROOT/scripts/run_quant_model.sh" "$GPU_QWEN35" qwen35_9b
    CUDA_VISIBLE_DEVICES="$GPU_QWEN35" bash "$ROOT/scripts/run_eval_sequential.sh" "$GPU_QWEN35" qwen35_9b
  ) > "$ROOT/logs/gpu${GPU_QWEN35}_qwen35_pipeline.log" 2>&1 &
  PID_Q35=$!
  log "GPU${GPU_QWEN35} background pid=$PID_Q35"
else
  log "qwen35_9b paused (set RUN_QWEN35=1 to enable)"
  PID_Q35=""
fi

if pgrep -f "run_eval_sequential.sh ${GPU_QWEN3} qwen3_8b" >/dev/null 2>&1; then
  log "GPU${GPU_QWEN3} qwen3_8b eval already running"
else
  log "start GPU${GPU_QWEN3} qwen3_8b parallel eval (up to 3 jobs, 15GiB reserve)"
  CUDA_VISIBLE_DEVICES="$GPU_QWEN3" bash "$ROOT/scripts/run_eval_parallel_gpu.sh" "$GPU_QWEN3" qwen3_8b \
    2>&1 | tee -a "$ROOT/logs/gpu${GPU_QWEN3}_qwen3_eval.log"
fi

[ -n "$PID_Q35" ] && wait "$PID_Q35" || true
"$PY" "$ROOT/scripts/build_report.py"
log "done — report: $ROOT/report.md"
