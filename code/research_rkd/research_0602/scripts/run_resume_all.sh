#!/usr/bin/env bash
# Resume qwen3_8b eval only (priority: MSE+CH → MSE+RCA → CH-RKL → T-RKL).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/../.."
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
chmod +x "$ROOT/scripts/run_eval_sequential.sh"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$ROOT/logs/run_resume_all.log"; }

log "=== GPU0: qwen3_8b eval (hybrids first) ==="
CUDA_VISIBLE_DEVICES=0 bash "$ROOT/scripts/run_eval_parallel_gpu.sh" 0 qwen3_8b \
  >> "$ROOT/logs/gpu0_qwen3_eval.log" 2>&1
"$PY" "$ROOT/scripts/build_report.py"
log "=== done ==="
