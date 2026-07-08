#!/usr/bin/env bash
# §3 blockwise overlap: local W4-MSE (iters=200) vs 0528 full-net RKL (iters=200).
# Usage: run_blockwise_overlap_section3.sh [gpu]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"
GPU="${1:-7}"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
ANALYZE="$WORKSPACE/research_rkd/research_0518/scripts/analyze_blockwise_overlap.py"
PROMPTS="$WORKSPACE/research_rkd/research_0518/data/probe_prompts.json"
TRANSFORMERS="$WORKSPACE/research/research-20260406/third_party/transformers_main"
FIG="$ROOT/results/figures"
MSE="$ROOT/results/qwen3_8b/bit4/models/mse"
RKL="$WORKSPACE/research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/models/rkl"
LOG="$ROOT/logs/blockwise_section3_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"

[[ -f "$MSE/config.json" ]] || { echo "missing $MSE"; exit 1; }
[[ -d "$RKL" ]] || { echo "missing $RKL"; exit 1; }

mkdir -p "$FIG" "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

"$PY" "$ANALYZE" \
  --reference-model "fp=/data01/datasets/Qwen3-8B" \
  --compare-model "w4_mse=$MSE" \
  --compare-model "full_band=$RKL" \
  --prompts-file "$PROMPTS" \
  --summary-file "$FIG/blockwise_overlap_summary.json" \
  --figure-file "$FIG/blockwise_overlap_all.png" \
  --device cuda:0 --dtype bfloat16 --temperature 0.65 --topk 64 --num-positions 32 \
  --trust-remote-code --transformers-src "$TRANSFORMERS" \
  2>&1 | tee "$LOG"

"$PY" "$ROOT/scripts/plot_report_figures.py" --skip-l35 2>&1 | tee -a "$LOG" || true
"$PY" "$ROOT/scripts/update_report_figures.py" 2>&1 | tee -a "$LOG"
echo "blockwise §3 done"
