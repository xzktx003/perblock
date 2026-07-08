#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$RESEARCH_ROOT/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data01/home/chenzx/model/Qwen3-8B}"
REFERENCE_DATASET="${REFERENCE_DATASET:-$WORKSPACE_ROOT/research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl}"
TARGET_DATASET="${TARGET_DATASET:-$RESEARCH_ROOT/data/gsm8k_train_official.jsonl}"
RESULTS_DIR="${RESULTS_DIR:-$RESEARCH_ROOT/results/qwen3_8b_channel_anchor}"
FIGURES_DIR="${FIGURES_DIR:-$RESEARCH_ROOT/figures}"
REPORT_PATH="${REPORT_PATH:-$RESEARCH_ROOT/REPORT.md}"
DEVICE="${DEVICE:-cuda:2}"
MAX_REFERENCE_SAMPLES="${MAX_REFERENCE_SAMPLES:-128}"
MAX_TARGET_SAMPLES="${MAX_TARGET_SAMPLES:-0}"
LOG_EVERY="${LOG_EVERY:-64}"
CACHE_CLEAR_EVERY="${CACHE_CLEAR_EVERY:-64}"
PREPARE_GSM8K="${PREPARE_GSM8K:-1}"
PREPARE_GSM8K_FORCE="${PREPARE_GSM8K_FORCE:-0}"
SAVE_TARGET_RESPONSE_MATRIX="${SAVE_TARGET_RESPONSE_MATRIX:-0}"

if [[ "$PREPARE_GSM8K" == "1" ]]; then
  prepare_args=(
    --output-path "$TARGET_DATASET"
  )
  if [[ "$PREPARE_GSM8K_FORCE" == "1" ]]; then
    prepare_args+=(--force)
  fi
  "$PYTHON_BIN" "$SCRIPT_DIR/prepare_official_gsm8k_train.py" "${prepare_args[@]}"
fi

analysis_args=(
  --model "$MODEL_PATH"
  --reference-dataset "$REFERENCE_DATASET"
  --target-dataset "$TARGET_DATASET"
  --reference-name wikitext2
  --target-name gsm8k
  --out-dir "$RESULTS_DIR"
  --max-reference-samples "$MAX_REFERENCE_SAMPLES"
  --max-target-samples "$MAX_TARGET_SAMPLES"
  --max-length 512
  --device "$DEVICE"
  --dtype bfloat16
  --channel-metric mean_square
  --report-top-k 32
  --overlap-top-k 64
  --log-every "$LOG_EVERY"
  --cache-clear-every "$CACHE_CLEAR_EVERY"
)

if [[ "$SAVE_TARGET_RESPONSE_MATRIX" == "1" ]]; then
  analysis_args+=(--save-target-response-matrix)
fi

report_args=(
  --results-dir "$RESULTS_DIR"
  --figures-dir "$FIGURES_DIR"
  --report-path "$REPORT_PATH"
  --top-k-figure 32
  --example-count 3
)

"$PYTHON_BIN" "$SCRIPT_DIR/analyze_channel_gradient_anchor.py" "${analysis_args[@]}"
"$PYTHON_BIN" "$SCRIPT_DIR/generate_report.py" "${report_args[@]}"