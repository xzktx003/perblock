#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/data01/home/chenzx/project/auto-round"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python}"
BASE_MODEL="${BASE_MODEL:-/data01/home/chenzx/model/Qwen3-8B}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bfloat16}"

RESEARCH_DIR="research/research-20260512"
MANIFEST_PATH="$RESEARCH_DIR/config/experiment_manifest.json"
RESULTS_DIR="$RESEARCH_DIR/results"
DATA_DIR="$RESULTS_DIR/data"
MODEL_DIR="$RESULTS_DIR/models"
EVAL_DIR="$RESULTS_DIR/eval"
SUMMARY_DIR="$RESULTS_DIR/summary"
LOG_DIR="$RESULTS_DIR/logs"
FIG_DIR="$RESEARCH_DIR/figures"
mkdir -p "$DATA_DIR" "$MODEL_DIR" "$EVAL_DIR" "$SUMMARY_DIR" "$LOG_DIR" "$FIG_DIR"

SELFGEN_DATASET="$DATA_DIR/selfgen_channel_guided_128x512.jsonl"
SELFGEN_META="$SELFGEN_DATASET.meta.json"
SELFGEN_MODEL_DIR="$MODEL_DIR/selfgen_channel_guided/autoround"
LOCAL_EVAL_JSON="$EVAL_DIR/channel_guided_local.json"
EXTERNAL_EVAL_JSON="$EVAL_DIR/channel_guided_external.json"
CONVENTIONAL_EXTERNAL_JSON="$EVAL_DIR/conventional_external.json"
REPORT_PATH="$RESEARCH_DIR/REPORT.md"
SUMMARY_JSON="$SUMMARY_DIR/final_summary.json"

RUN_GENERATION="${RUN_GENERATION:-1}"
RUN_QUANTIZE="${RUN_QUANTIZE:-1}"
RUN_LOCAL_EVAL="${RUN_LOCAL_EVAL:-1}"
RUN_EXTERNAL_EVAL="${RUN_EXTERNAL_EVAL:-1}"
RUN_CONVENTIONAL_EXTERNAL="${RUN_CONVENTIONAL_EXTERNAL:-1}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"
FORCE_GENERATION="${FORCE_GENERATION:-0}"
FORCE_QUANTIZE="${FORCE_QUANTIZE:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

function conventional_external_cache_is_current() {
  local eval_json="$1"
  if [[ ! -f "$eval_json" ]]; then
    return 1
  fi
  "$PYTHON_BIN" - "$eval_json" <<'PY'
import json
import sys

path = sys.argv[1]
expected_tasks = ["pubmedqa", "medqa", "humaneval"]
expected_models = {
    "wikitext2",
    "gpqa",
    "gsm8k_train",
    "humaneval",
    "mmlu_val",
    "existing_mix4",
}

with open(path, "r", encoding="utf-8") as handle:
    payload = json.load(handle)

tasks = payload.get("tasks")
quant_models = set((payload.get("quant_models") or {}).keys())

if tasks != expected_tasks:
    raise SystemExit(1)
if quant_models != expected_models:
    raise SystemExit(1)
PY
}

function maybe_run_generation() {
  if [[ "$RUN_GENERATION" != "1" ]]; then
    return
  fi
  if [[ -f "$SELFGEN_DATASET" && "$FORCE_GENERATION" != "1" ]]; then
    echo "[skip] generation already exists: $SELFGEN_DATASET"
    return
  fi
  "$PYTHON_BIN" "$RESEARCH_DIR/scripts/channel_guided_online_beam.py" \
    --model "$BASE_MODEL" \
    --analysis-json research/research-20260511/results/analysis.json \
    --out-file "$SELFGEN_DATASET" \
    --beam-width 224 \
    --final-select 128 \
    --branch-topk 4 \
    --target-length 512 \
    --chunk-size 32 \
    --gen-batch-size 16 \
    --good-topk 12 \
    --bad-topk 12 \
    --good-scale 1.0 \
    --bad-scale 1.0 \
    --guidance-scale 0.85 \
    --min-mean-logprob -4.5 \
    --novelty-weight 0.10 \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --trust-remote-code | tee "$LOG_DIR/generate_channel_guided.log"
}

function maybe_run_quantization() {
  if [[ "$RUN_QUANTIZE" != "1" ]]; then
    return
  fi
  if [[ -f "$SELFGEN_MODEL_DIR/config.json" && "$FORCE_QUANTIZE" != "1" ]]; then
    echo "[skip] quantized model already exists: $SELFGEN_MODEL_DIR"
    return
  fi
  mkdir -p "$(dirname "$SELFGEN_MODEL_DIR")"
  "$PYTHON_BIN" research/research-20260403/scripts/quantize_calib_dataset.py \
    --model "$BASE_MODEL" \
    --dataset "$SELFGEN_DATASET" \
    --output-dir "$SELFGEN_MODEL_DIR" \
    --scheme W4A16 \
    --seqlen 512 \
    --nsamples 128 \
    --iters 200 \
    --batch-size 8 \
    --device-map 0 \
    --concat \
    --trust-remote-code | tee "$LOG_DIR/quantize_channel_guided.log"
}

function maybe_run_local_eval() {
  if [[ "$RUN_LOCAL_EVAL" != "1" ]]; then
    return
  fi
  if [[ -f "$LOCAL_EVAL_JSON" && "$FORCE_EVAL" != "1" ]]; then
    echo "[skip] local eval already exists: $LOCAL_EVAL_JSON"
    return
  fi
  "$PYTHON_BIN" research/research-20260403/scripts/evaluate_benchmark_suite.py \
    --suite-dir research/research-20260424/data/benchmark_suite_expanded \
    --model-spec "fp|hf|$BASE_MODEL" \
    --model-spec "selfgen_channel_guided|hf|$SELFGEN_MODEL_DIR" \
    --out-file "$LOCAL_EVAL_JSON" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --trust-remote-code | tee "$LOG_DIR/eval_channel_guided_local.log"
}

function maybe_run_external_eval() {
  if [[ "$RUN_EXTERNAL_EVAL" != "1" ]]; then
    return
  fi
  if [[ -f "$EXTERNAL_EVAL_JSON" && "$FORCE_EVAL" != "1" ]]; then
    echo "[skip] external eval already exists: $EXTERNAL_EVAL_JSON"
    return
  fi
  "$PYTHON_BIN" research/research-20260330/evaluate_external_lm_tasks.py \
    --fp-model "$BASE_MODEL" \
    --quant-model "selfgen_channel_guided=$SELFGEN_MODEL_DIR" \
    --tasks "pubmedqa,medqa,humaneval" \
    --out-file "$EXTERNAL_EVAL_JSON" \
    --dtype "$DTYPE" \
    --device "$DEVICE" \
    --humaneval-batch-size 4 \
    --humaneval-max-batch-size 16 \
    --allow-unsafe-code-eval \
    --trust-remote-code | tee "$LOG_DIR/eval_channel_guided_external.log"
}

function maybe_run_conventional_external() {
  if [[ "$RUN_CONVENTIONAL_EXTERNAL" != "1" ]]; then
    return
  fi
  if [[ "$FORCE_EVAL" != "1" ]] && conventional_external_cache_is_current "$CONVENTIONAL_EXTERNAL_JSON"; then
    echo "[skip] conventional external eval already exists: $CONVENTIONAL_EXTERNAL_JSON"
    return
  fi
  if [[ -f "$CONVENTIONAL_EXTERNAL_JSON" && "$FORCE_EVAL" != "1" ]]; then
    echo "[rerun] conventional external eval cache is stale: $CONVENTIONAL_EXTERNAL_JSON"
  fi
  "$PYTHON_BIN" research/research-20260330/evaluate_external_lm_tasks.py \
    --reuse-fp-results-file "$EXTERNAL_EVAL_JSON" \
    --quant-model "wikitext2=research/research-20260424/results/models/wikitext2/autoround" \
    --quant-model "gpqa=research/research-20260506/results/models/gpqa/autoround" \
    --quant-model "gsm8k_train=research/research-20260506/results/models/gsm8k_train/autoround" \
    --quant-model "humaneval=research/research-20260506/results/models/humaneval/autoround" \
    --quant-model "mmlu_val=research/research-20260506/results/models/mmlu_val/autoround" \
    --quant-model "existing_mix4=research/research-20260506/results/models/existing_mix4/autoround" \
    --tasks "pubmedqa,medqa,humaneval" \
    --out-file "$CONVENTIONAL_EXTERNAL_JSON" \
    --dtype "$DTYPE" \
    --device "$DEVICE" \
    --humaneval-batch-size 4 \
    --humaneval-max-batch-size 16 \
    --allow-unsafe-code-eval \
    --trust-remote-code | tee "$LOG_DIR/eval_conventional_external.log"
}

function maybe_run_summary() {
  if [[ "$RUN_SUMMARY" != "1" ]]; then
    return
  fi
  "$PYTHON_BIN" "$RESEARCH_DIR/scripts/summarize_results.py" \
    --manifest "$MANIFEST_PATH" \
    --report-file "$REPORT_PATH" \
    --summary-json "$SUMMARY_JSON" \
    --generation-meta "$SELFGEN_META"
}

echo "Using GPU: $CUDA_VISIBLE_DEVICES"
echo "Using Python: $PYTHON_BIN"
echo "Using base model: $BASE_MODEL"
maybe_run_generation
maybe_run_quantization
maybe_run_local_eval
maybe_run_external_eval
maybe_run_conventional_external
maybe_run_summary

echo "Done. Report: $REPORT_PATH"