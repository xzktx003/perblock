#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/data01/home/chenzx/project/auto-round"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python}"
BASE_MODEL="${BASE_MODEL:-/data01/home/chenzx/model/Qwen3-8B}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bfloat16}"

RESEARCH_DIR="research/research-20260506"
MANIFEST_PATH="$RESEARCH_DIR/config/experiment_manifest.json"
RESULTS_DIR="$RESEARCH_DIR/results"
DATA_DIR="$RESULTS_DIR/data"
MODEL_DIR="$RESULTS_DIR/models"
EVAL_DIR="$RESULTS_DIR/eval"
SUMMARY_DIR="$RESULTS_DIR/summary"
LOG_DIR="$RESULTS_DIR/logs"
mkdir -p "$DATA_DIR" "$MODEL_DIR" "$EVAL_DIR" "$SUMMARY_DIR" "$LOG_DIR"

VALIDATION_SUMMARY="${VALIDATION_SUMMARY:-$RESULTS_DIR/metric_validation_s4_v2/validation_summary.json}"
SELFGEN_DATASET="$DATA_DIR/selfgen_intrinsic_128x512.jsonl"
SELFGEN_META="$SELFGEN_DATASET.meta.json"
LOCAL_EVAL_JSON="$EVAL_DIR/local_17task.json"
EXTERNAL_EVAL_JSON="$EVAL_DIR/external_8task.json"
REPORT_PATH="$RESEARCH_DIR/REPORT.md"
SUMMARY_JSON="$SUMMARY_DIR/final_summary.json"

GEN_BEAM_WIDTH="${GEN_BEAM_WIDTH:-160}"
GEN_FINAL_SELECT="${GEN_FINAL_SELECT:-128}"
GEN_BRANCH_TOPK="${GEN_BRANCH_TOPK:-2}"
GEN_CHUNK_SIZE="${GEN_CHUNK_SIZE:-64}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-16}"

RUN_GENERATION="${RUN_GENERATION:-1}"
RUN_QUANTIZE="${RUN_QUANTIZE:-1}"
RUN_LOCAL_EVAL="${RUN_LOCAL_EVAL:-1}"
RUN_EXTERNAL_EVAL="${RUN_EXTERNAL_EVAL:-1}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"
FORCE_GENERATION="${FORCE_GENERATION:-0}"
FORCE_QUANTIZE="${FORCE_QUANTIZE:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

LOCAL_SUITE_DIR="research/research-20260424/data/benchmark_suite_expanded"
EXTERNAL_TASKS="arc_easy,pubmedqa,medqa,ceval_computer_network,ceval_college_physics,cmmlu_astronomy,cmmlu_machine_learning,humaneval"

DATASET_NAMES=(
  "selfgen_intrinsic"
  "wikitext2"
  "gpqa"
  "gsm8k_train"
  "humaneval"
  "mmlu_val"
  "existing_mix4"
)

function dataset_path() {
  case "$1" in
    selfgen_intrinsic) echo "$SELFGEN_DATASET" ;;
    wikitext2) echo "research/research-20260424/data/wikitext2_128x512.jsonl" ;;
    gpqa) echo "calib_dataset_128samples_512seqlen/gpqa_calib.jsonl" ;;
    gsm8k_train) echo "calib_dataset_128samples_512seqlen/gsm8k_train_calib.jsonl" ;;
    humaneval) echo "calib_dataset_128samples_512seqlen/humaneval_calib.jsonl" ;;
    mmlu_val) echo "calib_dataset_128samples_512seqlen/mmlu_val_calib.jsonl" ;;
    existing_mix4) echo "research/research-20260403/data/existing_calibration_sets/existing_mix4_128x512.jsonl" ;;
    *)
      echo "Unknown dataset: $1" >&2
      return 1
      ;;
  esac
}

function model_path() {
  echo "$MODEL_DIR/$1/autoround"
}

function maybe_run_generation() {
  if [[ "$RUN_GENERATION" != "1" ]]; then
    return
  fi
  if [[ -f "$SELFGEN_DATASET" && "$FORCE_GENERATION" != "1" ]]; then
    echo "[skip] generation already exists: $SELFGEN_DATASET"
    return
  fi
  "$PYTHON_BIN" "$RESEARCH_DIR/scripts/generate_intrinsic_beam_calibration.py" \
    --model "$BASE_MODEL" \
    --out-file "$SELFGEN_DATASET" \
    --beam-width "$GEN_BEAM_WIDTH" \
    --final-select "$GEN_FINAL_SELECT" \
    --branch-topk "$GEN_BRANCH_TOPK" \
    --target-length 512 \
    --chunk-size "$GEN_CHUNK_SIZE" \
    --gen-batch-size "$GEN_BATCH_SIZE" \
    --group-size 128 \
    --bits 4 \
    --topk-overlap 512 \
    --length-floor-ratio 0.625 \
    --min-mean-logprob -4.5 \
    --novelty-weight 0.12 \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --trust-remote-code | tee "$LOG_DIR/generate_selfgen.log"
}

function maybe_run_quantization() {
  if [[ "$RUN_QUANTIZE" != "1" ]]; then
    return
  fi
  for name in "${DATASET_NAMES[@]}"; do
    local_dataset="$(dataset_path "$name")"
    local_model_dir="$(model_path "$name")"
    mkdir -p "$(dirname "$local_model_dir")"
    if [[ -f "$local_model_dir/config.json" && "$FORCE_QUANTIZE" != "1" ]]; then
      echo "[skip] quantized model already exists: $local_model_dir"
      continue
    fi
    "$PYTHON_BIN" research/research-20260403/scripts/quantize_calib_dataset.py \
      --model "$BASE_MODEL" \
      --dataset "$local_dataset" \
      --output-dir "$local_model_dir" \
      --scheme W4A16 \
      --seqlen 512 \
      --nsamples 128 \
      --iters 200 \
      --batch-size 8 \
      --device-map 0 \
      --concat \
      --trust-remote-code | tee "$LOG_DIR/quantize_${name}.log"
  done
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
    --suite-dir "$LOCAL_SUITE_DIR" \
    --model-spec "fp|hf|$BASE_MODEL" \
    --model-spec "selfgen_intrinsic|hf|$(model_path selfgen_intrinsic)" \
    --model-spec "wikitext2|hf|$(model_path wikitext2)" \
    --model-spec "gpqa|hf|$(model_path gpqa)" \
    --model-spec "gsm8k_train|hf|$(model_path gsm8k_train)" \
    --model-spec "humaneval|hf|$(model_path humaneval)" \
    --model-spec "mmlu_val|hf|$(model_path mmlu_val)" \
    --model-spec "existing_mix4|hf|$(model_path existing_mix4)" \
    --out-file "$LOCAL_EVAL_JSON" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --trust-remote-code | tee "$LOG_DIR/eval_local.log"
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
    --quant-model "selfgen_intrinsic=$(model_path selfgen_intrinsic)" \
    --quant-model "wikitext2=$(model_path wikitext2)" \
    --quant-model "gpqa=$(model_path gpqa)" \
    --quant-model "gsm8k_train=$(model_path gsm8k_train)" \
    --quant-model "humaneval=$(model_path humaneval)" \
    --quant-model "mmlu_val=$(model_path mmlu_val)" \
    --quant-model "existing_mix4=$(model_path existing_mix4)" \
    --tasks "$EXTERNAL_TASKS" \
    --out-file "$EXTERNAL_EVAL_JSON" \
    --dtype "$DTYPE" \
    --device "$DEVICE" \
    --humaneval-batch-size 4 \
    --humaneval-max-batch-size 16 \
    --allow-unsafe-code-eval \
    --trust-remote-code | tee "$LOG_DIR/eval_external.log"
}

function maybe_run_summary() {
  if [[ "$RUN_SUMMARY" != "1" ]]; then
    return
  fi
  "$PYTHON_BIN" "$RESEARCH_DIR/scripts/summarize_results.py" \
    --manifest "$MANIFEST_PATH" \
    --local-eval "$LOCAL_EVAL_JSON" \
    --external-eval "$EXTERNAL_EVAL_JSON" \
    --validation-summary "$VALIDATION_SUMMARY" \
    --generation-meta "$SELFGEN_META" \
    --report-file "$REPORT_PATH" \
    --summary-json "$SUMMARY_JSON"
}

echo "Using GPU: $CUDA_VISIBLE_DEVICES"
echo "Using Python: $PYTHON_BIN"
echo "Using base model: $BASE_MODEL"
maybe_run_generation
maybe_run_quantization
maybe_run_local_eval
maybe_run_external_eval
maybe_run_summary

echo "Done. Report: $REPORT_PATH"
