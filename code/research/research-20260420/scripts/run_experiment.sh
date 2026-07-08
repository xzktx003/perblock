#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$RESEARCH_DIR/../.." && pwd)"

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
BASE_MODEL=/data01/home/chenzx/model/Qwen3-8B

BUILD_SCRIPT="$SCRIPT_DIR/build_calibration_sets.py"
SUMMARY_SCRIPT="$SCRIPT_DIR/summarize_results.py"
QUANT_SCRIPT="$WORKSPACE_ROOT/research/research-20260403/scripts/quantize_calib_dataset.py"
LOCAL_EVAL_SCRIPT="$WORKSPACE_ROOT/research/research-20260403/scripts/evaluate_benchmark_suite.py"
EXTERNAL_EVAL_SCRIPT="$WORKSPACE_ROOT/research/research-20260330/evaluate_external_lm_tasks.py"

DATA_DIR="$RESEARCH_DIR/data"
RESULTS_DIR="$RESEARCH_DIR/results"
ANALYSIS_DIR="$RESEARCH_DIR/analysis"
LOG_DIR="$RESEARCH_DIR/logs"
MODEL_RESULTS_DIR="$RESULTS_DIR/models"
EVAL_RESULTS_DIR="$RESULTS_DIR/eval"
REPORT_FILE="$RESEARCH_DIR/REPORT.md"
SUITE_DIR="$WORKSPACE_ROOT/research/research-20260403/data/benchmark_suite"

mkdir -p "$LOG_DIR" "$MODEL_RESULTS_DIR" "$EVAL_RESULTS_DIR" "$ANALYSIS_DIR"

GPU0=0
GPU1=1
GPU2=2

timestamp() {
    date "+%Y-%m-%d %H:%M:%S"
}

log() {
    printf '[%s] %s\n' "$(timestamp)" "$*"
}

wait_for_pid() {
    local name="$1"
    local pid="$2"
    local logfile="$3"
    if wait "$pid"; then
        log "DONE $name"
    else
        log "FAILED $name"
        if [[ -f "$logfile" ]]; then
            tail -n 80 "$logfile" || true
        fi
        exit 1
    fi
}

quantize() {
    local gpu="$1"
    local subset_name="$2"
    local dataset_path="$3"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$QUANT_SCRIPT" \
        --model "$BASE_MODEL" \
        --dataset "$dataset_path" \
        --output-dir "$MODEL_RESULTS_DIR/$subset_name/autoround" \
        --device-map 0 \
        --seqlen 512 \
        --nsamples 128 \
        --iters 200 \
        --batch-size 8 \
        --concat \
        --trust-remote-code
}

local_eval() {
    local gpu="$1"
    local outfile="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$LOCAL_EVAL_SCRIPT" \
        --suite-dir "$SUITE_DIR" \
        --out-file "$outfile" \
        --device cuda:0 \
        --dtype bfloat16 \
        --trust-remote-code \
        "$@"
}

external_eval() {
    local gpu="$1"
    local outfile="$2"
    shift 2
    HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$EXTERNAL_EVAL_SCRIPT" \
        --fp-model "$BASE_MODEL" \
        --tasks "arc_easy,pubmedqa,medqa,ceval_computer_network,ceval_college_physics,cmmlu_astronomy,cmmlu_machine_learning,humaneval" \
        --out-file "$outfile" \
        --device cuda:0 \
        --dtype bfloat16 \
        --humaneval-batch-size 4 \
        --humaneval-max-batch-size 16 \
        --allow-unsafe-code-eval \
        --trust-remote-code \
        "$@"
}

log "STEP 1/5 build calibration subsets"
"$PYTHON" "$BUILD_SCRIPT" --out-dir "$DATA_DIR" > "$LOG_DIR/build_calibration_sets.log" 2>&1

log "STEP 2/5 quantize four calibration sets on GPUs 0, 1, 2"
quantize "$GPU0" wikitext2 "$DATA_DIR/wikitext2_128x512.jsonl" > "$LOG_DIR/quant_wikitext2.log" 2>&1 &
PID_Q1=$!
quantize "$GPU1" gsm8k_low "$DATA_DIR/gsm8k_low_128x512.jsonl" > "$LOG_DIR/quant_gsm8k_low.log" 2>&1 &
PID_Q2=$!
quantize "$GPU2" gsm8k_mid "$DATA_DIR/gsm8k_mid_128x512.jsonl" > "$LOG_DIR/quant_gsm8k_mid.log" 2>&1 &
PID_Q3=$!

wait_for_pid "quant_wikitext2" "$PID_Q1" "$LOG_DIR/quant_wikitext2.log"
wait_for_pid "quant_gsm8k_low" "$PID_Q2" "$LOG_DIR/quant_gsm8k_low.log"
wait_for_pid "quant_gsm8k_mid" "$PID_Q3" "$LOG_DIR/quant_gsm8k_mid.log"

quantize "$GPU0" gsm8k_high "$DATA_DIR/gsm8k_high_128x512.jsonl" > "$LOG_DIR/quant_gsm8k_high.log" 2>&1

log "STEP 3/5 local benchmark suite evaluation"
local_eval "$GPU0" "$EVAL_RESULTS_DIR/local_part1.json" \
    --model-spec "wikitext2|hf|$MODEL_RESULTS_DIR/wikitext2/autoround" \
    --model-spec "gsm8k_low|hf|$MODEL_RESULTS_DIR/gsm8k_low/autoround" \
    > "$LOG_DIR/local_part1.log" 2>&1 &
PID_L1=$!

local_eval "$GPU1" "$EVAL_RESULTS_DIR/local_part2.json" \
    --model-spec "gsm8k_mid|hf|$MODEL_RESULTS_DIR/gsm8k_mid/autoround" \
    --model-spec "gsm8k_high|hf|$MODEL_RESULTS_DIR/gsm8k_high/autoround" \
    > "$LOG_DIR/local_part2.log" 2>&1 &
PID_L2=$!

local_eval "$GPU2" "$EVAL_RESULTS_DIR/local_fp.json" \
    --model-spec "fp|hf|$BASE_MODEL" \
    > "$LOG_DIR/local_fp.log" 2>&1 &
PID_L3=$!

wait_for_pid "local_part1" "$PID_L1" "$LOG_DIR/local_part1.log"
wait_for_pid "local_part2" "$PID_L2" "$LOG_DIR/local_part2.log"
wait_for_pid "local_fp" "$PID_L3" "$LOG_DIR/local_fp.log"

log "STEP 4/5 external task evaluation"
external_eval "$GPU1" "$EVAL_RESULTS_DIR/external_part1.json" \
    --quant-model "wikitext2=$MODEL_RESULTS_DIR/wikitext2/autoround" \
    --quant-model "gsm8k_low=$MODEL_RESULTS_DIR/gsm8k_low/autoround" \
    > "$LOG_DIR/external_part1.log" 2>&1 &
PID_E1=$!

external_eval "$GPU2" "$EVAL_RESULTS_DIR/external_part2.json" \
    --quant-model "gsm8k_mid=$MODEL_RESULTS_DIR/gsm8k_mid/autoround" \
    --quant-model "gsm8k_high=$MODEL_RESULTS_DIR/gsm8k_high/autoround" \
    > "$LOG_DIR/external_part2.log" 2>&1 &
PID_E2=$!

wait_for_pid "external_part1" "$PID_E1" "$LOG_DIR/external_part1.log"
wait_for_pid "external_part2" "$PID_E2" "$LOG_DIR/external_part2.log"

log "STEP 5/5 summarize results and write report"
"$PYTHON" "$SUMMARY_SCRIPT" \
    --manifest "$DATA_DIR/calibration_manifest.json" \
    --local-eval "$EVAL_RESULTS_DIR/local_fp.json" \
    --local-eval "$EVAL_RESULTS_DIR/local_part1.json" \
    --local-eval "$EVAL_RESULTS_DIR/local_part2.json" \
    --external-eval "$EVAL_RESULTS_DIR/external_part1.json" \
    --external-eval "$EVAL_RESULTS_DIR/external_part2.json" \
    --out-dir "$ANALYSIS_DIR" \
    --report-file "$REPORT_FILE" \
    > "$LOG_DIR/summarize_results.log" 2>&1

log "ALL DONE"