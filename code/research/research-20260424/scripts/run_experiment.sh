#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$RESEARCH_DIR/../.." && pwd)"

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
BASE_MODEL=${BASE_MODEL:-/data01/home/chenzx/model/Qwen3-8B}

BUILD_SCRIPT="$SCRIPT_DIR/build_calibration_sets.py"
SUMMARY_SCRIPT="$SCRIPT_DIR/summarize_results.py"
QUANT_SCRIPT="$WORKSPACE_ROOT/research/research-20260403/scripts/quantize_calib_dataset.py"
LOCAL_EVAL_SCRIPT="$WORKSPACE_ROOT/research/research-20260403/scripts/evaluate_benchmark_suite.py"
EXTERNAL_EVAL_SCRIPT="$WORKSPACE_ROOT/research/research-20260330/evaluate_external_lm_tasks.py"

DATA_DIR="$RESEARCH_DIR/data"
RESULTS_DIR="$RESEARCH_DIR/results"
FIGURES_DIR="$RESEARCH_DIR/figures"
LOG_DIR="$RESEARCH_DIR/logs"
MODEL_RESULTS_DIR="$RESULTS_DIR/models"
EVAL_RESULTS_DIR="$RESULTS_DIR/eval"
LOCAL_SUITE_DIR="$DATA_DIR/benchmark_suite_expanded"
SOURCE_SUITE_DIR="$WORKSPACE_ROOT/research/research-20260403/data/benchmark_suite"
REPORT_FILE="$RESEARCH_DIR/REPORT.md"

GPU=${GPU:-4}

WEBFINE_SPEC=${WEBFINE_SPEC:-hf://HuggingFaceFW/fineweb-edu|sample-10BT|train}
WEBFINE_MAX_SAMPLES=${WEBFINE_MAX_SAMPLES:-4096}
GSM8K_SOURCE=${GSM8K_SOURCE:-research/research-20260416/data/gsm8k_train_official.jsonl}

mkdir -p "$DATA_DIR" "$RESULTS_DIR" "$FIGURES_DIR" "$LOG_DIR" "$MODEL_RESULTS_DIR" "$EVAL_RESULTS_DIR"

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
            tail -n 120 "$logfile" || true
        fi
        exit 1
    fi
}

prepare_local_suite() {
    mkdir -p "$LOCAL_SUITE_DIR"
    for task in arc_challenge boolq gpqa_diamond_0_shot gsm8k hellaswag mathqa medmcqa mmlu piqa; do
        cp "$SOURCE_SUITE_DIR/$task.jsonl" "$LOCAL_SUITE_DIR/$task.jsonl"
    done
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
        --suite-dir "$LOCAL_SUITE_DIR" \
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

log "STEP 1/6 prepare expanded local benchmark suite"
prepare_local_suite

log "STEP 2/6 build WikiText2-aligned calibration subsets on GPU $GPU"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$BUILD_SCRIPT" \
    --base-model "$BASE_MODEL" \
    --device cuda:0 \
    --candidate "gsm8k=$GSM8K_SOURCE" \
    --candidate "webfine_edu=$WEBFINE_SPEC" \
    --candidate-max-samples "webfine_edu=$WEBFINE_MAX_SAMPLES" \
    --out-dir "research/research-20260424/data" \
    --results-dir "research/research-20260424/results" \
    --figures-dir "research/research-20260424/figures" \
    --trust-remote-code \
    > "$LOG_DIR/build_calibration_sets.log" 2>&1

log "STEP 3/6 quantize seven calibration sets on GPU $GPU"
quantize "$GPU" wikitext2 "$DATA_DIR/wikitext2_128x512.jsonl" > "$LOG_DIR/quant_wikitext2.log" 2>&1
quantize "$GPU" gsm8k_high "$DATA_DIR/gsm8k_high_128x512.jsonl" > "$LOG_DIR/quant_gsm8k_high.log" 2>&1
quantize "$GPU" gsm8k_mid "$DATA_DIR/gsm8k_mid_128x512.jsonl" > "$LOG_DIR/quant_gsm8k_mid.log" 2>&1
quantize "$GPU" gsm8k_low "$DATA_DIR/gsm8k_low_128x512.jsonl" > "$LOG_DIR/quant_gsm8k_low.log" 2>&1
quantize "$GPU" webfine_edu_high "$DATA_DIR/webfine_edu_high_128x512.jsonl" > "$LOG_DIR/quant_webfine_edu_high.log" 2>&1
quantize "$GPU" webfine_edu_mid "$DATA_DIR/webfine_edu_mid_128x512.jsonl" > "$LOG_DIR/quant_webfine_edu_mid.log" 2>&1
quantize "$GPU" webfine_edu_low "$DATA_DIR/webfine_edu_low_128x512.jsonl" > "$LOG_DIR/quant_webfine_edu_low.log" 2>&1

log "STEP 4/6 local expanded benchmark suite evaluation"
local_eval "$GPU" "$EVAL_RESULTS_DIR/local_part1.json" \
    --model-spec "fp|hf|$BASE_MODEL" \
    --model-spec "wikitext2|hf|$MODEL_RESULTS_DIR/wikitext2/autoround" \
    --model-spec "gsm8k_high|hf|$MODEL_RESULTS_DIR/gsm8k_high/autoround" \
    --model-spec "gsm8k_mid|hf|$MODEL_RESULTS_DIR/gsm8k_mid/autoround" \
    --model-spec "webfine_edu_high|hf|$MODEL_RESULTS_DIR/webfine_edu_high/autoround" \
    > "$LOG_DIR/local_part1.log" 2>&1

local_eval "$GPU" "$EVAL_RESULTS_DIR/local_part2.json" \
    --model-spec "gsm8k_low|hf|$MODEL_RESULTS_DIR/gsm8k_low/autoround" \
    --model-spec "webfine_edu_mid|hf|$MODEL_RESULTS_DIR/webfine_edu_mid/autoround" \
    --model-spec "webfine_edu_low|hf|$MODEL_RESULTS_DIR/webfine_edu_low/autoround" \
    > "$LOG_DIR/local_part2.log" 2>&1

log "STEP 5/6 external evaluation"
external_eval "$GPU" "$EVAL_RESULTS_DIR/external_fp.json" > "$LOG_DIR/external_fp.log" 2>&1

HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$EXTERNAL_EVAL_SCRIPT" \
    --reuse-fp-results-file "$EVAL_RESULTS_DIR/external_fp.json" \
    --tasks "arc_easy,pubmedqa,medqa,ceval_computer_network,ceval_college_physics,cmmlu_astronomy,cmmlu_machine_learning,humaneval" \
    --out-file "$EVAL_RESULTS_DIR/external_part1.json" \
    --device cuda:0 \
    --dtype bfloat16 \
    --humaneval-batch-size 4 \
    --humaneval-max-batch-size 16 \
    --allow-unsafe-code-eval \
    --trust-remote-code \
    --quant-model "wikitext2=$MODEL_RESULTS_DIR/wikitext2/autoround" \
    --quant-model "gsm8k_high=$MODEL_RESULTS_DIR/gsm8k_high/autoround" \
    --quant-model "gsm8k_mid=$MODEL_RESULTS_DIR/gsm8k_mid/autoround" \
    --quant-model "webfine_edu_high=$MODEL_RESULTS_DIR/webfine_edu_high/autoround" \
    > "$LOG_DIR/external_part1.log" 2>&1

HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$EXTERNAL_EVAL_SCRIPT" \
    --reuse-fp-results-file "$EVAL_RESULTS_DIR/external_fp.json" \
    --tasks "arc_easy,pubmedqa,medqa,ceval_computer_network,ceval_college_physics,cmmlu_astronomy,cmmlu_machine_learning,humaneval" \
    --out-file "$EVAL_RESULTS_DIR/external_part2.json" \
    --device cuda:0 \
    --dtype bfloat16 \
    --humaneval-batch-size 4 \
    --humaneval-max-batch-size 16 \
    --allow-unsafe-code-eval \
    --trust-remote-code \
    --quant-model "gsm8k_low=$MODEL_RESULTS_DIR/gsm8k_low/autoround" \
    --quant-model "webfine_edu_mid=$MODEL_RESULTS_DIR/webfine_edu_mid/autoround" \
    --quant-model "webfine_edu_low=$MODEL_RESULTS_DIR/webfine_edu_low/autoround" \
    > "$LOG_DIR/external_part2.log" 2>&1

log "STEP 6/6 summarize results and write report"
"$PYTHON" "$SUMMARY_SCRIPT" \
    --manifest "$DATA_DIR/calibration_manifest.json" \
    --local-eval "$EVAL_RESULTS_DIR/local_part1.json" \
    --local-eval "$EVAL_RESULTS_DIR/local_part2.json" \
    --external-eval "$EVAL_RESULTS_DIR/external_fp.json" \
    --external-eval "$EVAL_RESULTS_DIR/external_part1.json" \
    --external-eval "$EVAL_RESULTS_DIR/external_part2.json" \
    --out-dir "$RESULTS_DIR/analysis" \
    --report-file "$REPORT_FILE" \
    > "$LOG_DIR/summarize_results.log" 2>&1

log "ALL DONE"