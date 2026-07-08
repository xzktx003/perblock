#!/bin/bash
# v3 batch: quantize + evaluate all v3 selections (clean data)
set -euo pipefail

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPTS_DIR"

M06B=/data01/home/chenzx/model/Qwen3-0.6B
M4B=/data01/home/chenzx/model/Qwen3-4B-Instruct-2507
M8B=/data01/home/chenzx/model/Qwen3-8B
M9B=/data01/home/chenzx/model/Qwen3.5-9B
TFMSRC=../../research-20260406/third_party/transformers_main

AR_ARGS="--seqlen 512 --nsamples 128 --iters 200 --batch-size 8 --concat --trust-remote-code"
SUITE_DIR=../../research-20260406/data/benchmark_suite

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*"; }

quant_ar() {
    local gpu=$1 model=$2 dataset=$3 outdir=$4 extra="${5:-}"
    log "AR QUANT: GPU=$gpu model=$(basename $model) ds=$(basename $dataset) -> $outdir"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON ../../research-20260406/scripts/quantize_calib_dataset.py \
        --model "$model" --dataset "$dataset" --output-dir "$outdir" \
        --device-map 0 $AR_ARGS $extra
    log "AR QUANT DONE: $outdir"
}

eval_models() {
    local gpu=$1; shift
    local out=$1; shift
    log "EVAL: GPU=$gpu out=$out"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON ../../research-20260406/scripts/evaluate_benchmark_suite.py \
        --suite-dir $SUITE_DIR "$@" \
        --out-file "$out" --device cuda:0 --dtype bfloat16 --trust-remote-code
    log "EVAL DONE: $out"
}

RESULTS=../results
DATA=../data
mkdir -p $RESULTS

log "===== PHASE 1: v3 quality quantization ====="

quant_ar 0 $M06B "$DATA/qwen3_06b_v3_quality_128_clean.jsonl" "$RESULTS/qwen3_06b_v3q/autoround" &
PID_06B=$!
quant_ar 1 $M4B "$DATA/qwen3_4b_v3_quality_gpqa_128_clean.jsonl" "$RESULTS/qwen3_4b_v3q_gpqa/autoround" &
PID_4B_GPQA=$!
quant_ar 2 $M4B "$DATA/qwen3_4b_v3_quality_128_clean.jsonl" "$RESULTS/qwen3_4b_v3q_auto/autoround" &
PID_4B_AUTO=$!
quant_ar 3 $M8B "$DATA/qwen3_8b_v3_quality_128_clean.jsonl" "$RESULTS/qwen3_8b_v3q_auto/autoround" &
PID_8B_AUTO=$!
quant_ar 5 $M8B "$DATA/qwen3_8b_v3_quality_gsm8k_128_clean.jsonl" "$RESULTS/qwen3_8b_v3q_gsm8k/autoround" &
PID_8B_GSM8K=$!
quant_ar 6 $M8B "$DATA/qwen3_8b_v3_quality_gpqa_128_clean.jsonl" "$RESULTS/qwen3_8b_v3q_gpqa/autoround" &
PID_8B_GPQA=$!
quant_ar 7 $M9B "$DATA/qwen3_5_9b_v3_quality_128_clean.jsonl" "$RESULTS/qwen3_5_9b_v3q/autoround" "--transformers-src $TFMSRC" &
PID_9B=$!

log "Waiting for Phase 1..."
for pn in "06B:$PID_06B" "4B_GPQA:$PID_4B_GPQA" "4B_AUTO:$PID_4B_AUTO" \
          "8B_AUTO:$PID_8B_AUTO" "8B_GSM8K:$PID_8B_GSM8K" "8B_GPQA:$PID_8B_GPQA" "9B:$PID_9B"; do
    n=${pn%%:*}; p=${pn##*:}
    wait $p && log "$n quant done" || log "$n quant FAILED"
done
log "===== PHASE 1 COMPLETE ====="

log "===== PHASE 2: Evaluate v3 quality ====="

eval_models 0 "$RESULTS/qwen3_06b_v3q/eval_results.json" \
    --model-spec "v3q_wikitext2|hf|$RESULTS/qwen3_06b_v3q/autoround" &
PID_E1=$!
eval_models 1 "$RESULTS/qwen3_4b_v3q_gpqa/eval_results.json" \
    --model-spec "v3q_gpqa|hf|$RESULTS/qwen3_4b_v3q_gpqa/autoround" &
PID_E2=$!
eval_models 2 "$RESULTS/qwen3_4b_v3q_auto/eval_results.json" \
    --model-spec "v3q_auto|hf|$RESULTS/qwen3_4b_v3q_auto/autoround" &
PID_E3=$!
eval_models 3 "$RESULTS/qwen3_8b_v3q_auto/eval_results.json" \
    --model-spec "v3q_auto|hf|$RESULTS/qwen3_8b_v3q_auto/autoround" &
PID_E4=$!
eval_models 5 "$RESULTS/qwen3_8b_v3q_gsm8k/eval_results.json" \
    --model-spec "v3q_gsm8k|hf|$RESULTS/qwen3_8b_v3q_gsm8k/autoround" &
PID_E5=$!
eval_models 6 "$RESULTS/qwen3_8b_v3q_gpqa/eval_results.json" \
    --model-spec "v3q_gpqa|hf|$RESULTS/qwen3_8b_v3q_gpqa/autoround" &
PID_E6=$!
eval_models 7 "$RESULTS/qwen3_5_9b_v3q/eval_results.json" \
    --model-spec "v3q_mmlu|hf|$RESULTS/qwen3_5_9b_v3q/autoround" \
    --transformers-src $TFMSRC &
PID_E7=$!

for pn in "06B:$PID_E1" "4B_gpqa:$PID_E2" "4B_auto:$PID_E3" \
          "8B_auto:$PID_E4" "8B_gsm8k:$PID_E5" "8B_gpqa:$PID_E6" "9B:$PID_E7"; do
    n=${pn%%:*}; p=${pn##*:}
    wait $p && log "eval $n done" || log "eval $n FAILED"
done
log "===== PHASE 2 COMPLETE ====="

log "===== PHASE 3: v3 logdet quantization ====="

quant_ar 0 $M06B "$DATA/qwen3_06b_v3_selection_clean.jsonl" "$RESULTS/qwen3_06b_v3_logdet/autoround" &
PID_L1=$!
quant_ar 1 $M4B "$DATA/qwen3_4b_v3_selection_clean.jsonl" "$RESULTS/qwen3_4b_v3_logdet/autoround" &
PID_L2=$!
quant_ar 3 $M8B "$DATA/qwen3_8b_v3_selection_clean.jsonl" "$RESULTS/qwen3_8b_v3_logdet/autoround" &
PID_L3=$!
quant_ar 5 $M9B "$DATA/qwen3_5_9b_v3_selection_clean.jsonl" "$RESULTS/qwen3_5_9b_v3_logdet/autoround" "--transformers-src $TFMSRC" &
PID_L4=$!

for pn in "06B_ld:$PID_L1" "4B_ld:$PID_L2" "8B_ld:$PID_L3" "9B_ld:$PID_L4"; do
    n=${pn%%:*}; p=${pn##*:}
    wait $p && log "$n quant done" || log "$n quant FAILED"
done

log "===== PHASE 3: Evaluate logdet ====="

eval_models 0 "$RESULTS/qwen3_06b_v3_logdet/eval_results.json" \
    --model-spec "v3_logdet|hf|$RESULTS/qwen3_06b_v3_logdet/autoround" &
eval_models 1 "$RESULTS/qwen3_4b_v3_logdet/eval_results.json" \
    --model-spec "v3_logdet|hf|$RESULTS/qwen3_4b_v3_logdet/autoround" &
eval_models 3 "$RESULTS/qwen3_8b_v3_logdet/eval_results.json" \
    --model-spec "v3_logdet|hf|$RESULTS/qwen3_8b_v3_logdet/autoround" &
eval_models 5 "$RESULTS/qwen3_5_9b_v3_logdet/eval_results.json" \
    --model-spec "v3_logdet|hf|$RESULTS/qwen3_5_9b_v3_logdet/autoround" \
    --transformers-src $TFMSRC &
wait
log "===== ALL PHASES COMPLETE ====="
