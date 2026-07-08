#!/bin/bash
# Master experiment script - runs all supplementary experiments in parallel batches
# Usage: nohup bash run_supplement_experiments.sh > ../logs/supplement.log 2>&1 &
set -e

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPTS_DIR"

# Model paths
M06B=/data01/home/chenzx/model/Qwen3-0.6B
M4B=/data01/home/chenzx/model/Qwen3-4B-Instruct-2507
M8B=/data01/home/chenzx/model/Qwen3-8B
M9B=/data01/home/chenzx/model/Qwen3.5-9B
TFMSRC=../third_party/transformers_main

# Calibration datasets
EXISTING_DIR=../data/existing_calibration_sets
DS_GPQA=$EXISTING_DIR/existing_gpqa_128x512.jsonl
DS_GSM8K=$EXISTING_DIR/existing_gsm8k_train_128x512.jsonl
DS_HUMANEVAL=$EXISTING_DIR/existing_humaneval_128x512.jsonl
DS_MMLU=$EXISTING_DIR/existing_mmlu_val_128x512.jsonl
DS_WIKITEXT2=../data/wikitext2_128x512.jsonl
DS_MIX4=$EXISTING_DIR/existing_mix4_128x512.jsonl

SUITE_DIR=../data/benchmark_suite

# Common AutoRound args
AR_ARGS="--seqlen 512 --nsamples 128 --iters 200 --batch-size 8 --concat --trust-remote-code"
# Common GPTQ args
GPTQ_ARGS="--calibration-dataset-concat-size 512 --trust-remote-code"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*"; }

quant_ar() {
    # $1=gpu $2=model $3=dataset $4=output_dir $5=extra_args
    log "AR QUANT: GPU=$1 model=$(basename $2) dataset=$(basename $3) output=$4"
    CUDA_VISIBLE_DEVICES=$1 $PYTHON quantize_calib_dataset.py \
        --model "$2" --dataset "$3" --output-dir "$4" \
        --device-map 0 $AR_ARGS $5
    log "AR QUANT DONE: $4"
}

quant_gptq() {
    # $1=gpu $2=model $3=dataset $4=output_dir
    log "GPTQ QUANT: GPU=$1 model=$(basename $2) dataset=$(basename $3) output=$4"
    CUDA_VISIBLE_DEVICES=$1 $PYTHON quantize_with_gptqmodel.py \
        --model "$2" --dataset "$3" --output-dir "$4" \
        --device cuda:0 $GPTQ_ARGS
    log "GPTQ QUANT DONE: $4"
}

eval_models() {
    # $1=gpu $2=out_file $3+=model_spec args (pairs of --model-spec "...")
    local gpu=$1; shift
    local out=$1; shift
    log "EVAL: GPU=$gpu out=$out"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON evaluate_benchmark_suite.py \
        --suite-dir $SUITE_DIR "$@" \
        --out-file "$out" --device cuda:0 --dtype bfloat16 --trust-remote-code
    log "EVAL DONE: $out"
}

# ============================================================
# PHASE 1: 4B pool generation + 0.6B single-domain + 8B fix
# ============================================================
log "===== PHASE 1: 4B pool gen + 0.6B single-domain + 8B selfgen fix ====="

mkdir -p ../data/qwen3_4b ../results/qwen3_4b_fp16

# GPU 5: 4B pool_a
CUDA_VISIBLE_DEVICES=5 $PYTHON generate_pool_select.py \
    --model $M4B --out-file ../data/qwen3_4b/pool_a_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 42 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code &
PID_4B_A=$!
log "4B pool_a started (PID=$PID_4B_A) on GPU 5"

# GPU 6: 4B pool_b
CUDA_VISIBLE_DEVICES=6 $PYTHON generate_pool_select.py \
    --model $M4B --out-file ../data/qwen3_4b/pool_b_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 10001 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code &
PID_4B_B=$!
log "4B pool_b started (PID=$PID_4B_B) on GPU 6"

# GPU 7: 0.6B single-domain AR (sequential on one GPU, fast)
(
    for ds_name in gpqa gsm8k humaneval mmlu wikitext2; do
        case $ds_name in
            gpqa) ds=$DS_GPQA;;
            gsm8k) ds=$DS_GSM8K;;
            humaneval) ds=$DS_HUMANEVAL;;
            mmlu) ds=$DS_MMLU;;
            wikitext2) ds=$DS_WIKITEXT2;;
        esac
        quant_ar 7 $M06B "$ds" "../results/qwen3_06b_${ds_name}/autoround"
    done
) &
PID_06B_AR=$!

# GPU 4: 0.6B single-domain GPTQ + 8B selfgen_gep fix
(
    for ds_name in gpqa gsm8k humaneval mmlu wikitext2; do
        case $ds_name in
            gpqa) ds=$DS_GPQA;;
            gsm8k) ds=$DS_GSM8K;;
            humaneval) ds=$DS_HUMANEVAL;;
            mmlu) ds=$DS_MMLU;;
            wikitext2) ds=$DS_WIKITEXT2;;
        esac
        quant_gptq 4 $M06B "$ds" "../results/qwen3_06b_${ds_name}/gptq"
    done
    # Then 8B selfgen_gep_filtered AR
    quant_ar 4 $M8B "../data/qwen3_8b/selfgen_gep_filtered_128x512.jsonl" \
        "../results/qwen3_8b_selfgen_gep_filtered/autoround"
) &
PID_06B_GPTQ_8B=$!

wait $PID_06B_AR $PID_06B_GPTQ_8B
log "===== 0.6B single-domain + 8B selfgen fix COMPLETE ====="

# Evaluate 0.6B single-domain + 8B selfgen filtered (while waiting for 4B pools)
(
    eval_models 4 "../results/qwen3_06b_gpqa/eval_results.json" \
        --model-spec "gpqa_autoround|hf|../results/qwen3_06b_gpqa/autoround" \
        --model-spec "gpqa_gptq|gptqmodel|../results/qwen3_06b_gpqa/gptq"
    eval_models 4 "../results/qwen3_06b_gsm8k/eval_results.json" \
        --model-spec "gsm8k_autoround|hf|../results/qwen3_06b_gsm8k/autoround" \
        --model-spec "gsm8k_gptq|gptqmodel|../results/qwen3_06b_gsm8k/gptq"
) &
PID_EVAL_06B_1=$!

(
    eval_models 7 "../results/qwen3_06b_humaneval/eval_results.json" \
        --model-spec "humaneval_autoround|hf|../results/qwen3_06b_humaneval/autoround" \
        --model-spec "humaneval_gptq|gptqmodel|../results/qwen3_06b_humaneval/gptq"
    eval_models 7 "../results/qwen3_06b_mmlu/eval_results.json" \
        --model-spec "mmlu_autoround|hf|../results/qwen3_06b_mmlu/autoround" \
        --model-spec "mmlu_gptq|gptqmodel|../results/qwen3_06b_mmlu/gptq"
    eval_models 7 "../results/qwen3_06b_wikitext2/eval_results.json" \
        --model-spec "wikitext2_autoround|hf|../results/qwen3_06b_wikitext2/autoround" \
        --model-spec "wikitext2_gptq|gptqmodel|../results/qwen3_06b_wikitext2/gptq"
) &
PID_EVAL_06B_2=$!

# Wait for 4B pools
wait $PID_4B_A $PID_4B_B
log "===== 4B pool generation COMPLETE ====="

# Merge 4B pools
log "Merging 4B pools..."
$PYTHON -c "
import json
from pathlib import Path
all_recs = []
for fp in ['../data/qwen3_4b/pool_a_192x512.jsonl', '../data/qwen3_4b/pool_b_192x512.jsonl']:
    with open(fp) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                gep = rec.get('gep') or rec.get('final_gep', 0)
                rec['gep'] = gep
                rec['source_file'] = Path(fp).stem
                all_recs.append(rec)
all_recs.sort(key=lambda r: r['gep'], reverse=True)
selected = all_recs[:128]
import random; random.seed(42); random.shuffle(all_recs)
random_recs = all_recs[:128]
for name, recs in [('selfgen_gep', selected), ('random', random_recs)]:
    out = Path(f'../data/qwen3_4b/{name}_128x512.jsonl')
    with out.open('w') as f:
        for i, rec in enumerate(recs):
            row = {'text': rec['text'], 'gep': rec['gep'], 'source': rec.get('source_file',''), 'index': i}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    geps = [r['gep'] for r in recs]
    print(f'{name}: {len(recs)} samples, mean_gep={sum(geps)/len(geps):.4f}')
"
log "4B pool merge COMPLETE"

# Wait for 0.6B evals
wait $PID_EVAL_06B_1 $PID_EVAL_06B_2
log "===== 0.6B evaluations COMPLETE ====="

# ============================================================
# PHASE 2: 4B quantization (AR) + 8B single-domain AR
# ============================================================
log "===== PHASE 2: 4B AR + 8B single-domain AR ====="

# GPU 4: 4B selfgen_gep AR + 4B random AR
(
    quant_ar 4 $M4B "../data/qwen3_4b/selfgen_gep_128x512.jsonl" "../results/qwen3_4b_selfgen_gep/autoround"
    quant_ar 4 $M4B "../data/qwen3_4b/random_128x512.jsonl" "../results/qwen3_4b_random_gen/autoround"
) &
PID_4B_AR1=$!

# GPU 5: 4B existing_mix4 AR + 4B gpqa AR
(
    quant_ar 5 $M4B "$DS_MIX4" "../results/qwen3_4b_existing_mix4/autoround"
    quant_ar 5 $M4B "$DS_GPQA" "../results/qwen3_4b_gpqa/autoround"
) &
PID_4B_AR2=$!

# GPU 6: 4B gsm8k AR + 4B humaneval AR + 8B gpqa AR
(
    quant_ar 6 $M4B "$DS_GSM8K" "../results/qwen3_4b_gsm8k/autoround"
    quant_ar 6 $M4B "$DS_HUMANEVAL" "../results/qwen3_4b_humaneval/autoround"
    quant_ar 6 $M8B "$DS_GPQA" "../results/qwen3_8b_gpqa/autoround"
) &
PID_4B_AR3=$!

# GPU 7: 4B mmlu AR + 4B wikitext2 AR + 8B gsm8k AR
(
    quant_ar 7 $M4B "$DS_MMLU" "../results/qwen3_4b_mmlu/autoround"
    quant_ar 7 $M4B "$DS_WIKITEXT2" "../results/qwen3_4b_wikitext2/autoround"
    quant_ar 7 $M8B "$DS_GSM8K" "../results/qwen3_8b_gsm8k/autoround"
) &
PID_4B_AR4=$!

wait $PID_4B_AR1 $PID_4B_AR2 $PID_4B_AR3 $PID_4B_AR4
log "===== PHASE 2 COMPLETE ====="

# ============================================================
# PHASE 3: 4B GPTQ + remaining 8B AR + eval 8B selfgen fix
# ============================================================
log "===== PHASE 3: 4B GPTQ + 8B AR/GPTQ ====="

# GPU 4: 4B GPTQ batch 1
(
    quant_gptq 4 $M4B "../data/qwen3_4b/selfgen_gep_128x512.jsonl" "../results/qwen3_4b_selfgen_gep/gptq"
    quant_gptq 4 $M4B "../data/qwen3_4b/random_128x512.jsonl" "../results/qwen3_4b_random_gen/gptq"
    quant_gptq 4 $M4B "$DS_MIX4" "../results/qwen3_4b_existing_mix4/gptq"
    quant_gptq 4 $M4B "$DS_GPQA" "../results/qwen3_4b_gpqa/gptq"
) &
PID_4B_GPTQ1=$!

# GPU 5: 4B GPTQ batch 2
(
    quant_gptq 5 $M4B "$DS_GSM8K" "../results/qwen3_4b_gsm8k/gptq"
    quant_gptq 5 $M4B "$DS_HUMANEVAL" "../results/qwen3_4b_humaneval/gptq"
    quant_gptq 5 $M4B "$DS_MMLU" "../results/qwen3_4b_mmlu/gptq"
    quant_gptq 5 $M4B "$DS_WIKITEXT2" "../results/qwen3_4b_wikitext2/gptq"
) &
PID_4B_GPTQ2=$!

# GPU 6: 8B humaneval AR + 8B mmlu AR + 8B wikitext2 AR
(
    quant_ar 6 $M8B "$DS_HUMANEVAL" "../results/qwen3_8b_humaneval/autoround"
    quant_ar 6 $M8B "$DS_MMLU" "../results/qwen3_8b_mmlu/autoround"
    quant_ar 6 $M8B "$DS_WIKITEXT2" "../results/qwen3_8b_wikitext2/autoround"
) &
PID_8B_AR1=$!

# GPU 7: 8B GPTQ batch 1 + eval 8B selfgen filtered
(
    # Eval 8B selfgen_gep_filtered first
    eval_models 7 "../results/qwen3_8b_selfgen_gep_filtered/eval_results.json" \
        --model-spec "selfgen_gep_filtered_autoround|hf|../results/qwen3_8b_selfgen_gep_filtered/autoround"
    quant_gptq 7 $M8B "$DS_GPQA" "../results/qwen3_8b_gpqa/gptq"
    quant_gptq 7 $M8B "$DS_GSM8K" "../results/qwen3_8b_gsm8k/gptq"
) &
PID_8B_MIX=$!

wait $PID_4B_GPTQ1 $PID_4B_GPTQ2 $PID_8B_AR1 $PID_8B_MIX
log "===== PHASE 3 COMPLETE ====="

# ============================================================
# PHASE 4: Remaining 8B GPTQ + 9B AR + 4B FP16 eval
# ============================================================
log "===== PHASE 4: 8B GPTQ + 9B AR + 4B FP16 ====="

# GPU 4: 8B GPTQ remaining
(
    quant_gptq 4 $M8B "$DS_HUMANEVAL" "../results/qwen3_8b_humaneval/gptq"
    quant_gptq 4 $M8B "$DS_MMLU" "../results/qwen3_8b_mmlu/gptq"
    quant_gptq 4 $M8B "$DS_WIKITEXT2" "../results/qwen3_8b_wikitext2/gptq"
) &
PID_8B_GPTQ=$!

# GPU 5: 9B gpqa AR + 9B gsm8k AR
(
    quant_ar 5 $M9B "$DS_GPQA" "../results/qwen3_5_9b_gpqa/autoround" "--transformers-src $TFMSRC"
    quant_ar 5 $M9B "$DS_GSM8K" "../results/qwen3_5_9b_gsm8k/autoround" "--transformers-src $TFMSRC"
) &
PID_9B_AR1=$!

# GPU 6: 9B humaneval AR + 9B mmlu AR
(
    quant_ar 6 $M9B "$DS_HUMANEVAL" "../results/qwen3_5_9b_humaneval/autoround" "--transformers-src $TFMSRC"
    quant_ar 6 $M9B "$DS_MMLU" "../results/qwen3_5_9b_mmlu/autoround" "--transformers-src $TFMSRC"
) &
PID_9B_AR2=$!

# GPU 7: 9B wikitext2 AR + 4B FP16 eval
(
    quant_ar 7 $M9B "$DS_WIKITEXT2" "../results/qwen3_5_9b_wikitext2/autoround" "--transformers-src $TFMSRC"
    # 4B FP16 baseline eval
    eval_models 7 "../results/qwen3_4b_fp16/eval_results.json" \
        --model-spec "fp16|hf|$M4B"
) &
PID_9B_AR3=$!

wait $PID_8B_GPTQ $PID_9B_AR1 $PID_9B_AR2 $PID_9B_AR3
log "===== PHASE 4 COMPLETE ====="

# ============================================================
# PHASE 5: All evaluations
# ============================================================
log "===== PHASE 5: Evaluations ====="

# 4B evals - batch 1
(
    eval_models 4 "../results/qwen3_4b_selfgen_gep/eval_results.json" \
        --model-spec "selfgen_gep_autoround|hf|../results/qwen3_4b_selfgen_gep/autoround" \
        --model-spec "selfgen_gep_gptq|gptqmodel|../results/qwen3_4b_selfgen_gep/gptq"
    eval_models 4 "../results/qwen3_4b_random_gen/eval_results.json" \
        --model-spec "random_gen_autoround|hf|../results/qwen3_4b_random_gen/autoround" \
        --model-spec "random_gen_gptq|gptqmodel|../results/qwen3_4b_random_gen/gptq"
) &
PID_EVAL1=$!

(
    eval_models 5 "../results/qwen3_4b_existing_mix4/eval_results.json" \
        --model-spec "existing_mix4_autoround|hf|../results/qwen3_4b_existing_mix4/autoround" \
        --model-spec "existing_mix4_gptq|gptqmodel|../results/qwen3_4b_existing_mix4/gptq"
    eval_models 5 "../results/qwen3_4b_gpqa/eval_results.json" \
        --model-spec "gpqa_autoround|hf|../results/qwen3_4b_gpqa/autoround" \
        --model-spec "gpqa_gptq|gptqmodel|../results/qwen3_4b_gpqa/gptq"
) &
PID_EVAL2=$!

(
    eval_models 6 "../results/qwen3_4b_gsm8k/eval_results.json" \
        --model-spec "gsm8k_autoround|hf|../results/qwen3_4b_gsm8k/autoround" \
        --model-spec "gsm8k_gptq|gptqmodel|../results/qwen3_4b_gsm8k/gptq"
    eval_models 6 "../results/qwen3_4b_humaneval/eval_results.json" \
        --model-spec "humaneval_autoround|hf|../results/qwen3_4b_humaneval/autoround" \
        --model-spec "humaneval_gptq|gptqmodel|../results/qwen3_4b_humaneval/gptq"
) &
PID_EVAL3=$!

(
    eval_models 7 "../results/qwen3_4b_mmlu/eval_results.json" \
        --model-spec "mmlu_autoround|hf|../results/qwen3_4b_mmlu/autoround" \
        --model-spec "mmlu_gptq|gptqmodel|../results/qwen3_4b_mmlu/gptq"
    eval_models 7 "../results/qwen3_4b_wikitext2/eval_results.json" \
        --model-spec "wikitext2_autoround|hf|../results/qwen3_4b_wikitext2/autoround" \
        --model-spec "wikitext2_gptq|gptqmodel|../results/qwen3_4b_wikitext2/gptq"
) &
PID_EVAL4=$!

wait $PID_EVAL1 $PID_EVAL2 $PID_EVAL3 $PID_EVAL4
log "===== 4B evaluations COMPLETE ====="

# 8B single-domain evals
(
    eval_models 4 "../results/qwen3_8b_gpqa/eval_results.json" \
        --model-spec "gpqa_autoround|hf|../results/qwen3_8b_gpqa/autoround" \
        --model-spec "gpqa_gptq|gptqmodel|../results/qwen3_8b_gpqa/gptq"
    eval_models 4 "../results/qwen3_8b_gsm8k/eval_results.json" \
        --model-spec "gsm8k_autoround|hf|../results/qwen3_8b_gsm8k/autoround" \
        --model-spec "gsm8k_gptq|gptqmodel|../results/qwen3_8b_gsm8k/gptq"
) &
PID_8BEVAL1=$!

(
    eval_models 5 "../results/qwen3_8b_humaneval/eval_results.json" \
        --model-spec "humaneval_autoround|hf|../results/qwen3_8b_humaneval/autoround" \
        --model-spec "humaneval_gptq|gptqmodel|../results/qwen3_8b_humaneval/gptq"
    eval_models 5 "../results/qwen3_8b_mmlu/eval_results.json" \
        --model-spec "mmlu_autoround|hf|../results/qwen3_8b_mmlu/autoround" \
        --model-spec "mmlu_gptq|gptqmodel|../results/qwen3_8b_mmlu/gptq"
) &
PID_8BEVAL2=$!

(
    eval_models 6 "../results/qwen3_8b_wikitext2/eval_results.json" \
        --model-spec "wikitext2_autoround|hf|../results/qwen3_8b_wikitext2/autoround" \
        --model-spec "wikitext2_gptq|gptqmodel|../results/qwen3_8b_wikitext2/gptq"
) &
PID_8BEVAL3=$!

# 9B evals
(
    eval_models 7 "../results/qwen3_5_9b_gpqa/eval_results.json" \
        --model-spec "gpqa_autoround|hf|../results/qwen3_5_9b_gpqa/autoround" \
        --transformers-src $TFMSRC
    eval_models 7 "../results/qwen3_5_9b_gsm8k/eval_results.json" \
        --model-spec "gsm8k_autoround|hf|../results/qwen3_5_9b_gsm8k/autoround" \
        --transformers-src $TFMSRC
) &
PID_9BEVAL1=$!

wait $PID_8BEVAL1 $PID_8BEVAL2 $PID_8BEVAL3 $PID_9BEVAL1
log "===== 8B + 9B eval batch 1 COMPLETE ====="

# 9B eval batch 2
(
    eval_models 4 "../results/qwen3_5_9b_humaneval/eval_results.json" \
        --model-spec "humaneval_autoround|hf|../results/qwen3_5_9b_humaneval/autoround" \
        --transformers-src $TFMSRC
) &
(
    eval_models 5 "../results/qwen3_5_9b_mmlu/eval_results.json" \
        --model-spec "mmlu_autoround|hf|../results/qwen3_5_9b_mmlu/autoround" \
        --transformers-src $TFMSRC
) &
(
    eval_models 6 "../results/qwen3_5_9b_wikitext2/eval_results.json" \
        --model-spec "wikitext2_autoround|hf|../results/qwen3_5_9b_wikitext2/autoround" \
        --transformers-src $TFMSRC
) &
wait
log "===== ALL EXPERIMENTS AND EVALUATIONS COMPLETE ====="
log "$(date)"
