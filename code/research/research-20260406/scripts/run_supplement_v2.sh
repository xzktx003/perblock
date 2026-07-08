#!/bin/bash
# Master experiment script v2 - uses preprocessed datasets (no --concat needed)
# Usage: nohup bash run_supplement_v2.sh > ../logs/supplement_v2.log 2>&1 &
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

# Preprocessed calibration datasets (all samples >= 512 tokens)
PC=../data/processed_calib
DS_GPQA=$PC/gpqa_128x512.jsonl
DS_GSM8K=$PC/gsm8k_128x512.jsonl
DS_HUMANEVAL=$PC/humaneval_128x512.jsonl
DS_MMLU=$PC/mmlu_128x512.jsonl
DS_WIKITEXT2=$PC/wikitext2_128x512.jsonl
DS_MIX4=../data/existing_calibration_sets/existing_mix4_128x512.jsonl

SUITE_DIR=../data/benchmark_suite

# Common args (NO --concat, datasets are already preprocessed)
AR_BASE="--seqlen 512 --nsamples 128 --iters 200 --batch-size 8 --trust-remote-code"
GPTQ_BASE="--calibration-dataset-concat-size 512 --trust-remote-code"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*"; }

quant_ar() {
    local gpu=$1 model=$2 dataset=$3 outdir=$4; shift 4
    log "AR: GPU=$gpu $(basename $model) ds=$(basename $dataset) → $outdir"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON quantize_calib_dataset.py \
        --model "$model" --dataset "$dataset" --output-dir "$outdir" \
        --device-map 0 $AR_BASE "$@"
    log "AR DONE: $outdir"
}

quant_gptq() {
    local gpu=$1 model=$2 dataset=$3 outdir=$4
    log "GPTQ: GPU=$gpu $(basename $model) ds=$(basename $dataset) → $outdir"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON quantize_with_gptqmodel.py \
        --model "$model" --dataset "$dataset" --output-dir "$outdir" \
        --device cuda:0 $GPTQ_BASE
    log "GPTQ DONE: $outdir"
}

eval_one() {
    local gpu=$1 outfile=$2; shift 2
    log "EVAL: GPU=$gpu → $outfile"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON evaluate_benchmark_suite.py \
        --suite-dir $SUITE_DIR "$@" \
        --out-file "$outfile" --device cuda:0 --dtype bfloat16 --trust-remote-code
    log "EVAL DONE: $outfile"
}

# ============================================================
# PHASE 1: 4B pool gen (GPU5,6) + 0.6B quant (GPU4,7)
# ============================================================
log "===== PHASE 1: 4B pool gen + 0.6B quant ====="
mkdir -p ../data/qwen3_4b ../results/qwen3_4b_fp16

# GPU 5: 4B pool_a
CUDA_VISIBLE_DEVICES=5 $PYTHON generate_pool_select.py \
    --model $M4B --out-file ../data/qwen3_4b/pool_a_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 42 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code &
PID_POOL_A=$!

# GPU 6: 4B pool_b
CUDA_VISIBLE_DEVICES=6 $PYTHON generate_pool_select.py \
    --model $M4B --out-file ../data/qwen3_4b/pool_b_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 10001 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code &
PID_POOL_B=$!

# GPU 7: 0.6B AR: gpqa, gsm8k, humaneval, mmlu, wikitext2
(
    quant_ar 7 $M06B "$DS_GPQA" ../results/qwen3_06b_gpqa/autoround
    quant_ar 7 $M06B "$DS_GSM8K" ../results/qwen3_06b_gsm8k/autoround
    quant_ar 7 $M06B "$DS_HUMANEVAL" ../results/qwen3_06b_humaneval/autoround
    quant_ar 7 $M06B "$DS_MMLU" ../results/qwen3_06b_mmlu/autoround
    quant_ar 7 $M06B "$DS_WIKITEXT2" ../results/qwen3_06b_wikitext2/autoround
) &
PID_06B_AR=$!

# GPU 4: 0.6B GPTQ + 8B selfgen_gep_filtered AR
(
    quant_gptq 4 $M06B "$DS_GPQA" ../results/qwen3_06b_gpqa/gptq
    quant_gptq 4 $M06B "$DS_GSM8K" ../results/qwen3_06b_gsm8k/gptq
    quant_gptq 4 $M06B "$DS_HUMANEVAL" ../results/qwen3_06b_humaneval/gptq
    quant_gptq 4 $M06B "$DS_MMLU" ../results/qwen3_06b_mmlu/gptq
    quant_gptq 4 $M06B "$DS_WIKITEXT2" ../results/qwen3_06b_wikitext2/gptq
    log "8B selfgen_gep_filtered AR starting..."
    quant_ar 4 $M8B ../data/qwen3_8b/selfgen_gep_filtered_128x512.jsonl \
        ../results/qwen3_8b_selfgen_gep_filtered/autoround
) &
PID_06B_GPTQ=$!

wait $PID_06B_AR $PID_06B_GPTQ
log "===== 0.6B quant + 8B fix COMPLETE ====="

# Eval 0.6B + 8B selfgen filtered (while 4B pools still generating)
(
    eval_one 4 ../results/qwen3_06b_gpqa/eval_results.json \
        --model-spec "gpqa_ar|hf|../results/qwen3_06b_gpqa/autoround" \
        --model-spec "gpqa_gptq|gptqmodel|../results/qwen3_06b_gpqa/gptq"
    eval_one 4 ../results/qwen3_06b_gsm8k/eval_results.json \
        --model-spec "gsm8k_ar|hf|../results/qwen3_06b_gsm8k/autoround" \
        --model-spec "gsm8k_gptq|gptqmodel|../results/qwen3_06b_gsm8k/gptq"
    eval_one 4 ../results/qwen3_8b_selfgen_gep_filtered/eval_results.json \
        --model-spec "selfgen_gep_filtered_ar|hf|../results/qwen3_8b_selfgen_gep_filtered/autoround"
) &
PID_EVAL1=$!

(
    eval_one 7 ../results/qwen3_06b_humaneval/eval_results.json \
        --model-spec "humaneval_ar|hf|../results/qwen3_06b_humaneval/autoround" \
        --model-spec "humaneval_gptq|gptqmodel|../results/qwen3_06b_humaneval/gptq"
    eval_one 7 ../results/qwen3_06b_mmlu/eval_results.json \
        --model-spec "mmlu_ar|hf|../results/qwen3_06b_mmlu/autoround" \
        --model-spec "mmlu_gptq|gptqmodel|../results/qwen3_06b_mmlu/gptq"
    eval_one 7 ../results/qwen3_06b_wikitext2/eval_results.json \
        --model-spec "wikitext2_ar|hf|../results/qwen3_06b_wikitext2/autoround" \
        --model-spec "wikitext2_gptq|gptqmodel|../results/qwen3_06b_wikitext2/gptq"
) &
PID_EVAL2=$!

# Wait for 4B pools
wait $PID_POOL_A $PID_POOL_B
log "===== 4B pool generation COMPLETE ====="

# Merge 4B pools
$PYTHON -c "
import json, random
from pathlib import Path
all_recs = []
for fp in ['../data/qwen3_4b/pool_a_192x512.jsonl', '../data/qwen3_4b/pool_b_192x512.jsonl']:
    with open(fp) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                rec['gep'] = rec.get('gep') or rec.get('final_gep', 0)
                rec['source_file'] = Path(fp).stem
                all_recs.append(rec)
# selfgen_gep: top-128 by GEP
all_recs.sort(key=lambda r: r['gep'], reverse=True)
selected = all_recs[:128]
# random: random 128
random.seed(42)
random.shuffle(all_recs)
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

# Wait for eval round 1
wait $PID_EVAL1 $PID_EVAL2
log "===== 0.6B evals COMPLETE ====="

# ============================================================
# PHASE 2: 4B AR quant (all datasets) + 8B AR quant (5 datasets)
# ============================================================
log "===== PHASE 2: 4B + 8B AR quant ====="

# GPU 4: 4B selfgen_gep AR + 4B random AR
(
    quant_ar 4 $M4B ../data/qwen3_4b/selfgen_gep_128x512.jsonl ../results/qwen3_4b_selfgen_gep/autoround
    quant_ar 4 $M4B ../data/qwen3_4b/random_128x512.jsonl ../results/qwen3_4b_random_gen/autoround
) &

# GPU 5: 4B mix4 AR + 4B gpqa AR
(
    quant_ar 5 $M4B "$DS_MIX4" ../results/qwen3_4b_existing_mix4/autoround
    quant_ar 5 $M4B "$DS_GPQA" ../results/qwen3_4b_gpqa/autoround
) &

# GPU 6: 4B gsm8k AR + 4B humaneval AR + 8B gpqa AR
(
    quant_ar 6 $M4B "$DS_GSM8K" ../results/qwen3_4b_gsm8k/autoround
    quant_ar 6 $M4B "$DS_HUMANEVAL" ../results/qwen3_4b_humaneval/autoround
) &

# GPU 7: 4B mmlu AR + 4B wikitext2 AR
(
    quant_ar 7 $M4B "$DS_MMLU" ../results/qwen3_4b_mmlu/autoround
    quant_ar 7 $M4B "$DS_WIKITEXT2" ../results/qwen3_4b_wikitext2/autoround
) &

wait
log "===== 4B AR quant COMPLETE ====="

# ============================================================
# PHASE 3: 4B GPTQ + 8B single-domain AR
# ============================================================
log "===== PHASE 3: 4B GPTQ + 8B AR ====="

# GPU 4: 4B GPTQ batch
(
    quant_gptq 4 $M4B ../data/qwen3_4b/selfgen_gep_128x512.jsonl ../results/qwen3_4b_selfgen_gep/gptq
    quant_gptq 4 $M4B ../data/qwen3_4b/random_128x512.jsonl ../results/qwen3_4b_random_gen/gptq
    quant_gptq 4 $M4B "$DS_MIX4" ../results/qwen3_4b_existing_mix4/gptq
    quant_gptq 4 $M4B "$DS_GPQA" ../results/qwen3_4b_gpqa/gptq
) &

# GPU 5: 4B GPTQ batch 2
(
    quant_gptq 5 $M4B "$DS_GSM8K" ../results/qwen3_4b_gsm8k/gptq
    quant_gptq 5 $M4B "$DS_HUMANEVAL" ../results/qwen3_4b_humaneval/gptq
    quant_gptq 5 $M4B "$DS_MMLU" ../results/qwen3_4b_mmlu/gptq
    quant_gptq 5 $M4B "$DS_WIKITEXT2" ../results/qwen3_4b_wikitext2/gptq
) &

# GPU 6: 8B gpqa + gsm8k AR
(
    quant_ar 6 $M8B "$DS_GPQA" ../results/qwen3_8b_gpqa/autoround
    quant_ar 6 $M8B "$DS_GSM8K" ../results/qwen3_8b_gsm8k/autoround
) &

# GPU 7: 8B humaneval + mmlu + wikitext2 AR
(
    quant_ar 7 $M8B "$DS_HUMANEVAL" ../results/qwen3_8b_humaneval/autoround
    quant_ar 7 $M8B "$DS_MMLU" ../results/qwen3_8b_mmlu/autoround
) &

wait
log "===== PHASE 3 COMPLETE ====="

# ============================================================
# PHASE 4: 8B wikitext2 AR + 8B GPTQ + 4B FP16 eval + 4B eval batch 1
# ============================================================
log "===== PHASE 4: 8B remaining + 4B eval ====="

# GPU 4: 8B wikitext2 AR + 8B gpqa GPTQ
(
    quant_ar 4 $M8B "$DS_WIKITEXT2" ../results/qwen3_8b_wikitext2/autoround
    quant_gptq 4 $M8B "$DS_GPQA" ../results/qwen3_8b_gpqa/gptq
) &

# GPU 5: 8B gsm8k + humaneval + mmlu + wikitext2 GPTQ
(
    quant_gptq 5 $M8B "$DS_GSM8K" ../results/qwen3_8b_gsm8k/gptq
    quant_gptq 5 $M8B "$DS_HUMANEVAL" ../results/qwen3_8b_humaneval/gptq
    quant_gptq 5 $M8B "$DS_MMLU" ../results/qwen3_8b_mmlu/gptq
    quant_gptq 5 $M8B "$DS_WIKITEXT2" ../results/qwen3_8b_wikitext2/gptq
) &

# GPU 6: 4B FP16 eval + 4B selfgen eval
(
    eval_one 6 ../results/qwen3_4b_fp16/eval_results.json \
        --model-spec "fp16|hf|$M4B"
    eval_one 6 ../results/qwen3_4b_selfgen_gep/eval_results.json \
        --model-spec "selfgen_gep_ar|hf|../results/qwen3_4b_selfgen_gep/autoround" \
        --model-spec "selfgen_gep_gptq|gptqmodel|../results/qwen3_4b_selfgen_gep/gptq"
) &

# GPU 7: 4B random + mix4 eval
(
    eval_one 7 ../results/qwen3_4b_random_gen/eval_results.json \
        --model-spec "random_gen_ar|hf|../results/qwen3_4b_random_gen/autoround" \
        --model-spec "random_gen_gptq|gptqmodel|../results/qwen3_4b_random_gen/gptq"
    eval_one 7 ../results/qwen3_4b_existing_mix4/eval_results.json \
        --model-spec "existing_mix4_ar|hf|../results/qwen3_4b_existing_mix4/autoround" \
        --model-spec "existing_mix4_gptq|gptqmodel|../results/qwen3_4b_existing_mix4/gptq"
) &

wait
log "===== PHASE 4 COMPLETE ====="

# ============================================================
# PHASE 5: 4B remaining evals + 9B AR + 8B evals
# ============================================================
log "===== PHASE 5: More evals + 9B AR ====="

# GPU 4: 4B gpqa + gsm8k eval
(
    eval_one 4 ../results/qwen3_4b_gpqa/eval_results.json \
        --model-spec "gpqa_ar|hf|../results/qwen3_4b_gpqa/autoround" \
        --model-spec "gpqa_gptq|gptqmodel|../results/qwen3_4b_gpqa/gptq"
    eval_one 4 ../results/qwen3_4b_gsm8k/eval_results.json \
        --model-spec "gsm8k_ar|hf|../results/qwen3_4b_gsm8k/autoround" \
        --model-spec "gsm8k_gptq|gptqmodel|../results/qwen3_4b_gsm8k/gptq"
    eval_one 4 ../results/qwen3_4b_humaneval/eval_results.json \
        --model-spec "humaneval_ar|hf|../results/qwen3_4b_humaneval/autoround" \
        --model-spec "humaneval_gptq|gptqmodel|../results/qwen3_4b_humaneval/gptq"
    eval_one 4 ../results/qwen3_4b_mmlu/eval_results.json \
        --model-spec "mmlu_ar|hf|../results/qwen3_4b_mmlu/autoround" \
        --model-spec "mmlu_gptq|gptqmodel|../results/qwen3_4b_mmlu/gptq"
    eval_one 4 ../results/qwen3_4b_wikitext2/eval_results.json \
        --model-spec "wikitext2_ar|hf|../results/qwen3_4b_wikitext2/autoround" \
        --model-spec "wikitext2_gptq|gptqmodel|../results/qwen3_4b_wikitext2/gptq"
) &

# GPU 5: 9B gpqa AR + 9B gsm8k AR
(
    quant_ar 5 $M9B "$DS_GPQA" ../results/qwen3_5_9b_gpqa/autoround --transformers-src $TFMSRC
    quant_ar 5 $M9B "$DS_GSM8K" ../results/qwen3_5_9b_gsm8k/autoround --transformers-src $TFMSRC
) &

# GPU 6: 9B humaneval AR + 9B mmlu AR
(
    quant_ar 6 $M9B "$DS_HUMANEVAL" ../results/qwen3_5_9b_humaneval/autoround --transformers-src $TFMSRC
    quant_ar 6 $M9B "$DS_MMLU" ../results/qwen3_5_9b_mmlu/autoround --transformers-src $TFMSRC
) &

# GPU 7: 8B evals
(
    eval_one 7 ../results/qwen3_8b_gpqa/eval_results.json \
        --model-spec "gpqa_ar|hf|../results/qwen3_8b_gpqa/autoround" \
        --model-spec "gpqa_gptq|gptqmodel|../results/qwen3_8b_gpqa/gptq"
    eval_one 7 ../results/qwen3_8b_gsm8k/eval_results.json \
        --model-spec "gsm8k_ar|hf|../results/qwen3_8b_gsm8k/autoround" \
        --model-spec "gsm8k_gptq|gptqmodel|../results/qwen3_8b_gsm8k/gptq"
    eval_one 7 ../results/qwen3_8b_humaneval/eval_results.json \
        --model-spec "humaneval_ar|hf|../results/qwen3_8b_humaneval/autoround" \
        --model-spec "humaneval_gptq|gptqmodel|../results/qwen3_8b_humaneval/gptq"
    eval_one 7 ../results/qwen3_8b_mmlu/eval_results.json \
        --model-spec "mmlu_ar|hf|../results/qwen3_8b_mmlu/autoround" \
        --model-spec "mmlu_gptq|gptqmodel|../results/qwen3_8b_mmlu/gptq"
    eval_one 7 ../results/qwen3_8b_wikitext2/eval_results.json \
        --model-spec "wikitext2_ar|hf|../results/qwen3_8b_wikitext2/autoround" \
        --model-spec "wikitext2_gptq|gptqmodel|../results/qwen3_8b_wikitext2/gptq"
) &

wait
log "===== PHASE 5 COMPLETE ====="

# ============================================================
# PHASE 6: 9B wikitext2 AR + 9B evals
# ============================================================
log "===== PHASE 6: 9B wikitext2 + all 9B evals ====="

# GPU 4: 9B wikitext2 AR
quant_ar 4 $M9B "$DS_WIKITEXT2" ../results/qwen3_5_9b_wikitext2/autoround --transformers-src $TFMSRC

# 9B evals (parallel)
(
    eval_one 4 ../results/qwen3_5_9b_gpqa/eval_results.json \
        --model-spec "gpqa_ar|hf|../results/qwen3_5_9b_gpqa/autoround" \
        --transformers-src $TFMSRC
) &
(
    eval_one 5 ../results/qwen3_5_9b_gsm8k/eval_results.json \
        --model-spec "gsm8k_ar|hf|../results/qwen3_5_9b_gsm8k/autoround" \
        --transformers-src $TFMSRC
) &
(
    eval_one 6 ../results/qwen3_5_9b_humaneval/eval_results.json \
        --model-spec "humaneval_ar|hf|../results/qwen3_5_9b_humaneval/autoround" \
        --transformers-src $TFMSRC
) &
(
    eval_one 7 ../results/qwen3_5_9b_mmlu/eval_results.json \
        --model-spec "mmlu_ar|hf|../results/qwen3_5_9b_mmlu/autoround" \
        --transformers-src $TFMSRC
) &
wait

eval_one 4 ../results/qwen3_5_9b_wikitext2/eval_results.json \
    --model-spec "wikitext2_ar|hf|../results/qwen3_5_9b_wikitext2/autoround" \
    --transformers-src $TFMSRC

log "===== ALL EXPERIMENTS AND EVALUATIONS COMPLETE ====="
log "$(date)"
