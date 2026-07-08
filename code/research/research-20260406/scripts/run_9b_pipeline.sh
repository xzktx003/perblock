#!/bin/bash
set -e
PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPTS_DIR"
TFMSRC=../third_party/transformers_main

echo "=== Starting Qwen3.5-9B pipeline === $(date)"
mkdir -p ../data/qwen3_5_9b ../results/qwen3_5_9b_selfgen_gep ../results/qwen3_5_9b_random_gen

# Step 1: Evaluate existing_mix4 AR (already quantized)
echo "--- Step 1: Evaluating 9B existing_mix4 AR ---"
CUDA_VISIBLE_DEVICES=6 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "existing_mix4_autoround|hf|../results/qwen3_5_9b_existing_mix4/autoround" \
    --out-file ../results/qwen3_5_9b_existing_mix4/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src $TFMSRC &
PID_EVAL=$!

# Step 2: Generate 9B pools (with --transformers-src)
echo "--- Step 2: Generating 9B pool_a ---"
CUDA_VISIBLE_DEVICES=4 $PYTHON generate_pool_select.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-file ../data/qwen3_5_9b/pool_a_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 42 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src $TFMSRC &
PID_A=$!

echo "--- Step 2: Generating 9B pool_b ---"
CUDA_VISIBLE_DEVICES=5 $PYTHON generate_pool_select.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-file ../data/qwen3_5_9b/pool_b_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 10001 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src $TFMSRC &
PID_B=$!

echo "Waiting for generation and existing_mix4 eval..."
wait $PID_A $PID_B
echo "=== Generation complete === $(date)"
wait $PID_EVAL
echo "=== existing_mix4 eval complete ==="

# Step 3: Merge pools and select top-128 selfgen_gep + bottom-half random
echo "--- Step 3: Merging pools ---"
$PYTHON -c "
import json
from pathlib import Path
all_recs = []
for fp in ['../data/qwen3_5_9b/pool_a_192x512.jsonl', '../data/qwen3_5_9b/pool_b_192x512.jsonl']:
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
random_recs = all_recs[len(all_recs)//2:][:128]
for name, recs in [('selfgen_gep', selected), ('random', random_recs)]:
    out = Path(f'../data/qwen3_5_9b/{name}_128x512.jsonl')
    with out.open('w') as f:
        for i, rec in enumerate(recs):
            row = {'text': rec['text'], 'gep': rec['gep'], 'source': rec['source_file'], 'index': i}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    geps = [r['gep'] for r in recs]
    print(f'{name}: n={len(recs)} mean_gep={sum(geps)/len(geps):.4f}')
"

# Step 4: Quantize selfgen_gep and random with AutoRound (GPTQ not supported for 9B)
echo "--- Step 4: Quantizing 9B selfgen_gep AR ---"
CUDA_VISIBLE_DEVICES=4 $PYTHON quantize_calib_dataset.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset ../data/qwen3_5_9b/selfgen_gep_128x512.jsonl \
    --output-dir ../results/qwen3_5_9b_selfgen_gep/autoround \
    --seqlen 512 --nsamples 128 --iters 200 --batch-size 8 \
    --device-map 0 --trust-remote-code &
PID_QA=$!

echo "--- Step 4: Quantizing 9B random AR ---"
CUDA_VISIBLE_DEVICES=5 $PYTHON quantize_calib_dataset.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset ../data/qwen3_5_9b/random_128x512.jsonl \
    --output-dir ../results/qwen3_5_9b_random_gen/autoround \
    --seqlen 512 --nsamples 128 --iters 200 --batch-size 8 \
    --device-map 0 --trust-remote-code &
PID_QB=$!

echo "Waiting for 9B quantization..."
wait $PID_QA $PID_QB
echo "=== 9B quantization complete === $(date)"

# Step 5: Evaluate all 9B quantized models
echo "--- Step 5: Evaluating all 9B models ---"
CUDA_VISIBLE_DEVICES=4 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "selfgen_gep_autoround|hf|../results/qwen3_5_9b_selfgen_gep/autoround" \
    --out-file ../results/qwen3_5_9b_selfgen_gep/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src $TFMSRC &

CUDA_VISIBLE_DEVICES=5 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "random_gen_autoround|hf|../results/qwen3_5_9b_random_gen/autoround" \
    --out-file ../results/qwen3_5_9b_random_gen/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src $TFMSRC &

wait
echo "=== ALL 9B EXPERIMENTS COMPLETE === $(date)"
