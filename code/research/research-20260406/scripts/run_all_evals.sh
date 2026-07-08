#!/bin/bash
# Run all pending evaluations for 8B models after quantization completes.
# Usage: nohup bash run_all_evals.sh > ../logs/run_all_evals.log 2>&1 &

set -e
PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPTS_DIR"

echo "=== Waiting for 8B quantization to complete ==="

# Wait for all 8B quantization outputs
wait_for_file() {
    local pattern="$1"
    local name="$2"
    while true; do
        # Check for single or sharded safetensors
        if ls ${pattern}/*.safetensors 1>/dev/null 2>&1; then
            echo "$name: DONE ($(date))"
            return 0
        fi
        sleep 30
    done
}

wait_for_file "../results/qwen3_8b_selfgen_gep/autoround" "8B selfgen_gep AR"
wait_for_file "../results/qwen3_8b_selfgen_gep/gptq" "8B selfgen_gep GPTQ"
wait_for_file "../results/qwen3_8b_random_gen/autoround" "8B random AR"
wait_for_file "../results/qwen3_8b_random_gen/gptq" "8B random GPTQ"

echo "=== All 8B quantizations complete. Starting evaluations ==="

# Eval 8B selfgen_gep (GPU 4)
echo "--- Evaluating 8B selfgen_gep ---"
CUDA_VISIBLE_DEVICES=4 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "selfgen_gep_autoround|hf|../results/qwen3_8b_selfgen_gep/autoround" \
    --model-spec "selfgen_gep_gptq|gptqmodel|../results/qwen3_8b_selfgen_gep/gptq" \
    --out-file ../results/qwen3_8b_selfgen_gep/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code

echo "--- Evaluating 8B random_gen ---"
CUDA_VISIBLE_DEVICES=5 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "random_gen_autoround|hf|../results/qwen3_8b_random_gen/autoround" \
    --model-spec "random_gen_gptq|gptqmodel|../results/qwen3_8b_random_gen/gptq" \
    --out-file ../results/qwen3_8b_random_gen/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code

echo "=== 8B evaluations complete ==="

# Now start Qwen3.5-9B pipeline
echo "=== Starting Qwen3.5-9B pipeline ==="
mkdir -p ../data/qwen3_5_9b ../results/qwen3_5_9b_fp16

# 9B pool generation (GPU 4, 5)
echo "--- Generating 9B pool_a ---"
CUDA_VISIBLE_DEVICES=4 $PYTHON generate_pool_select.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-file ../data/qwen3_5_9b/pool_a_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 42 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code &
PID_A=$!

echo "--- Generating 9B pool_b ---"
CUDA_VISIBLE_DEVICES=5 $PYTHON generate_pool_select.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-file ../data/qwen3_5_9b/pool_b_192x512.jsonl \
    --pool-size 192 --select-size 192 --target-length 512 \
    --sort-by random --seed 10001 \
    --device cuda:0 --dtype bfloat16 --trust-remote-code &
PID_B=$!

# 9B existing_mix4 quantization (GPU 6, 7) - only AutoRound (GPTQ doesn't support qwen3_5)
echo "--- Quantizing 9B existing_mix4 AutoRound ---"
CUDA_VISIBLE_DEVICES=6 $PYTHON quantize_calib_dataset.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset ../data/existing_calibration_sets/existing_mix4_128x512.jsonl \
    --output-dir ../results/qwen3_5_9b_existing_mix4/autoround \
    --seqlen 512 --nsamples 128 --iters 200 --batch-size 8 \
    --device-map 0 --trust-remote-code &
PID_MIX4=$!

# 9B FP16 baseline eval (GPU 7)
echo "--- Evaluating 9B FP16 baseline ---"
CUDA_VISIBLE_DEVICES=7 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "fp16|hf|/data01/home/chenzx/model/Qwen3.5-9B" \
    --out-file ../results/qwen3_5_9b_fp16/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src ../third_party/transformers_main &
PID_FP16=$!

echo "Waiting for 9B generation and baseline tasks..."
wait $PID_A $PID_B $PID_MIX4 $PID_FP16

echo "=== 9B generation and baselines complete ==="

# Merge 9B pools and create selfgen_gep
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
    print(f'{name}: mean_gep={sum(geps)/len(geps):.4f}')
"

# 9B selfgen_gep AutoRound (GPU 4)
echo "--- Quantizing 9B selfgen_gep AutoRound ---"
CUDA_VISIBLE_DEVICES=4 $PYTHON quantize_calib_dataset.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset ../data/qwen3_5_9b/selfgen_gep_128x512.jsonl \
    --output-dir ../results/qwen3_5_9b_selfgen_gep/autoround \
    --seqlen 512 --nsamples 128 --iters 200 --batch-size 8 \
    --device-map 0 --trust-remote-code &

# 9B random AutoRound (GPU 5)
echo "--- Quantizing 9B random AutoRound ---"
CUDA_VISIBLE_DEVICES=5 $PYTHON quantize_calib_dataset.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset ../data/qwen3_5_9b/random_128x512.jsonl \
    --output-dir ../results/qwen3_5_9b_random_gen/autoround \
    --seqlen 512 --nsamples 128 --iters 200 --batch-size 8 \
    --device-map 0 --trust-remote-code &

wait

echo "=== 9B quantization complete. Starting evaluations ==="

# Eval all 9B models (AutoRound only, GPTQ doesn't support qwen3_5)
CUDA_VISIBLE_DEVICES=4 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "selfgen_gep_autoround|hf|../results/qwen3_5_9b_selfgen_gep/autoround" \
    --out-file ../results/qwen3_5_9b_selfgen_gep/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src ../third_party/transformers_main

CUDA_VISIBLE_DEVICES=5 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "random_gen_autoround|hf|../results/qwen3_5_9b_random_gen/autoround" \
    --out-file ../results/qwen3_5_9b_random_gen/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src ../third_party/transformers_main

CUDA_VISIBLE_DEVICES=6 $PYTHON evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "existing_mix4_autoround|hf|../results/qwen3_5_9b_existing_mix4/autoround" \
    --out-file ../results/qwen3_5_9b_existing_mix4/eval_results.json \
    --device cuda:0 --dtype bfloat16 --trust-remote-code \
    --transformers-src ../third_party/transformers_main

echo "=== ALL EXPERIMENTS COMPLETE ==="
echo "$(date)"
