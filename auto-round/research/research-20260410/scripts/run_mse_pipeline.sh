#!/bin/bash
# Multi-Seed Ensemble (MSE) Pipeline
# Reuses existing scored.jsonl + generates missing seeds + combines via logdet
set -e

PYBIN=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
RDIR=/data01/home/chenzx/project/auto-round/research/research-20260410
SDIR=$RDIR/scripts
EVAL_SDIR=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite
TFMSRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main
DATA=$RDIR/data

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ============================================================
# PHASE 1: Generate missing seed runs (parallel)
# ============================================================
# Available scored files:
#   0.6B: beam_v3 (seed=20260410, 256), beam_v3_iseed (seed=2007340552, 256) → need 1 more
#   4B:   beam_v3 (seed=20260410, 192), beam_v3_seed2 (seed=2, 144) → need 1 more
#   8B:   beam_v3 (seed=20260410, 160) → need 2 more
#   9B:   beam_v3 (seed=20260410, 160) → need 2 more

# Compute model-intrinsic seeds for the additional runs
log "Computing additional seeds..."

# For 0.6B: need seed_c (we have seed=20260410 and seed=2007340552)
SEED_06B_C=$($PYBIN -c "
import sys; sys.path.insert(0, '$SDIR')
from generate_glis import compute_model_intrinsic_seed
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('/data01/home/chenzx/model/Qwen3-0.6B', torch_dtype=torch.bfloat16, device_map='cpu')
iseed = compute_model_intrinsic_seed(model)
# Third seed: offset from intrinsic
seed_c = (iseed + 7919) % (2**31)
print(seed_c)
del model
" 2>/dev/null)
log "0.6B seed_c=$SEED_06B_C"

# For 4B: need seed_c (we have seed=20260410 and seed=2)
SEED_4B_C=$($PYBIN -c "
import sys; sys.path.insert(0, '$SDIR')
from generate_glis import compute_model_intrinsic_seed
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('/data01/home/chenzx/model/Qwen3-4B-Instruct-2507', torch_dtype=torch.bfloat16, device_map='cpu')
iseed = compute_model_intrinsic_seed(model)
print(iseed)
del model
" 2>/dev/null)
log "4B seed_c=$SEED_4B_C"

# For 8B: need seed_b and seed_c
SEED_8B_BC=$($PYBIN -c "
import sys; sys.path.insert(0, '$SDIR')
from generate_glis import compute_model_intrinsic_seed
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('/data01/home/chenzx/model/Qwen3-8B', torch_dtype=torch.bfloat16, device_map='cpu')
iseed = compute_model_intrinsic_seed(model)
seed_c = (iseed + 7919) % (2**31)
print(f'{iseed} {seed_c}')
del model
" 2>/dev/null)
SEED_8B_B=$(echo $SEED_8B_BC | awk '{print $1}')
SEED_8B_C=$(echo $SEED_8B_BC | awk '{print $2}')
log "8B seed_b=$SEED_8B_B seed_c=$SEED_8B_C"

# For 9B: need seed_b and seed_c
SEED_9B_BC=$($PYBIN -c "
import sys
sys.path.insert(0, '$SDIR')
sys.path.insert(0, '$TFMSRC/src')
from generate_glis import compute_model_intrinsic_seed
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('/data01/home/chenzx/model/Qwen3.5-9B', torch_dtype=torch.bfloat16, device_map='cpu', trust_remote_code=True)
iseed = compute_model_intrinsic_seed(model)
seed_c = (iseed + 7919) % (2**31)
print(f'{iseed} {seed_c}')
del model
" 2>/dev/null)
SEED_9B_B=$(echo $SEED_9B_BC | awk '{print $1}')
SEED_9B_C=$(echo $SEED_9B_BC | awk '{print $2}')
log "9B seed_b=$SEED_9B_B seed_c=$SEED_9B_C"

# Launch parallel generation of missing seeds
log "Launching parallel generation..."

# 0.6B seed_c on GPU 0
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3-0.6B \
    --out-file "$DATA/qwen3_06b_mse_seedc_selected.jsonl" \
    --seed "$SEED_06B_C" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:0 --dtype bfloat16 &
PID_06B=$!

# 4B seed_c on GPU 1
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --out-file "$DATA/qwen3_4b_mse_seedc_selected.jsonl" \
    --seed "$SEED_4B_C" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:1 --dtype bfloat16 &
PID_4B=$!

# 8B seed_b on GPU 2
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3-8B \
    --out-file "$DATA/qwen3_8b_mse_seedb_selected.jsonl" \
    --seed "$SEED_8B_B" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:2 --dtype bfloat16 &
PID_8B_B=$!

# 8B seed_c on GPU 3
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3-8B \
    --out-file "$DATA/qwen3_8b_mse_seedc_selected.jsonl" \
    --seed "$SEED_8B_C" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:3 --dtype bfloat16 &
PID_8B_C=$!

# 9B seed_b on GPU 5
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-file "$DATA/qwen3_5_9b_mse_seedb_selected.jsonl" \
    --seed "$SEED_9B_B" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:5 --dtype bfloat16 \
    --transformers-src "$TFMSRC" --trust-remote-code &
PID_9B_B=$!

# 9B seed_c on GPU 6
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-file "$DATA/qwen3_5_9b_mse_seedc_selected.jsonl" \
    --seed "$SEED_9B_C" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:6 --dtype bfloat16 \
    --transformers-src "$TFMSRC" --trust-remote-code &
PID_9B_C=$!

log "All generation jobs launched. PIDs: 06B=$PID_06B 4B=$PID_4B 8B_b=$PID_8B_B 8B_c=$PID_8B_C 9B_b=$PID_9B_B 9B_c=$PID_9B_C"

# Wait for all generation to finish
wait $PID_06B && log "0.6B seed_c gen done" || log "0.6B seed_c gen FAILED"
wait $PID_4B && log "4B seed_c gen done" || log "4B seed_c gen FAILED"
wait $PID_8B_B && log "8B seed_b gen done" || log "8B seed_b gen FAILED"
wait $PID_8B_C && log "8B seed_c gen done" || log "8B seed_c gen FAILED"
wait $PID_9B_B && log "9B seed_b gen done" || log "9B seed_b gen FAILED"
wait $PID_9B_C && log "9B seed_c gen done" || log "9B seed_c gen FAILED"
log "All generation done."

# ============================================================
# PHASE 2: Combine scored files and reselect
# ============================================================
log "Combining scored files..."

# 0.6B: 3 scored files
$PYBIN "$SDIR/combine_scored.py" \
    --scored-files \
        "$DATA/qwen3_06b_beam_v3_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_06b_beam_v3_iseed_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_06b_mse_seedc_selected.jsonl.scored.jsonl" \
    --tokenizer /data01/home/chenzx/model/Qwen3-0.6B \
    --out-dir "$DATA/qwen3_06b_mse"
log "0.6B combine done"

# 4B: 3 scored files
$PYBIN "$SDIR/combine_scored.py" \
    --scored-files \
        "$DATA/qwen3_4b_beam_v3_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_4b_beam_v3_seed2_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_4b_mse_seedc_selected.jsonl.scored.jsonl" \
    --tokenizer /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --out-dir "$DATA/qwen3_4b_mse"
log "4B combine done"

# 8B: 3 scored files
$PYBIN "$SDIR/combine_scored.py" \
    --scored-files \
        "$DATA/qwen3_8b_beam_v3_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_8b_mse_seedb_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_8b_mse_seedc_selected.jsonl.scored.jsonl" \
    --tokenizer /data01/home/chenzx/model/Qwen3-8B \
    --out-dir "$DATA/qwen3_8b_mse"
log "8B combine done"

# 9B: 3 scored files
$PYBIN "$SDIR/combine_scored.py" \
    --scored-files \
        "$DATA/qwen3_5_9b_beam_v3_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_5_9b_mse_seedb_selected.jsonl.scored.jsonl" \
        "$DATA/qwen3_5_9b_mse_seedc_selected.jsonl.scored.jsonl" \
    --tokenizer /data01/home/chenzx/model/Qwen3.5-9B \
    --out-dir "$DATA/qwen3_5_9b_mse"
log "9B combine done"

# ============================================================
# PHASE 3: Quantize (parallel on 4 GPUs)
# ============================================================
log "Starting quantization..."

# 0.6B quant on GPU 0
mkdir -p "$RDIR/results/qwen3_06b_mse"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-0.6B \
    --dataset "$DATA/qwen3_06b_mse/concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round \
    --output_dir "$RDIR/results/qwen3_06b_mse/autoround" \
    --device cuda:0 &
PID_Q06B=$!

# 4B quant on GPU 1
mkdir -p "$RDIR/results/qwen3_4b_mse"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --dataset "$DATA/qwen3_4b_mse/concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round \
    --output_dir "$RDIR/results/qwen3_4b_mse/autoround" \
    --device cuda:1 &
PID_Q4B=$!

# 8B quant on GPU 2 (batch_size 1)
mkdir -p "$RDIR/results/qwen3_8b_mse"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-8B \
    --dataset "$DATA/qwen3_8b_mse/concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round --batch_size 1 \
    --output_dir "$RDIR/results/qwen3_8b_mse/autoround" \
    --device cuda:2 &
PID_Q8B=$!

# 9B quant on GPU 5
mkdir -p "$RDIR/results/qwen3_5_9b_mse"
$PYBIN "$EVAL_SDIR/quantize_calib_dataset.py" \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset "$DATA/qwen3_5_9b_mse/concat_packed.jsonl" \
    --output-dir "$RDIR/results/qwen3_5_9b_mse/autoround" \
    --transformers-src "$TFMSRC" --trust-remote-code &
PID_Q9B=$!

wait $PID_Q06B && log "0.6B quant done" || log "0.6B quant FAILED"
wait $PID_Q4B && log "4B quant done" || log "4B quant FAILED"
wait $PID_Q8B && log "8B quant done" || log "8B quant FAILED"
wait $PID_Q9B && log "9B quant done" || log "9B quant FAILED"
log "All quantization done."

# ============================================================
# PHASE 4: Evaluate (parallel)
# ============================================================
log "Starting evaluation..."

# Find quantized model paths
Q06B_PATH=$(find "$RDIR/results/qwen3_06b_mse/autoround" -name "quantization_config.json" -exec dirname {} \; | head -1)
Q4B_PATH=$(find "$RDIR/results/qwen3_4b_mse/autoround" -name "quantization_config.json" -exec dirname {} \; | head -1)
Q8B_PATH=$(find "$RDIR/results/qwen3_8b_mse/autoround" -name "quantization_config.json" -exec dirname {} \; | head -1)
Q9B_PATH="$RDIR/results/qwen3_5_9b_mse/autoround"

[ -z "$Q06B_PATH" ] && Q06B_PATH="$RDIR/results/qwen3_06b_mse/autoround/Qwen3-0.6B-w4g128"
[ -z "$Q4B_PATH" ] && Q4B_PATH="$RDIR/results/qwen3_4b_mse/autoround/Qwen3-4B-Instruct-2507-w4g128"
[ -z "$Q8B_PATH" ] && Q8B_PATH="$RDIR/results/qwen3_8b_mse/autoround/Qwen3-8B-w4g128"

$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_06b_mse|hf|$Q06B_PATH" \
    --out-file "$RDIR/results/qwen3_06b_mse/eval.json" \
    --device cuda:0 &
PID_E06B=$!

$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_4b_mse|hf|$Q4B_PATH" \
    --out-file "$RDIR/results/qwen3_4b_mse/eval.json" \
    --device cuda:1 &
PID_E4B=$!

$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_8b_mse|hf|$Q8B_PATH" \
    --out-file "$RDIR/results/qwen3_8b_mse/eval.json" \
    --device cuda:2 &
PID_E8B=$!

$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_5_9b_mse|hf|$Q9B_PATH" \
    --out-file "$RDIR/results/qwen3_5_9b_mse/eval.json" \
    --device cuda:5 \
    --transformers-src "$TFMSRC" --trust-remote-code &
PID_E9B=$!

wait $PID_E06B && log "0.6B eval done" || log "0.6B eval FAILED"
wait $PID_E4B && log "4B eval done" || log "4B eval FAILED"
wait $PID_E8B && log "8B eval done" || log "8B eval FAILED"
wait $PID_E9B && log "9B eval done" || log "9B eval FAILED"

# ============================================================
# PHASE 5: Collect results
# ============================================================
log "Collecting results..."
$PYBIN -c "
import json, os

RDIR = '$RDIR'
methods = [
    ('Section16 best', '0.6B', None, 35.10),
    ('Section16 best', '4B',   None, 60.54),
    ('Section16 best', '8B',   None, 63.62),
    ('Section16 best', '9B',   None, 66.69),
    ('beam_v3 s=20260410', '0.6B', 'qwen3_06b_beam_v3_concat', None),
    ('beam_v3 s=20260410', '4B',   'qwen3_4b_beam_v3_concat', None),
    ('beam_v3 s=20260410', '8B',   'qwen3_8b_beam_v3_concat', None),
    ('beam_v3 s=20260410', '9B',   'qwen3_5_9b_beam_v3_concat', None),
    ('GLIS logdet',   '0.6B', 'qwen3_06b_glis_concat', None),
    ('GLIS logdet',   '4B',   'qwen3_4b_glis_concat', None),
    ('GLIS logdet',   '8B',   'qwen3_8b_glis_concat', None),
    ('GLIS logdet',   '9B',   'qwen3_5_9b_glis_concat', None),
    ('MSE (ours)',     '0.6B', 'qwen3_06b_mse', None),
    ('MSE (ours)',     '4B',   'qwen3_4b_mse', None),
    ('MSE (ours)',     '8B',   'qwen3_8b_mse', None),
    ('MSE (ours)',     '9B',   'qwen3_5_9b_mse', None),
]

print(f\"{'Method':<22} {'Model':<6} {'Score':>8}\")
print('-' * 40)
for method, model, dirname, fixed_score in methods:
    if fixed_score is not None:
        print(f\"{method:<22} {model:<6} {fixed_score:>7.2f}%\")
        continue
    eval_path = os.path.join(RDIR, 'results', dirname, 'eval.json')
    if os.path.exists(eval_path):
        try:
            d = json.load(open(eval_path))
            r = list(d['results'].values())[0]
            score = r['overall_mean']
            print(f\"{method:<22} {model:<6} {score*100:>7.2f}%\")
        except Exception as e:
            print(f\"{method:<22} {model:<6}   ERROR: {e}\")
    else:
        print(f\"{method:<22} {model:<6}   (pending)\")
" | tee "$RDIR/results/mse_summary.txt"

log "ALL MSE EXPERIMENTS COMPLETE"
