#!/bin/bash
# Background experiment scheduler - all remaining experiments
# Run with: nohup bash run_remaining_experiments.sh > ../logs/scheduler.log 2>&1 &
set -e

PYBIN=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
RDIR=/data01/home/chenzx/project/auto-round/research/research-20260410
SDIR=$RDIR/scripts
EVAL_SDIR=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite
TFMSRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main

log() { echo "[$(date '+%H:%M:%S')] $*"; }

wait_for_file() {
    # Wait for a file to exist and not be written to for 10s
    local f="$1"
    local timeout="${2:-7200}"
    local elapsed=0
    while [ $elapsed -lt $timeout ]; do
        if [ -f "$f" ]; then
            local sz1=$(stat -c%s "$f" 2>/dev/null || echo 0)
            sleep 10
            local sz2=$(stat -c%s "$f" 2>/dev/null || echo 0)
            if [ "$sz1" = "$sz2" ] && [ "$sz1" -gt 100 ]; then
                return 0
            fi
        fi
        sleep 30
        elapsed=$((elapsed + 40))
    done
    return 1
}

wait_for_pid() {
    local pid="$1"
    while kill -0 "$pid" 2>/dev/null; do sleep 15; done
}

# ============================================================
# PHASE 1: Wait for currently running experiments
# ============================================================

# 1a. Wait for 0.6B beam_v3_iseed generation (GPU 3)
log "Waiting for 0.6B beam_v3_iseed generation..."
wait_for_file "$RDIR/data/qwen3_06b_beam_v3_iseed_selected.jsonl.meta.json" 3600

# 1b. Pack concat for beam_v3_iseed
log "Packing 0.6B beam_v3_iseed concat..."
$PYBIN -c "
import json, random
texts = []
with open('$RDIR/data/qwen3_06b_beam_v3_iseed_selected.jsonl') as f:
    for line in f:
        d = json.loads(line)
        texts.append(d['text'])
# concat packing (same as beam_v3 concat)
random.seed(42)
random.shuffle(texts)
packed = []
buf = ''
for t in texts:
    buf = (buf + ' ' + t).strip() if buf else t
    if len(buf.split()) > 400:
        packed.append(buf)
        buf = ''
if buf:
    packed.append(buf)
out_path = '$RDIR/data/qwen3_06b_beam_v3_iseed_concat_packed.jsonl'
with open(out_path, 'w') as f:
    for p in packed:
        json.dump({'text': p}, f, ensure_ascii=False)
        f.write('\n')
print(f'Packed {len(packed)} entries')
"

# 1c. Quantize 0.6B beam_v3_iseed (GPU 3)
log "Quantizing 0.6B beam_v3_iseed..."
mkdir -p "$RDIR/results/qwen3_06b_beam_v3_iseed_concat"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-0.6B \
    --dataset "$RDIR/data/qwen3_06b_beam_v3_iseed_concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round \
    --output_dir "$RDIR/results/qwen3_06b_beam_v3_iseed_concat/autoround" \
    --device cuda:3

# 1d. Eval 0.6B beam_v3_iseed (GPU 3)
log "Evaluating 0.6B beam_v3_iseed..."
$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_06b_beam_v3_iseed|hf|$RDIR/results/qwen3_06b_beam_v3_iseed_concat/autoround/Qwen3-0.6B-w4g128" \
    --out-file "$RDIR/results/qwen3_06b_beam_v3_iseed_concat/eval.json" \
    --device cuda:3
log "0.6B beam_v3_iseed eval done"

# ============================================================
# PHASE 2: Wait for 9B GLIS quant (GPU 5), then eval
# ============================================================
log "Waiting for 9B GLIS quant to finish..."
wait_for_file "$RDIR/results/qwen3_5_9b_glis_concat/autoround/quantize_config.json" 5400

# Eval 9B GLIS (GPU 5)
log "Evaluating 9B GLIS..."
$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_5_9b_glis_concat|hf|$RDIR/results/qwen3_5_9b_glis_concat/autoround" \
    --out-file "$RDIR/results/qwen3_5_9b_glis_concat/eval.json" \
    --device cuda:5 \
    --transformers-src "$TFMSRC" \
    --trust-remote-code
log "9B GLIS eval done"

# ============================================================
# PHASE 3: Run GLIS hybrid on 4B, 8B, 9B (sequential, GPU 0/1/2)
# ============================================================

# 4B GLIS hybrid gen
log "Generating 4B GLIS hybrid..."
$PYBIN "$SDIR/generate_glis.py" \
    --model /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --out-dir "$RDIR/data/qwen3_4b_glis_hybrid" \
    --device cuda:0 --dtype bfloat16 --prune-mode hybrid

# 4B GLIS hybrid quant
log "Quantizing 4B GLIS hybrid..."
mkdir -p "$RDIR/results/qwen3_4b_glis_hybrid"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --dataset "$RDIR/data/qwen3_4b_glis_hybrid/concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round \
    --output_dir "$RDIR/results/qwen3_4b_glis_hybrid/autoround" \
    --device cuda:0

# 4B GLIS hybrid eval
log "Evaluating 4B GLIS hybrid..."
$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_4b_glis_hybrid|hf|$RDIR/results/qwen3_4b_glis_hybrid/autoround/Qwen3-4B-Instruct-2507-w4g128" \
    --out-file "$RDIR/results/qwen3_4b_glis_hybrid/eval.json" \
    --device cuda:0
log "4B GLIS hybrid done"

# 8B GLIS hybrid gen
log "Generating 8B GLIS hybrid..."
$PYBIN "$SDIR/generate_glis.py" \
    --model /data01/home/chenzx/model/Qwen3-8B \
    --out-dir "$RDIR/data/qwen3_8b_glis_hybrid" \
    --device cuda:1 --dtype bfloat16 --prune-mode hybrid

# 8B GLIS hybrid quant (batch_size 1 for 8B!)
log "Quantizing 8B GLIS hybrid..."
mkdir -p "$RDIR/results/qwen3_8b_glis_hybrid"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-8B \
    --dataset "$RDIR/data/qwen3_8b_glis_hybrid/concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round --batch_size 1 \
    --output_dir "$RDIR/results/qwen3_8b_glis_hybrid/autoround" \
    --device cuda:1

# 8B GLIS hybrid eval
log "Evaluating 8B GLIS hybrid..."
$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_8b_glis_hybrid|hf|$RDIR/results/qwen3_8b_glis_hybrid/autoround/Qwen3-8B-w4g128" \
    --out-file "$RDIR/results/qwen3_8b_glis_hybrid/eval.json" \
    --device cuda:1
log "8B GLIS hybrid done"

# 9B GLIS hybrid gen
log "Generating 9B GLIS hybrid..."
$PYBIN "$SDIR/generate_glis.py" \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --out-dir "$RDIR/data/qwen3_5_9b_glis_hybrid" \
    --device cuda:2 --dtype bfloat16 --prune-mode hybrid \
    --transformers-src "$TFMSRC" --trust-remote-code

# 9B GLIS hybrid quant
log "Quantizing 9B GLIS hybrid..."
mkdir -p "$RDIR/results/qwen3_5_9b_glis_hybrid"
$PYBIN "$EVAL_SDIR/../scripts/quantize_calib_dataset.py" \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --dataset "$RDIR/data/qwen3_5_9b_glis_hybrid/concat_packed.jsonl" \
    --output-dir "$RDIR/results/qwen3_5_9b_glis_hybrid/autoround" \
    --transformers-src "$TFMSRC" --trust-remote-code

# 9B GLIS hybrid eval
log "Evaluating 9B GLIS hybrid..."
$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_5_9b_glis_hybrid|hf|$RDIR/results/qwen3_5_9b_glis_hybrid/autoround" \
    --out-file "$RDIR/results/qwen3_5_9b_glis_hybrid/eval.json" \
    --device cuda:2 \
    --transformers-src "$TFMSRC" \
    --trust-remote-code
log "9B GLIS hybrid done"

# ============================================================
# PHASE 4: Also run beam_v3+iseed on 4B and 8B for comparison
# ============================================================

# Compute intrinsic seeds
SEED_4B=$($PYBIN -c "
import torch, hashlib
m = torch.load('/data01/home/chenzx/model/Qwen3-4B-Instruct-2507/model-00001-of-00002.safetensors', map_location='cpu', weights_only=True) if False else None
# Use same method as GLIS
import sys; sys.path.insert(0, '$SDIR')
from generate_glis import compute_model_intrinsic_seed
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained('/data01/home/chenzx/model/Qwen3-4B-Instruct-2507')
model = AutoModelForCausalLM.from_pretrained('/data01/home/chenzx/model/Qwen3-4B-Instruct-2507', torch_dtype=torch.bfloat16, device_map='cpu')
print(compute_model_intrinsic_seed(model))
del model
" 2>/dev/null)
log "4B intrinsic seed: $SEED_4B"

# 4B beam_v3_iseed
log "Generating 4B beam_v3_iseed..."
$PYBIN "$SDIR/generate_beam_pwrgc.py" \
    --model /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --out-file "$RDIR/data/qwen3_4b_beam_v3_iseed_selected.jsonl" \
    --seed "$SEED_4B" --chunk-size 256 --target-length 576 --min-keep 256 \
    --device cuda:0 --dtype bfloat16

# Pack concat
$PYBIN -c "
import json, random
texts = []
with open('$RDIR/data/qwen3_4b_beam_v3_iseed_selected.jsonl') as f:
    for line in f:
        d = json.loads(line)
        texts.append(d['text'])
random.seed(42); random.shuffle(texts)
packed = []; buf = ''
for t in texts:
    buf = (buf + ' ' + t).strip() if buf else t
    if len(buf.split()) > 400: packed.append(buf); buf = ''
if buf: packed.append(buf)
with open('$RDIR/data/qwen3_4b_beam_v3_iseed_concat_packed.jsonl', 'w') as f:
    for p in packed: json.dump({'text': p}, f, ensure_ascii=False); f.write('\n')
print(f'Packed {len(packed)}')
"

# 4B quant
log "Quantizing 4B beam_v3_iseed..."
mkdir -p "$RDIR/results/qwen3_4b_beam_v3_iseed_concat"
$PYBIN -m auto_round \
    --model /data01/home/chenzx/model/Qwen3-4B-Instruct-2507 \
    --dataset "$RDIR/data/qwen3_4b_beam_v3_iseed_concat_packed.jsonl" \
    --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
    --format auto_round \
    --output_dir "$RDIR/results/qwen3_4b_beam_v3_iseed_concat/autoround" \
    --device cuda:0

# 4B eval
log "Evaluating 4B beam_v3_iseed..."
$PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
    --suite-dir "$SUITE" \
    --model-spec "qwen3_4b_beam_v3_iseed|hf|$RDIR/results/qwen3_4b_beam_v3_iseed_concat/autoround/Qwen3-4B-Instruct-2507-w4g128" \
    --out-file "$RDIR/results/qwen3_4b_beam_v3_iseed_concat/eval.json" \
    --device cuda:0
log "4B beam_v3_iseed done"

# ============================================================
# PHASE 5: Collect all results
# ============================================================
log "Collecting results..."
$PYBIN -c "
import json, os, glob

RDIR = '$RDIR'
methods = [
    ('beam_v3_concat', '0.6B', 'qwen3_06b_beam_v3_concat'),
    ('beam_v3_concat', '4B',   'qwen3_4b_beam_v3_concat'),
    ('beam_v3_concat', '8B',   'qwen3_8b_beam_v3_concat'),
    ('beam_v3_concat', '9B',   'qwen3_5_9b_beam_v3_concat'),
    ('GLIS_logdet',    '0.6B', 'qwen3_06b_glis_concat'),
    ('GLIS_logdet',    '4B',   'qwen3_4b_glis_concat'),
    ('GLIS_logdet',    '8B',   'qwen3_8b_glis_concat'),
    ('GLIS_logdet',    '9B',   'qwen3_5_9b_glis_concat'),
    ('GLIS_hybrid',    '0.6B', 'qwen3_06b_glis_hybrid'),
    ('GLIS_hybrid',    '4B',   'qwen3_4b_glis_hybrid'),
    ('GLIS_hybrid',    '8B',   'qwen3_8b_glis_hybrid'),
    ('GLIS_hybrid',    '9B',   'qwen3_5_9b_glis_hybrid'),
    ('GEAS_concat',    '0.6B', 'qwen3_06b_geas_concat'),
    ('GEAS_concat',    '4B',   'qwen3_4b_geas_concat'),
    ('GEAS_concat',    '8B',   'qwen3_8b_geas_concat'),
    ('beam_v3_iseed',  '0.6B', 'qwen3_06b_beam_v3_iseed_concat'),
    ('beam_v3_iseed',  '4B',   'qwen3_4b_beam_v3_iseed_concat'),
]

print(f\"{'Method':<18} {'Model':<6} {'Score':>8}\")
print('-' * 36)
for method, model, dirname in methods:
    eval_path = os.path.join(RDIR, 'results', dirname, 'eval.json')
    if os.path.exists(eval_path):
        try:
            d = json.load(open(eval_path))
            for k, v in d['results'].items():
                score = v['overall_mean']
                print(f\"{method:<18} {model:<6} {score*100:>7.2f}%\")
                break
        except Exception as e:
            print(f\"{method:<18} {model:<6}   ERROR: {e}\")
    else:
        print(f\"{method:<18} {model:<6}   (pending)\")
" > "$RDIR/results/summary_all.txt"
cat "$RDIR/results/summary_all.txt"
log "ALL EXPERIMENTS COMPLETE"
