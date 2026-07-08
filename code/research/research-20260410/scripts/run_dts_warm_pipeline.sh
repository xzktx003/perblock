#!/bin/bash
# Additional DTS variant experiments to run overnight
# DTS-warm: near-greedy with temperature=0.3 + fixed seed per beam (still deterministic) 
# Run: nohup bash run_dts_warm_pipeline.sh > ../logs/dts_warm_scheduler.log 2>&1 &
# Note: no set -e to allow background jobs to fail gracefully

PYBIN=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
RDIR=/data01/home/chenzx/project/auto-round/research/research-20260410
SDIR=$RDIR/scripts
EVAL_SDIR=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
QUANT=$EVAL_SDIR/quantize_calib_dataset.py
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite
TFMSRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main

M06=/data01/home/chenzx/model/Qwen3-0.6B
M4B=/data01/home/chenzx/model/Qwen3-4B-Instruct-2507
M8B=/data01/home/chenzx/model/Qwen3-8B
M9B=/data01/home/chenzx/model/Qwen3.5-9B

DATA=$RDIR/data
RES=$RDIR/results
mkdir -p "$RES"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

wait_for_file() {
    local f="$1"; local timeout="${2:-7200}"; local elapsed=0
    log "  Waiting for: $f"
    while [ $elapsed -lt $timeout ]; do
        if [ -f "$f" ]; then
            local sz1=$(stat -c%s "$f" 2>/dev/null || echo 0)
            sleep 10
            local sz2=$(stat -c%s "$f" 2>/dev/null || echo 0)
            if [ "$sz1" = "$sz2" ] && [ "$sz1" -gt 100 ]; then
                log "  Found: $f"; return 0
            fi
        fi
        sleep 30; elapsed=$((elapsed + 40))
    done
    log "  TIMEOUT: $f"; return 1
}

concat_pack() {
    local SELECTED_JSONL="$1"
    local OUTPUT_JSONL="$2"
    local MODEL_PATH="$3"
    local EXTRA_ARGS="${4:-}"

    log "  Packing: $SELECTED_JSONL -> $OUTPUT_JSONL"
    $PYBIN -c "
import json, random, sys
sys.path.insert(0, '$SDIR')
extra = '$EXTRA_ARGS'.split()
tfmsrc = None; trc = False
for i, a in enumerate(extra):
    if a == '--transformers-src' and i+1 < len(extra): tfmsrc = extra[i+1]
    if a == '--trust-remote-code': trc = True
if tfmsrc:
    from model_utils import enable_transformers_source
    enable_transformers_source(tfmsrc)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('$MODEL_PATH', trust_remote_code=trc)
texts = []
with open('$SELECTED_JSONL') as f:
    for line in f:
        d = json.loads(line); texts.append(d.get('text',''))
random.seed(42); random.shuffle(texts)
seqlen = 512
all_ids = []
for t in texts:
    ids = tok(t, truncation=False, add_special_tokens=False)['input_ids']
    all_ids.extend(ids)
margin = 10; windows = []
for start in range(0, len(all_ids) - seqlen, seqlen + margin):
    chunk = all_ids[start:start + seqlen + margin]
    text = tok.decode(chunk, skip_special_tokens=True)
    check = tok(text, truncation=True, max_length=seqlen)['input_ids']
    if len(check) >= seqlen: windows.append(text)
with open('$OUTPUT_JSONL', 'w') as f:
    for i, w in enumerate(windows):
        json.dump({'index': i, 'text': w}, f, ensure_ascii=False); f.write('\n')
print(f'Packed {len(windows)} windows from {len(texts)} texts ({len(all_ids)} tokens)')
"
}

# ============================================================
# Wait for DTS pipeline (Phase 3) to free GPUs, or wait for specific files
# We wait for DTS-concat eval results to exist (meaning Phase 3 done)
# ============================================================
log "============================================"
log "DTS-warm Pipeline: waiting for DTS basic pipeline to complete..."
log "============================================"

# Wait for DTS basic to finish at least the concat quant+eval on each model
wait_for_file "$RES/qwen3_06b_dts_concat/eval.json" 14400
wait_for_file "$RES/qwen3_4b_dts_concat/eval.json" 14400
wait_for_file "$RES/qwen3_8b_dts_concat/eval.json" 14400
wait_for_file "$RES/qwen3_5_9b_dts_concat/eval.json" 14400
log "DTS basic pipeline complete. Starting DTS-warm variants..."

# ============================================================
# PHASE A: Generate DTS-warm (temperature=0.3 with seed from initial_token)
# This uses model.generate with do_sample=True, temperature=0.3
# seed = hash(initial_token_id) for determinism
# ============================================================

# Generate DTS-warm for all models in parallel
log "Phase A: Generating DTS-warm on all GPUs..."

CUDA_VISIBLE_DEVICES=0 nohup $PYBIN $SDIR/generate_dts_warm.py \
    --model "$M06" \
    --out-file "$DATA/qwen3_06b_dts_warm_selected.jsonl" \
    --initial-beams 512 --final-select 128 --target-length 576 \
    --chunk-size 256 --min-keep 256 --gen-batch-size 32 \
    --temperature 0.3 --device cuda:0 --dtype bfloat16 \
    > ../logs/dts_warm_06b.log 2>&1 &
PID_06=$!

CUDA_VISIBLE_DEVICES=1 nohup $PYBIN $SDIR/generate_dts_warm.py \
    --model "$M4B" \
    --out-file "$DATA/qwen3_4b_dts_warm_selected.jsonl" \
    --initial-beams 512 --final-select 128 --target-length 576 \
    --chunk-size 256 --min-keep 256 --gen-batch-size 16 \
    --temperature 0.3 --device cuda:0 --dtype bfloat16 \
    > ../logs/dts_warm_4b.log 2>&1 &
PID_4B=$!

CUDA_VISIBLE_DEVICES=2 nohup $PYBIN $SDIR/generate_dts_warm.py \
    --model "$M8B" \
    --out-file "$DATA/qwen3_8b_dts_warm_selected.jsonl" \
    --initial-beams 512 --final-select 128 --target-length 576 \
    --chunk-size 256 --min-keep 256 --gen-batch-size 8 \
    --temperature 0.3 --device cuda:0 --dtype bfloat16 \
    > ../logs/dts_warm_8b.log 2>&1 &
PID_8B=$!

CUDA_VISIBLE_DEVICES=3 nohup $PYBIN $SDIR/generate_dts_warm.py \
    --model "$M9B" \
    --out-file "$DATA/qwen3_9b_dts_warm_selected.jsonl" \
    --initial-beams 512 --final-select 128 --target-length 576 \
    --chunk-size 256 --min-keep 256 --gen-batch-size 8 \
    --temperature 0.3 --device cuda:0 --dtype bfloat16 \
    --transformers-src "$TFMSRC" --trust-remote-code \
    > ../logs/dts_warm_9b.log 2>&1 &
PID_9B=$!

log "Waiting for all DTS-warm generations..."
wait $PID_06 && log "0.6B gen done" || log "0.6B gen FAILED"
wait $PID_4B && log "4B gen done" || log "4B gen FAILED"
wait $PID_8B && log "8B gen done" || log "8B gen FAILED" 
wait $PID_9B && log "9B gen done" || log "9B gen FAILED"

# ============================================================
# PHASE B: Pack + Quant + Eval DTS-warm
# ============================================================
log "Phase B: Packing DTS-warm..."

concat_pack "$DATA/qwen3_06b_dts_warm_selected.jsonl" "$DATA/qwen3_06b_dts_warm_concat_packed.jsonl" "$M06"
concat_pack "$DATA/qwen3_4b_dts_warm_selected.jsonl" "$DATA/qwen3_4b_dts_warm_concat_packed.jsonl" "$M4B"
concat_pack "$DATA/qwen3_8b_dts_warm_selected.jsonl" "$DATA/qwen3_8b_dts_warm_concat_packed.jsonl" "$M8B"
concat_pack "$DATA/qwen3_9b_dts_warm_selected.jsonl" "$DATA/qwen3_9b_dts_warm_concat_packed.jsonl" "$M9B" "--transformers-src $TFMSRC --trust-remote-code"

log "Phase B: Quant+Eval DTS-warm (parallel GPUs)..."

# 0.6B
(
    mkdir -p "$RES/qwen3_06b_dts_warm_concat"
    CUDA_VISIBLE_DEVICES=0 $PYBIN -m auto_round --model "$M06" \
        --dataset "$DATA/qwen3_06b_dts_warm_concat_packed.jsonl" \
        --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
        --format auto_round --output_dir "$RES/qwen3_06b_dts_warm_concat/autoround" --device cuda:0
    CUDA_VISIBLE_DEVICES=0 $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" --model-spec "qwen3_06b_dts_warm|hf|$RES/qwen3_06b_dts_warm_concat/autoround" \
        --out-file "$RES/qwen3_06b_dts_warm_concat/eval.json" --device cuda:0
) &
P06=$!

# 4B
(
    mkdir -p "$RES/qwen3_4b_dts_warm_concat"
    CUDA_VISIBLE_DEVICES=1 $PYBIN -m auto_round --model "$M4B" \
        --dataset "$DATA/qwen3_4b_dts_warm_concat_packed.jsonl" \
        --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
        --format auto_round --output_dir "$RES/qwen3_4b_dts_warm_concat/autoround" --device cuda:0
    CUDA_VISIBLE_DEVICES=1 $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" --model-spec "qwen3_4b_dts_warm|hf|$RES/qwen3_4b_dts_warm_concat/autoround" \
        --out-file "$RES/qwen3_4b_dts_warm_concat/eval.json" --device cuda:0
) &
P4B=$!

# 8B
(
    mkdir -p "$RES/qwen3_8b_dts_warm_concat"
    CUDA_VISIBLE_DEVICES=2 $PYBIN -m auto_round --model "$M8B" \
        --dataset "$DATA/qwen3_8b_dts_warm_concat_packed.jsonl" \
        --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
        --format auto_round --output_dir "$RES/qwen3_8b_dts_warm_concat/autoround" --device cuda:0 --batch_size 1
    CUDA_VISIBLE_DEVICES=2 $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" --model-spec "qwen3_8b_dts_warm|hf|$RES/qwen3_8b_dts_warm_concat/autoround" \
        --out-file "$RES/qwen3_8b_dts_warm_concat/eval.json" --device cuda:0
) &
P8B=$!

# 9B
(
    mkdir -p "$RES/qwen3_5_9b_dts_warm_concat"
    CUDA_VISIBLE_DEVICES=3 $PYBIN "$QUANT" --model "$M9B" \
        --dataset "$DATA/qwen3_9b_dts_warm_concat_packed.jsonl" \
        --output-dir "$RES/qwen3_5_9b_dts_warm_concat/autoround" \
        --transformers-src "$TFMSRC" --trust-remote-code
    CUDA_VISIBLE_DEVICES=3 $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" --model-spec "qwen3_5_9b_dts_warm|hf|$RES/qwen3_5_9b_dts_warm_concat/autoround" \
        --out-file "$RES/qwen3_5_9b_dts_warm_concat/eval.json" --device cuda:0 \
        --transformers-src "$TFMSRC" --trust-remote-code
) &
P9B=$!

wait $P06 && log "0.6B DTS-warm done" || log "0.6B DTS-warm FAILED"
wait $P4B && log "4B DTS-warm done" || log "4B DTS-warm FAILED"
wait $P8B && log "8B DTS-warm done" || log "8B DTS-warm FAILED"
wait $P9B && log "9B DTS-warm done" || log "9B DTS-warm FAILED"

# ============================================================
# Summary
# ============================================================
log "============================================"
log "DTS-warm Pipeline COMPLETE"
log "============================================"

for DIR in qwen3_06b_dts_warm_concat qwen3_4b_dts_warm_concat qwen3_8b_dts_warm_concat qwen3_5_9b_dts_warm_concat; do
    EVAL="$RES/$DIR/eval.json"
    if [ -f "$EVAL" ]; then
        SCORE=$(python3 -c "import json; d=json.load(open('$EVAL')); print(f'{d[\"average_score\"]*100:.2f}%')" 2>/dev/null || echo "???")
        log "  $DIR: $SCORE"
    else
        log "  $DIR: NO RESULT"
    fi
done
