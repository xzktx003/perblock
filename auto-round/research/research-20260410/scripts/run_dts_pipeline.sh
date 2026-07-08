#!/bin/bash
# Overnight DTS experiment scheduler
# Waits for DTS generation → pack → quantize → evaluate for all 4 models
# Run: nohup bash run_dts_pipeline.sh > ../logs/dts_scheduler.log 2>&1 &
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
    local f="$1"
    local timeout="${2:-7200}"
    local elapsed=0
    log "  Waiting for: $f (timeout=${timeout}s)"
    while [ $elapsed -lt $timeout ]; do
        if [ -f "$f" ]; then
            local sz1=$(stat -c%s "$f" 2>/dev/null || echo 0)
            sleep 10
            local sz2=$(stat -c%s "$f" 2>/dev/null || echo 0)
            if [ "$sz1" = "$sz2" ] && [ "$sz1" -gt 100 ]; then
                log "  Found: $f (${sz1} bytes)"
                return 0
            fi
        fi
        sleep 30
        elapsed=$((elapsed + 40))
    done
    log "  TIMEOUT waiting for $f"
    return 1
}

# ============================================================
# concat_pack: takes selected.jsonl, produces concat_packed.jsonl
# Uses the canonical stream-and-split method matching preprocess_calib_datasets.py
# ============================================================
concat_pack() {
    local SELECTED_JSONL="$1"
    local OUTPUT_JSONL="$2"
    local MODEL_PATH="$3"
    local EXTRA_ARGS="${4:-}"  # e.g. --transformers-src ... --trust-remote-code

    log "  Concat packing: $SELECTED_JSONL -> $OUTPUT_JSONL"
    $PYBIN -c "
import json, random, sys
sys.path.insert(0, '$SDIR')
from model_utils import load_tokenizer_and_model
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
        d = json.loads(line)
        texts.append(d.get('text',''))

random.seed(42)
random.shuffle(texts)

seqlen = 512
all_ids = []
for t in texts:
    ids = tok(t, truncation=False, add_special_tokens=False)['input_ids']
    all_ids.extend(ids)

margin = 10
windows = []
for start in range(0, len(all_ids) - seqlen, seqlen + margin):
    chunk = all_ids[start:start + seqlen + margin]
    text = tok.decode(chunk, skip_special_tokens=True)
    check = tok(text, truncation=True, max_length=seqlen)['input_ids']
    if len(check) >= seqlen:
        windows.append(text)

with open('$OUTPUT_JSONL', 'w') as f:
    for i, w in enumerate(windows):
        json.dump({'index': i, 'text': w}, f, ensure_ascii=False)
        f.write('\n')
print(f'Packed {len(windows)} windows from {len(texts)} texts ({len(all_ids)} tokens)')
"
}

# ============================================================
# quant_eval: quantize + evaluate an experiment
# ============================================================
quant_eval_standard() {
    # For 0.6B, 4B, 8B (standard auto_round CLI)
    local GPU="$1"
    local MODEL="$2"
    local DATASET="$3"
    local OUT_DIR="$4"
    local NAME="$5"
    local EXTRA_QUANT="${6:-}"  # e.g. --batch_size 1

    log "Quantizing $NAME on GPU $GPU..."
    mkdir -p "$OUT_DIR"
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN -m auto_round \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --bits 4 --group_size 128 --iters 200 --nsamples 128 --seqlen 512 \
        --format auto_round \
        --output_dir "$OUT_DIR/autoround" \
        --device cuda:0 \
        $EXTRA_QUANT

    log "Evaluating $NAME on GPU $GPU..."
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" \
        --model-spec "$NAME|hf|$OUT_DIR/autoround" \
        --out-file "$OUT_DIR/eval.json" \
        --device cuda:0
    
    # Extract score
    local SCORE=$(python3 -c "import json; d=json.load(open('$OUT_DIR/eval.json')); print(f'{d[\"average_score\"]*100:.2f}%')" 2>/dev/null || echo "???")
    log "  $NAME result: $SCORE"
}

quant_eval_9b() {
    # For 9B (uses quantize_calib_dataset.py + transformers-src)
    local GPU="$1"
    local DATASET="$2"
    local OUT_DIR="$3"
    local NAME="$4"

    log "Quantizing $NAME (9B) on GPU $GPU..."
    mkdir -p "$OUT_DIR"
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN "$QUANT" \
        --model "$M9B" \
        --dataset "$DATASET" \
        --output-dir "$OUT_DIR/autoround" \
        --transformers-src "$TFMSRC" --trust-remote-code

    log "Evaluating $NAME (9B) on GPU $GPU..."
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" \
        --model-spec "$NAME|hf|$OUT_DIR/autoround" \
        --out-file "$OUT_DIR/eval.json" \
        --device cuda:0 \
        --transformers-src "$TFMSRC" \
        --trust-remote-code
    
    local SCORE=$(python3 -c "import json; d=json.load(open('$OUT_DIR/eval.json')); print(f'{d[\"average_score\"]*100:.2f}%')" 2>/dev/null || echo "???")
    log "  $NAME result: $SCORE"
}

# ============================================================
# PHASE 1: Wait for all DTS generations to complete
# ============================================================
log "============================================"
log "DTS Pipeline Scheduler Started"
log "============================================"

# Wait for 0.6B DTS
log "Phase 1a: Waiting for 0.6B DTS generation..."
wait_for_file "$DATA/qwen3_06b_dts_selected.jsonl.meta.json" 3600

# Wait for 4B DTS
log "Phase 1b: Waiting for 4B DTS generation..."
wait_for_file "$DATA/qwen3_4b_dts_selected.jsonl.meta.json" 7200

# Wait for 8B DTS
log "Phase 1c: Waiting for 8B DTS generation..."
wait_for_file "$DATA/qwen3_8b_dts_selected.jsonl.meta.json" 10800

# Wait for 9B DTS
log "Phase 1d: Waiting for 9B DTS generation..."
wait_for_file "$DATA/qwen3_9b_dts_selected.jsonl.meta.json" 14400

log "All DTS generations complete!"

# ============================================================
# PHASE 2: Pack all DTS outputs (concat packing)
# ============================================================
log "Phase 2: Concat packing all DTS outputs..."

concat_pack "$DATA/qwen3_06b_dts_selected.jsonl" \
            "$DATA/qwen3_06b_dts_concat_packed.jsonl" \
            "$M06"

concat_pack "$DATA/qwen3_4b_dts_selected.jsonl" \
            "$DATA/qwen3_4b_dts_concat_packed.jsonl" \
            "$M4B"

concat_pack "$DATA/qwen3_8b_dts_selected.jsonl" \
            "$DATA/qwen3_8b_dts_concat_packed.jsonl" \
            "$M8B"

concat_pack "$DATA/qwen3_9b_dts_selected.jsonl" \
            "$DATA/qwen3_9b_dts_concat_packed.jsonl" \
            "$M9B" "--transformers-src $TFMSRC --trust-remote-code"

log "All packing complete!"

# ============================================================
# PHASE 3: Quantize + Eval (parallel on different GPUs)
# ============================================================
log "Phase 3: Quantize + Eval (parallel on GPUs 0/1/2/3)..."

# 0.6B on GPU 0
quant_eval_standard 0 "$M06" "$DATA/qwen3_06b_dts_concat_packed.jsonl" \
    "$RES/qwen3_06b_dts_concat" "qwen3_06b_dts" &
PID_06=$!

# 4B on GPU 1
quant_eval_standard 1 "$M4B" "$DATA/qwen3_4b_dts_concat_packed.jsonl" \
    "$RES/qwen3_4b_dts_concat" "qwen3_4b_dts" &
PID_4B=$!

# 8B on GPU 2 (needs batch_size 1)
quant_eval_standard 2 "$M8B" "$DATA/qwen3_8b_dts_concat_packed.jsonl" \
    "$RES/qwen3_8b_dts_concat" "qwen3_8b_dts" "--batch_size 1" &
PID_8B=$!

# 9B on GPU 3
quant_eval_9b 3 "$DATA/qwen3_9b_dts_concat_packed.jsonl" \
    "$RES/qwen3_5_9b_dts_concat" "qwen3_5_9b_dts" &
PID_9B=$!

log "Waiting for all quant+eval jobs..."
wait $PID_06 && log "0.6B DTS done" || log "0.6B DTS FAILED"
wait $PID_4B && log "4B DTS done" || log "4B DTS FAILED"
wait $PID_8B && log "8B DTS done" || log "8B DTS FAILED"
wait $PID_9B && log "9B DTS done" || log "9B DTS FAILED"

# ============================================================
# PHASE 4: Also run DTS with "direct" packing (no concat, direct selected texts)
# This tests if concat packing vs direct texts matters for DTS
# ============================================================
log "Phase 4: Quant+Eval DTS with direct packing (no concat)..."

# The selected.jsonl already has 128 texts each ≥512 tokens
# Pack them directly (like beam_v3 packed)
for VARIANT in 06b 4b 8b 9b; do
    SELECTED="$DATA/qwen3_${VARIANT}_dts_selected.jsonl"
    PACKED="$DATA/qwen3_${VARIANT}_dts_direct_packed.jsonl"
    if [ -f "$SELECTED" ]; then
        $PYBIN -c "
import json
with open('$SELECTED') as f, open('$PACKED', 'w') as out:
    for i, line in enumerate(f):
        d = json.loads(line)
        json.dump({'index': i, 'text': d['text']}, out, ensure_ascii=False)
        out.write('\n')
    print(f'Direct packed {i+1} entries')
"
    fi
done

# 0.6B direct on GPU 0
quant_eval_standard 0 "$M06" "$DATA/qwen3_06b_dts_direct_packed.jsonl" \
    "$RES/qwen3_06b_dts_direct" "qwen3_06b_dts_direct" &
PID_06D=$!

# 4B direct on GPU 1
quant_eval_standard 1 "$M4B" "$DATA/qwen3_4b_dts_direct_packed.jsonl" \
    "$RES/qwen3_4b_dts_direct" "qwen3_4b_dts_direct" &
PID_4BD=$!

# 8B direct on GPU 2
quant_eval_standard 2 "$M8B" "$DATA/qwen3_8b_dts_direct_packed.jsonl" \
    "$RES/qwen3_8b_dts_direct" "qwen3_8b_dts_direct" "--batch_size 1" &
PID_8BD=$!

# 9B direct on GPU 3
quant_eval_9b 3 "$DATA/qwen3_9b_dts_direct_packed.jsonl" \
    "$RES/qwen3_5_9b_dts_direct" "qwen3_5_9b_dts_direct" &
PID_9BD=$!

log "Waiting for direct packing quant+eval..."
wait $PID_06D && log "0.6B DTS-direct done" || log "0.6B DTS-direct FAILED"
wait $PID_4BD && log "4B DTS-direct done" || log "4B DTS-direct FAILED"
wait $PID_8BD && log "8B DTS-direct done" || log "8B DTS-direct FAILED"
wait $PID_9BD && log "9B DTS-direct done" || log "9B DTS-direct FAILED"

# ============================================================
# PHASE 5: Print summary
# ============================================================
log "============================================"
log "ALL EXPERIMENTS COMPLETE — SUMMARY"
log "============================================"

for DIR in qwen3_06b_dts_concat qwen3_4b_dts_concat qwen3_8b_dts_concat qwen3_5_9b_dts_concat \
           qwen3_06b_dts_direct qwen3_4b_dts_direct qwen3_8b_dts_direct qwen3_5_9b_dts_direct; do
    EVAL_FILE="$RES/$DIR/eval.json"
    if [ -f "$EVAL_FILE" ]; then
        SCORE=$(python3 -c "import json; d=json.load(open('$EVAL_FILE')); print(f'{d[\"average_score\"]*100:.2f}%')" 2>/dev/null || echo "???")
        log "  $DIR: $SCORE"
    else
        log "  $DIR: NO RESULT"
    fi
done

log "Pipeline complete!"
