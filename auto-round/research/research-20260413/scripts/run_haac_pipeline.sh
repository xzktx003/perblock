#!/bin/bash
# ============================================================
# HAAC Full Pipeline: Generate → Score → Select → Quantize → Evaluate
# For all 4 model scales (0.6B, 4B, 8B, 9B)
#
# Run: nohup bash run_haac_pipeline.sh > ../logs/haac_pipeline.log 2>&1 &
# ============================================================

PYBIN=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
RDIR=/data01/home/chenzx/project/auto-round/research/research-20260413
SDIR=$RDIR/scripts
EVAL_SDIR=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
QUANT=$EVAL_SDIR/quantize_calib_dataset.py
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite
TFMSRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main

# External calibration datasets (preprocessed)
EXT_CALIB=/data01/home/chenzx/project/auto-round/research/research-20260406/data/processed_calib

# Self-generated pools from previous experiments (reuse where possible)
PREV_DATA_06=/data01/home/chenzx/project/auto-round/research/research-20260406/data/qwen3_06b
PREV_DATA_4B=/data01/home/chenzx/project/auto-round/research/research-20260406/data/qwen3_4b
PREV_DATA_8B=/data01/home/chenzx/project/auto-round/research/research-20260406/data/qwen3_8b
PREV_DATA_9B=/data01/home/chenzx/project/auto-round/research/research-20260406/data/qwen3_5_9b

# Models
M06=/data01/home/chenzx/model/Qwen3-0.6B
M4B=/data01/home/chenzx/model/Qwen3-4B-Instruct-2507
M8B=/data01/home/chenzx/model/Qwen3-8B
M9B=/data01/home/chenzx/model/Qwen3.5-9B

DATA=$RDIR/data
RES=$RDIR/results
LOGS=$RDIR/logs
mkdir -p "$DATA" "$RES" "$LOGS"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

extract_eval_score() {
    local EVAL_JSON="$1"
    python3 -c "import json; d=json.load(open('$EVAL_JSON')); print(f'{next(iter(d.get(\"results\", {}).values())).get(\"overall_mean\", d.get(\"average_score\", 0.0))*100:.2f}%')" 2>/dev/null || echo "???"
}

resolve_quantized_model_dir() {
    local ROOT_DIR="$1"
    local FOUND=$(find "$ROOT_DIR" -mindepth 1 -maxdepth 2 -type f -name config.json -printf '%h\n' | head -n 1)
    if [ -n "$FOUND" ]; then
        printf '%s\n' "$FOUND"
    else
        printf '%s\n' "$ROOT_DIR"
    fi
}

# ============================================================
# concat_pack: pack selected texts into fixed-length windows
# ============================================================
concat_pack() {
    local SELECTED_JSONL="$1"
    local OUTPUT_JSONL="$2"
    local MODEL_PATH="$3"
    local EXTRA_ARGS="${4:-}"
    local TARGET_WINDOWS="${5:-128}"

    log "  Concat packing: $SELECTED_JSONL -> $OUTPUT_JSONL"
    $PYBIN -c "
import json, random, sys
sys.path.insert(0, '$EVAL_SDIR')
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
random.seed(42); random.shuffle(texts)
seqlen = 512; margin = 10
all_ids = []
for t in texts:
    ids = tok(t, truncation=False, add_special_tokens=False)['input_ids']
    all_ids.extend(ids)
target = max(int('$TARGET_WINDOWS'), 1)
candidate_starts = list(range(0, max(len(all_ids) - seqlen + 1, 1), seqlen + margin))
if len(candidate_starts) < target:
    candidate_starts.extend(range(seqlen // 2, max(len(all_ids) - seqlen + 1, 1), seqlen))
if len(candidate_starts) < target:
    candidate_starts.extend(range(0, max(len(all_ids) - seqlen + 1, 1), seqlen))
if all_ids and len(all_ids) >= seqlen and (len(all_ids) - seqlen) not in candidate_starts:
    candidate_starts.append(len(all_ids) - seqlen)
seen = set()
windows = []
for start in candidate_starts:
    start = max(0, min(start, max(len(all_ids) - seqlen, 0)))
    chunk = all_ids[start:start + seqlen + margin]
    text = tok.decode(chunk, skip_special_tokens=True)
    check = tok(text, truncation=True, max_length=seqlen)['input_ids']
    if len(check) >= seqlen and text not in seen:
        seen.add(text)
        windows.append(text)
    if len(windows) >= target:
        break
with open('$OUTPUT_JSONL', 'w') as f:
    for i, w in enumerate(windows[:target]):
        json.dump({'index': i, 'text': w}, f, ensure_ascii=False); f.write('\n')
print(f'Packed {min(len(windows), target)} windows from {len(texts)} texts ({len(all_ids)} tokens); target={target}')
"
}

# ============================================================
# quant_eval: quantize + evaluate
# ============================================================
quant_eval_standard() {
    local GPU="$1"; local MODEL="$2"; local DATASET="$3"
    local OUT_DIR="$4"; local NAME="$5"; local EXTRA="${6:-}"
    local NSAMPLES=$(wc -l < "$DATASET")
    if [ "$NSAMPLES" -le 0 ]; then
        log "  ERROR: dataset $DATASET has no valid rows"
        return 1
    fi

    log "Quantizing $NAME on GPU $GPU..."
    mkdir -p "$OUT_DIR"
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN -m auto_round \
        --model "$MODEL" --dataset "$DATASET" \
        --bits 4 --group_size 128 --iters 200 --nsamples "$NSAMPLES" --seqlen 512 \
        --format auto_round --output_dir "$OUT_DIR/autoround" \
        --device cuda:0 $EXTRA

    local MODEL_DIR=$(resolve_quantized_model_dir "$OUT_DIR/autoround")

    log "Evaluating $NAME on GPU $GPU..."
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" \
        --model-spec "$NAME|hf|$MODEL_DIR" \
        --out-file "$OUT_DIR/eval.json" \
        --device cuda:0

    local SCORE=$(extract_eval_score "$OUT_DIR/eval.json")
    log "  $NAME result: $SCORE"
}

quant_eval_9b() {
    local GPU="$1"; local DATASET="$2"; local OUT_DIR="$3"; local NAME="$4"
    local NSAMPLES=$(wc -l < "$DATASET")
    if [ "$NSAMPLES" -le 0 ]; then
        log "  ERROR: dataset $DATASET has no valid rows"
        return 1
    fi

    log "Quantizing $NAME (9B) on GPU $GPU..."
    mkdir -p "$OUT_DIR"
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN "$QUANT" \
        --model "$M9B" --dataset "$DATASET" \
        --output-dir "$OUT_DIR/autoround" \
        --nsamples "$NSAMPLES" \
        --transformers-src "$TFMSRC" --trust-remote-code

    local MODEL_DIR=$(resolve_quantized_model_dir "$OUT_DIR/autoround")

    log "Evaluating $NAME (9B) on GPU $GPU..."
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" \
        --model-spec "$NAME|hf|$MODEL_DIR" \
        --out-file "$OUT_DIR/eval.json" \
        --device cuda:0 --transformers-src "$TFMSRC" --trust-remote-code

    local SCORE=$(extract_eval_score "$OUT_DIR/eval.json")
    log "  $NAME result: $SCORE"
}

# ============================================================
# PHASE 0: Prepare candidate pools (multi-source)
# For each model, merge selfgen + external into unified cache
# ============================================================
log "============================================"
log "HAAC Pipeline Started"
log "============================================"

prepare_pool() {
    local MODEL_TAG="$1"
    local SELFGEN_POOL="$2"
    local OUTPUT_CACHE="$3"

    if [ -f "$OUTPUT_CACHE" ]; then
        log "  Pool already exists: $OUTPUT_CACHE"
        return
    fi

    # If no selfgen pool, generate one
    if [ ! -f "$SELFGEN_POOL" ]; then
        log "  No selfgen pool found, will use external data only"
        # Create a minimal cache from external data
        $PYBIN -c "
import json
from pathlib import Path
out = []
cid = 0
ext = Path('$EXT_CALIB')
for name in ['wikitext2', 'gpqa', 'gsm8k', 'humaneval', 'mmlu']:
    for suf in [f'{name}_128x512.jsonl', f'{name}.jsonl']:
        p = ext / suf
        if p.exists():
            with p.open() as f:
                for line in f:
                    d = json.loads(line)
                    t = d.get('text','').strip()
                    if t:
                        out.append({'candidate_id': cid, 'text': t, 'source': name})
                        cid += 1
            break
Path('$OUTPUT_CACHE').parent.mkdir(parents=True, exist_ok=True)
with open('$OUTPUT_CACHE', 'w') as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'Created external-only pool with {len(out)} candidates')
"
        return
    fi

    $PYBIN $SDIR/prepare_multi_source_pool.py \
        --selfgen "$SELFGEN_POOL" \
        --external-dir "$EXT_CALIB" \
        --output "$OUTPUT_CACHE" \
        --max-external 256
}

log "Phase 0: Preparing candidate pools..."

# 0.6B: use existing selfgen pool
prepare_pool "qwen3_06b" \
    "$PREV_DATA_06/selfgen_gep_128x512.jsonl" \
    "$DATA/qwen3_06b_combined_pool.jsonl"

# 4B: check for existing pools
POOL_4B=""
for f in "$PREV_DATA_4B/selfgen_gep_128x512.jsonl" \
         "$PREV_DATA_4B/pool_a_192x512.jsonl"; do
    if [ -f "$f" ]; then POOL_4B="$f"; break; fi
done
prepare_pool "qwen3_4b" "$POOL_4B" "$DATA/qwen3_4b_combined_pool.jsonl"

# 8B
POOL_8B=""
for f in "$PREV_DATA_8B/selfgen_gep_128x512.jsonl" \
         "$PREV_DATA_8B/pool_a_192x512.jsonl"; do
    if [ -f "$f" ]; then POOL_8B="$f"; break; fi
done
prepare_pool "qwen3_8b" "$POOL_8B" "$DATA/qwen3_8b_combined_pool.jsonl"

# 9B
POOL_9B=""
for f in "$PREV_DATA_9B/selfgen_gep_128x512.jsonl" \
         "$PREV_DATA_9B/pool_a_192x512.jsonl"; do
    if [ -f "$f" ]; then POOL_9B="$f"; break; fi
done
prepare_pool "qwen3_5_9b" "$POOL_9B" "$DATA/qwen3_5_9b_combined_pool.jsonl"

log "Phase 0 complete."

# ============================================================
# PHASE 1: HAAC scoring + selection (GPU 0-3 parallel)
# Each takes ~5-40 min depending on model size and pool size
# ============================================================
log "Phase 1: HAAC scoring and selection..."

HAAC_COMMON=(
    --select-size 128
    --max-length 512
    --projection-dim 8
    --position-bins 16
    --group-size 128
    --bits 4
    --spectral-lambda 0.5
    --prior 0.01
    --seed 42
    --also-pwrgc
)

# 0.6B on GPU 0
log "  Starting 0.6B HAAC..."
CUDA_VISIBLE_DEVICES=0 $PYBIN $SDIR/build_haac_set.py \
    --model "$M06" \
    --candidate-cache "$DATA/qwen3_06b_combined_pool.jsonl" \
    --output-dir "$DATA/qwen3_06b_haac" \
    "${HAAC_COMMON[@]}" --dtype bfloat16 \
    > "$LOGS/haac_06b.log" 2>&1 &
PID_06=$!

# 4B on GPU 1
log "  Starting 4B HAAC..."
CUDA_VISIBLE_DEVICES=1 $PYBIN $SDIR/build_haac_set.py \
    --model "$M4B" \
    --candidate-cache "$DATA/qwen3_4b_combined_pool.jsonl" \
    --output-dir "$DATA/qwen3_4b_haac" \
    "${HAAC_COMMON[@]}" --dtype bfloat16 \
    > "$LOGS/haac_4b.log" 2>&1 &
PID_4B=$!

# 8B on GPU 2
log "  Starting 8B HAAC..."
CUDA_VISIBLE_DEVICES=2 $PYBIN $SDIR/build_haac_set.py \
    --model "$M8B" \
    --candidate-cache "$DATA/qwen3_8b_combined_pool.jsonl" \
    --output-dir "$DATA/qwen3_8b_haac" \
    "${HAAC_COMMON[@]}" --dtype bfloat16 \
    > "$LOGS/haac_8b.log" 2>&1 &
PID_8B=$!

# 9B on GPU 3
log "  Starting 9B HAAC..."
CUDA_VISIBLE_DEVICES=3 $PYBIN $SDIR/build_haac_set.py \
    --model "$M9B" \
    --candidate-cache "$DATA/qwen3_5_9b_combined_pool.jsonl" \
    --output-dir "$DATA/qwen3_5_9b_haac" \
    "${HAAC_COMMON[@]}" --dtype bfloat16 \
    --transformers-src "$TFMSRC" --trust-remote-code \
    > "$LOGS/haac_9b.log" 2>&1 &
PID_9B=$!

log "  Waiting for all HAAC scoring jobs..."
wait $PID_06 && log "  0.6B HAAC done" || log "  0.6B HAAC FAILED"
wait $PID_4B && log "  4B HAAC done" || log "  4B HAAC FAILED"
wait $PID_8B && log "  8B HAAC done" || log "  8B HAAC FAILED"
wait $PID_9B && log "  9B HAAC done" || log "  9B HAAC FAILED"

log "Phase 1 complete."

# ============================================================
# PHASE 2: Concat pack all selected sets
# ============================================================
log "Phase 2: Packing selected sets..."

for TAG in qwen3_06b qwen3_4b qwen3_8b qwen3_5_9b; do
    for METHOD in haac pwrgc; do
        SEL="$DATA/${TAG}_haac/${METHOD}_selected.jsonl"
        PACKED="$DATA/${TAG}_${METHOD}_packed.jsonl"
        if [ -f "$SEL" ]; then
            case "$TAG" in
                qwen3_06b) MODEL="$M06" ; EXTRA="" ;;
                qwen3_4b)  MODEL="$M4B" ; EXTRA="" ;;
                qwen3_8b)  MODEL="$M8B" ; EXTRA="" ;;
                qwen3_5_9b) MODEL="$M9B"; EXTRA="--transformers-src $TFMSRC --trust-remote-code" ;;
            esac
            concat_pack "$SEL" "$PACKED" "$MODEL" "$EXTRA"
        else
            log "  SKIP: $SEL not found"
        fi
    done
done

log "Phase 2 complete."

# ============================================================
# PHASE 3: Quantize + Evaluate (parallel on GPUs)
# Run HAAC and PWRGC variants for each model
# ============================================================
log "Phase 3: Quantize + Evaluate..."

# --- 0.6B ---
quant_eval_standard 0 "$M06" "$DATA/qwen3_06b_haac_packed.jsonl" \
    "$RES/qwen3_06b_haac" "qwen3_06b_haac" &
P1=$!
quant_eval_standard 1 "$M06" "$DATA/qwen3_06b_pwrgc_packed.jsonl" \
    "$RES/qwen3_06b_pwrgc" "qwen3_06b_pwrgc" &
P2=$!

wait $P1; wait $P2
log "  0.6B experiments done"

# --- 4B ---
quant_eval_standard 0 "$M4B" "$DATA/qwen3_4b_haac_packed.jsonl" \
    "$RES/qwen3_4b_haac" "qwen3_4b_haac" &
P1=$!
quant_eval_standard 1 "$M4B" "$DATA/qwen3_4b_pwrgc_packed.jsonl" \
    "$RES/qwen3_4b_pwrgc" "qwen3_4b_pwrgc" &
P2=$!

wait $P1; wait $P2
log "  4B experiments done"

# --- 8B ---
quant_eval_standard 0 "$M8B" "$DATA/qwen3_8b_haac_packed.jsonl" \
    "$RES/qwen3_8b_haac" "qwen3_8b_haac" "--batch_size 1" &
P1=$!
quant_eval_standard 1 "$M8B" "$DATA/qwen3_8b_pwrgc_packed.jsonl" \
    "$RES/qwen3_8b_pwrgc" "qwen3_8b_pwrgc" "--batch_size 1" &
P2=$!

wait $P1; wait $P2
log "  8B experiments done"

# --- 9B ---
quant_eval_9b 2 "$DATA/qwen3_5_9b_haac_packed.jsonl" \
    "$RES/qwen3_5_9b_haac" "qwen3_5_9b_haac" &
P1=$!
quant_eval_9b 3 "$DATA/qwen3_5_9b_pwrgc_packed.jsonl" \
    "$RES/qwen3_5_9b_pwrgc" "qwen3_5_9b_pwrgc" &
P2=$!

wait $P1; wait $P2
log "  9B experiments done"

log "Phase 3 complete."

# ============================================================
# PHASE 4: Collect all results
# ============================================================
log "Phase 4: Collecting results..."

$PYBIN $SDIR/collect_results.py \
    --results-dir "$RES" \
    --output "$RES/summary.json" \
    --baselines-dir /data01/home/chenzx/project/auto-round/research/research-20260410/results

log "============================================"
log "HAAC Pipeline Complete!"
log "Results: $RES/summary.json"
log "============================================"
