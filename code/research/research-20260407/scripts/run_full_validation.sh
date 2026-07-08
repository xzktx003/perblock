#!/bin/bash
# ============================================================================
# Full Validation: MMGDC / ACS gradient-based calibration vs existing data
# Re-runs through standard calib_dataset.py (mfix) pipeline for fair comparison
# ============================================================================
# Usage: nohup bash scripts/run_full_validation.sh > logs/full_validation.log 2>&1 &
# ============================================================================

set -euo pipefail

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
SCRIPT_DIR=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
QUANT=$SCRIPT_DIR/quantize_calib_dataset.py
EVAL=$SCRIPT_DIR/evaluate_benchmark_suite.py
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite

WORK=/data01/home/chenzx/project/auto-round/research/research-20260407
DATA=$WORK/data
RES=$WORK/results
LOG=$WORK/logs/val

mkdir -p "$LOG"

# Model paths
M06=/data01/home/chenzx/model/Qwen3-0.6B
M4B=/data01/home/chenzx/model/Qwen3-4B-Instruct-2507
M8B=/data01/home/chenzx/model/Qwen3-8B
M9B=/data01/home/chenzx/model/Qwen3.5-9B

# ============================================================================
# Helper: quantize + evaluate ONE experiment
# Args: GPU MODEL DATASET NAME ITERS SEED [extra_quant_args...]
# ============================================================================
one_exp() {
    local GPU=$1 MODEL=$2 DATASET=$3 NAME=$4 ITERS=${5:-200} SEED=${6:-42}
    shift 6 || true
    local EXTRA_ARGS="$*"
    
    local OUT="$RES/${NAME}/autoround"
    local EVAL_OUT="$RES/${NAME}/eval.json"
    
    if [ -f "$EVAL_OUT" ]; then
        echo "[SKIP] $NAME (done)"
        return 0
    fi
    
    echo "[$(date +%H:%M)] QUANT $NAME gpu=$GPU iters=$ITERS seed=$SEED"
    cd "$SCRIPT_DIR"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON "$QUANT" \
        --model "$MODEL" --dataset "$DATASET" --output-dir "$OUT" \
        --iters "$ITERS" --seed "$SEED" --concat --trust-remote-code \
        $EXTRA_ARGS \
        > "$LOG/${NAME}_q.log" 2>&1
    
    echo "[$(date +%H:%M)] EVAL  $NAME gpu=$GPU"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON "$EVAL" \
        --suite-dir "$SUITE" \
        --model-spec "${NAME}|hf|${OUT}" \
        --out-file "$EVAL_OUT" \
        --trust-remote-code \
        $EXTRA_ARGS \
        > "$LOG/${NAME}_e.log" 2>&1
    
    local SC
    SC=$($PYTHON -c "import json;d=json.load(open('$EVAL_OUT'));print(f'{list(d[\"results\"].values())[0][\"overall_mean\"]:.4f}')" 2>/dev/null || echo "ERR")
    echo "[$(date +%H:%M)] DONE  $NAME = $SC"
}

# ============================================================================
# GPU pipelines — each serialized on one GPU, all GPUs run in parallel
# ============================================================================

# GPU 1: Qwen3-0.6B (all 3 gradient methods + iters=300 variants)
gpu1() {
    one_exp 1 "$M06" "$DATA/qwen3_06b_mmgdc_128x512.jsonl" "06b_mmgdc_mfix" 200 42
    one_exp 1 "$M06" "$DATA/qwen3_06b_acs_128x512.jsonl"   "06b_acs_mfix"   200 42
    one_exp 1 "$M06" "$DATA/qwen3_06b_acs2_128x512.jsonl"  "06b_acs2_mfix"  200 42
    one_exp 1 "$M06" "$DATA/qwen3_06b_mmgdc_128x512.jsonl" "06b_mmgdc_i300" 300 42
    one_exp 1 "$M06" "$DATA/qwen3_06b_acs_128x512.jsonl"   "06b_acs_i300"   300 42
    echo "=== GPU1 done ==="
}

# GPU 2: Qwen3-4B (all 3 methods + seed/iters variants)
gpu2() {
    one_exp 2 "$M4B" "$DATA/qwen3_4b_mmgdc_128x512.jsonl"  "4b_mmgdc_mfix"  200 42
    one_exp 2 "$M4B" "$DATA/qwen3_4b_acs_128x512.jsonl"    "4b_acs_mfix"    200 42
    one_exp 2 "$M4B" "$DATA/qwen3_4b_acs2_128x512.jsonl"   "4b_acs2_mfix"   200 42
    one_exp 2 "$M4B" "$DATA/qwen3_4b_mmgdc_128x512.jsonl"  "4b_mmgdc_s0"    200 0
    one_exp 2 "$M4B" "$DATA/qwen3_4b_mmgdc_128x512.jsonl"  "4b_mmgdc_i300"  300 42
    echo "=== GPU2 done ==="
}

# GPU 3: Qwen3-8B (3 methods)
gpu3() {
    one_exp 3 "$M8B" "$DATA/qwen3_8b_mmgdc_128x512.jsonl"  "8b_mmgdc_mfix"  200 42
    one_exp 3 "$M8B" "$DATA/qwen3_8b_acs_128x512.jsonl"    "8b_acs_mfix"    200 42
    one_exp 3 "$M8B" "$DATA/qwen3_8b_acs2_128x512.jsonl"   "8b_acs2_mfix"   200 42
    echo "=== GPU3 done ==="
}

# GPU 5: Qwen3.5-9B (2 methods, no ACS2 data available)
gpu5() {
    one_exp 5 "$M9B" "$DATA/qwen3_5_9b_mmgdc_128x512.jsonl" "9b_mmgdc_mfix" 200 42
    one_exp 5 "$M9B" "$DATA/qwen3_5_9b_acs_128x512.jsonl"   "9b_acs_mfix"   200 42
    one_exp 5 "$M9B" "$DATA/qwen3_5_9b_mmgdc_128x512.jsonl" "9b_mmgdc_i300" 300 42
    echo "=== GPU5 done ==="
}

# GPU 6: 8B extended (iters=300 variants)
gpu6() {
    one_exp 6 "$M8B" "$DATA/qwen3_8b_mmgdc_128x512.jsonl"  "8b_mmgdc_i300"  300 42
    one_exp 6 "$M8B" "$DATA/qwen3_8b_acs_128x512.jsonl"    "8b_acs_i300"    300 42
    one_exp 6 "$M8B" "$DATA/qwen3_8b_acs2_128x512.jsonl"   "8b_acs2_i300"   300 42
    echo "=== GPU6 done ==="
}

# GPU 7: Extra seed variants
gpu7() {
    one_exp 7 "$M4B" "$DATA/qwen3_4b_acs_128x512.jsonl"    "4b_acs_s0"      200 0
    one_exp 7 "$M4B" "$DATA/qwen3_4b_acs2_128x512.jsonl"   "4b_acs2_s0"     200 0
    one_exp 7 "$M06" "$DATA/qwen3_06b_mmgdc_128x512.jsonl"  "06b_mmgdc_s0"  200 0
    one_exp 7 "$M06" "$DATA/qwen3_06b_acs_128x512.jsonl"    "06b_acs_s0"    200 0
    echo "=== GPU7 done ==="
}

# ============================================================================
echo "============================================"
echo "  MMGDC/ACS Validation Launch — $(date)"
echo "  GPUs: 1,2,3,5,6,7 | Experiments: ~26"
echo "============================================"

gpu1 & P1=$!
gpu2 & P2=$!
gpu3 & P3=$!
gpu5 & P5=$!
gpu6 & P6=$!
gpu7 & P7=$!

echo "PIDs: $P1 $P2 $P3 $P5 $P6 $P7"
echo "Monitor: tail -f $LOG/*.log"
echo ""

wait $P1 $P2 $P3 $P5 $P6 $P7

# ============================================================================
# Summary table
# ============================================================================
echo ""
echo "============================================"
echo "  All experiments complete — $(date)"
echo "============================================"

export RES
$PYTHON - << 'PYEOF'
import json, os, glob

baselines = {
    "06b": 0.3546,
    "4b":  0.6097,
    "8b":  0.6512,
    "9b":  0.6691,
}

base = os.environ.get("RES", "results")
rows = []
for p in sorted(glob.glob(f"{base}/*/eval.json")):
    name = p.split("/")[-2]
    try:
        d = json.load(open(p))
        avg = list(d["results"].values())[0]["overall_mean"]
        rows.append((name, avg))
    except: pass

for prefix, bl in baselines.items():
    print(f"\n{'='*60}")
    print(f"  {prefix} — baseline = {bl:.4f}")
    print(f"{'='*60}")
    mine = [(n, s) for n, s in rows if n.startswith(prefix + "_")]
    mine.sort(key=lambda x: -x[1])
    for name, score in mine:
        tag = name.replace(prefix + "_", "")
        delta = score - bl
        mark = "★" if delta > 0 else " "
        print(f"  {mark} {tag:30s} {score:.4f}  ({delta:+.4f})")
PYEOF
