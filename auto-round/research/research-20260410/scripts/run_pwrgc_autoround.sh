#!/bin/bash
set -euo pipefail

PYTHON=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
ROOT=/data01/home/chenzx/project/auto-round/research/research-20260410
PREV=/data01/home/chenzx/project/auto-round/research/research-20260407/data
LEGACY06=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
BUILD=$ROOT/scripts/build_pwrgc_set.py
PACK=$ROOT/scripts/pack_selected_set.py
QUANT=$LEGACY06/quantize_calib_dataset.py
EVAL=$LEGACY06/evaluate_benchmark_suite.py
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite
TFMSRC=/data01/home/chenzx/project/auto-round/research/research-20260406/third_party/transformers_main

LOG=$ROOT/logs
DATA=$ROOT/data
RES=$ROOT/results
mkdir -p "$LOG" "$DATA" "$RES"

M06=/data01/home/chenzx/model/Qwen3-0.6B
M4B=/data01/home/chenzx/model/Qwen3-4B-Instruct-2507
M8B=/data01/home/chenzx/model/Qwen3-8B
M9B=/data01/home/chenzx/model/Qwen3.5-9B

build_pack_quant_eval() {
    local GPU=$1
    local MODEL=$2
    local CACHE=$3
    local NAME=$4
    shift 4 || true
    local EXTRA_ARGS=("$@")

    local SEL=$DATA/${NAME}_selected.jsonl
    local PACKED=$DATA/${NAME}_packed_128x512.jsonl
    local OUT=$RES/${NAME}/autoround
    local EVAL_OUT=$RES/${NAME}/eval.json

    mkdir -p "$RES/${NAME}"

    if [[ ! -f "$SEL.meta.json" ]]; then
        echo "[$(date +%H:%M)] BUILD $NAME gpu=$GPU"
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" "$BUILD" \
            --model "$MODEL" \
            --candidate-cache "$CACHE" \
            --out-file "$SEL" \
            --select-size 128 \
            --max-length 512 \
            --projection-dim 4 \
            --position-bins 16 \
            --group-size 128 \
            --bits 4 \
            --prior 1.0 \
            --layer-weight 1.0 \
            --response-weight 1.35 \
            --position-weight 0.75 \
            --scalar-weight 0.35 \
            --device cuda:0 \
            --dtype bfloat16 \
            --trust-remote-code \
            "${EXTRA_ARGS[@]}" \
            > "$LOG/${NAME}_build.log" 2>&1
    else
        echo "[$(date +%H:%M)] SKIP  $NAME build"
    fi

    if [[ ! -f "$PACKED" ]]; then
        echo "[$(date +%H:%M)] PACK  $NAME"
        "$PYTHON" "$PACK" \
            --model "$MODEL" \
            --selected-file "$SEL" \
            --out-file "$PACKED" \
            --nwindows 128 \
            --seqlen 512 \
            --sort-by quality_score \
            --trust-remote-code \
            "${EXTRA_ARGS[@]}" \
            > "$LOG/${NAME}_pack.log" 2>&1
    else
        echo "[$(date +%H:%M)] SKIP  $NAME pack"
    fi

    if [[ ! -f "$EVAL_OUT" ]]; then
        echo "[$(date +%H:%M)] QUANT $NAME gpu=$GPU"
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" "$QUANT" \
            --model "$MODEL" \
            --dataset "$PACKED" \
            --output-dir "$OUT" \
            --iters 200 \
            --seed 42 \
            --trust-remote-code \
            "${EXTRA_ARGS[@]}" \
            > "$LOG/${NAME}_q.log" 2>&1

        echo "[$(date +%H:%M)] EVAL  $NAME gpu=$GPU"
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" "$EVAL" \
            --suite-dir "$SUITE" \
            --model-spec "${NAME}|hf|${OUT}" \
            --out-file "$EVAL_OUT" \
            --trust-remote-code \
            "${EXTRA_ARGS[@]}" \
            > "$LOG/${NAME}_e.log" 2>&1
    else
        echo "[$(date +%H:%M)] SKIP  $NAME eval"
    fi

    local SCORE
    SCORE=$(
        "$PYTHON" - <<PYEOF
import json
path = "$EVAL_OUT"
data = json.load(open(path, "r", encoding="utf-8"))
print(f"{list(data['results'].values())[0]['overall_mean']:.4f}")
PYEOF
    )
    echo "[$(date +%H:%M)] DONE  $NAME = $SCORE"
}

echo "============================================"
echo "  PWRGC AutoRound Launch — $(date)"
echo "============================================"

build_pack_quant_eval 4 "$M06" "$PREV/qwen3_06b_mmgdc_scored.jsonl" "qwen3_06b_pwrgc" &
P1=$!
build_pack_quant_eval 5 "$M4B" "$PREV/qwen3_4b_mmgdc_scored.jsonl" "qwen3_4b_pwrgc" &
P2=$!
build_pack_quant_eval 6 "$M8B" "$PREV/qwen3_8b_mmgdc_scored.jsonl" "qwen3_8b_pwrgc" &
P3=$!
build_pack_quant_eval 7 "$M9B" "$PREV/qwen3_5_9b_mmgdc_scored.jsonl" "qwen3_5_9b_pwrgc" --transformers-src "$TFMSRC" &
P4=$!

echo "PIDs: $P1 $P2 $P3 $P4"
wait $P1 $P2 $P3 $P4

echo "============================================"
echo "  PWRGC AutoRound Complete — $(date)"
echo "============================================"