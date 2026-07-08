#!/bin/bash
PYBIN=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
RDIR=/data01/home/chenzx/project/auto-round/research/research-20260410
EVAL_SDIR=/data01/home/chenzx/project/auto-round/research/research-20260406/scripts
SUITE=/data01/home/chenzx/project/auto-round/research/research-20260403/data/benchmark_suite
RES=$RDIR/results

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

eval_model() {
    local GPU="$1"
    local MODEL_PATH="$2"
    local OUT_FILE="$3"
    local NAME="$4"
    log "Evaluating $NAME on GPU $GPU (model: $MODEL_PATH)"
    CUDA_VISIBLE_DEVICES=$GPU $PYBIN $EVAL_SDIR/evaluate_benchmark_suite.py \
        --suite-dir "$SUITE" \
        --model-spec "$NAME|hf|$MODEL_PATH" \
        --out-file "$OUT_FILE" \
        --device cuda:0
    log "Done: $NAME"
}

# Batch 1: DTS concat (0.6B/GPU0, 4B/GPU1, 8B/GPU2) - 3 parallel
eval_model 0 "$RES/qwen3_06b_dts_concat/autoround/Qwen3-0.6B-w4g128" "$RES/qwen3_06b_dts_concat/eval.json" "qwen3_06b_dts" &
eval_model 1 "$RES/qwen3_4b_dts_concat/autoround/Qwen3-4B-Instruct-2507-w4g128" "$RES/qwen3_4b_dts_concat/eval.json" "qwen3_4b_dts" &
eval_model 2 "$RES/qwen3_8b_dts_concat/autoround/Qwen3-8B-w4g128" "$RES/qwen3_8b_dts_concat/eval.json" "qwen3_8b_dts" &
wait
log "Batch 1 done (DTS concat)"

# Batch 2: DTS direct (0.6B/GPU0, 4B/GPU1, 8B/GPU2) - 3 parallel
eval_model 0 "$RES/qwen3_06b_dts_direct/autoround/Qwen3-0.6B-w4g128" "$RES/qwen3_06b_dts_direct/eval.json" "qwen3_06b_dts_direct" &
eval_model 1 "$RES/qwen3_4b_dts_direct/autoround/Qwen3-4B-Instruct-2507-w4g128" "$RES/qwen3_4b_dts_direct/eval.json" "qwen3_4b_dts_direct" &
eval_model 2 "$RES/qwen3_8b_dts_direct/autoround/Qwen3-8B-w4g128" "$RES/qwen3_8b_dts_direct/eval.json" "qwen3_8b_dts_direct" &
wait
log "Batch 2 done (DTS direct)"

# Batch 3: DTS warm concat (0.6B/GPU0, 4B/GPU1, 8B/GPU2) - 3 parallel
eval_model 0 "$RES/qwen3_06b_dts_warm_concat/autoround/Qwen3-0.6B-w4g128" "$RES/qwen3_06b_dts_warm_concat/eval.json" "qwen3_06b_dts_warm" &
eval_model 1 "$RES/qwen3_4b_dts_warm_concat/autoround/Qwen3-4B-Instruct-2507-w4g128" "$RES/qwen3_4b_dts_warm_concat/eval.json" "qwen3_4b_dts_warm" &
eval_model 2 "$RES/qwen3_8b_dts_warm_concat/autoround/Qwen3-8B-w4g128" "$RES/qwen3_8b_dts_warm_concat/eval.json" "qwen3_8b_dts_warm" &
wait
log "Batch 3 done (DTS warm)"

log "ALL EVALS COMPLETE"
