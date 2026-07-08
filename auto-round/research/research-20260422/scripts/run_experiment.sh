#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$EXPERIMENT_ROOT/../.." && pwd)"
PYTHON="${PYTHON:-/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python}"
BASE_MODEL="${BASE_MODEL:-/data01/datasets/Qwen3-8B}"
GPU_ID="${GPU_ID:-5}"
REQUESTED_TUNING_MODE="${TUNING_MODE:-auto}"
RESOLVED_TUNING_MODE="$REQUESTED_TUNING_MODE"

DATA_DIR="$EXPERIMENT_ROOT/data"
RESULTS_DIR="$EXPERIMENT_ROOT/results"
FIGURES_DIR="$EXPERIMENT_ROOT/figures"
LOG_DIR="$EXPERIMENT_ROOT/logs"

mkdir -p "$DATA_DIR" "$RESULTS_DIR" "$FIGURES_DIR" "$LOG_DIR"

timestamp() {
    date "+%Y-%m-%d %H:%M:%S"
}

log() {
    printf '[%s] %s\n' "$(timestamp)" "$*"
}

wait_for_pid() {
    local name="$1"
    local pid="$2"
    local logfile="$3"
    if wait "$pid"; then
        log "DONE $name"
    else
        log "FAILED $name"
        tail -n 120 "$logfile" || true
        exit 1
    fi
}

dataset_path_from_manifest() {
    local dataset_name="$1"
    "$PYTHON" - "$DATA_DIR/dataset_manifest.json" "$dataset_name" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(manifest["datasets"][sys.argv[2]]["local_path"])
PY
}

probe_tuning_mode() {
    local dataset_path="$1"
    local probe_dir="$RESULTS_DIR/_probe_mode"
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$SCRIPT_DIR/run_lora_stable_finetune.py" \
        --base-model "$BASE_MODEL" \
        --dataset-name wikitext2_probe \
        --dataset-path "$dataset_path" \
        --output-dir "$probe_dir" \
        --device cuda:0 \
        --dtype bfloat16 \
        --max-samples 128 \
        --max-length 512 \
        --micro-batch-size 1 \
        --grad-accum-steps 8 \
        --learning-rate 1e-4 \
        --warmup-steps 10 \
        --max-steps 120 \
        --min-steps 60 \
        --stability-window 12 \
        --stability-check-interval 4 \
        --stability-patience 3 \
        --stability-tolerance 0.01 \
        --gradient-checkpointing \
        --tuning-mode auto \
        --probe-only
    "$PYTHON" - "$probe_dir/probe_summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(summary["resolved_tuning_mode"])
PY
}

run_train() {
    local dataset_name="$1"
    local dataset_path="$2"
    local run_dir="$RESULTS_DIR/$dataset_name"
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$SCRIPT_DIR/run_lora_stable_finetune.py" \
        --base-model "$BASE_MODEL" \
        --dataset-name "$dataset_name" \
        --dataset-path "$dataset_path" \
        --output-dir "$run_dir" \
        --device cuda:0 \
        --dtype bfloat16 \
        --max-samples 128 \
        --max-length 512 \
        --micro-batch-size 1 \
        --grad-accum-steps 8 \
        --learning-rate 1e-4 \
        --warmup-steps 10 \
        --max-steps 120 \
        --min-steps 60 \
        --stability-window 12 \
        --stability-check-interval 4 \
        --stability-patience 3 \
        --stability-tolerance 0.01 \
        --gradient-checkpointing \
        --tuning-mode "$RESOLVED_TUNING_MODE"
}

log "STEP 1/7 copy datasets into the local experiment folder"
"$PYTHON" "$SCRIPT_DIR/prepare_datasets.py" --overwrite > "$LOG_DIR/prepare_datasets.log" 2>&1

DATASET_MANIFEST="$DATA_DIR/dataset_manifest.json"
WIKITEXT2_PATH="$(dataset_path_from_manifest wikitext2)"
GSM8K_LOW_PATH="$(dataset_path_from_manifest gsm8k_low)"
GSM8K_MID_PATH="$(dataset_path_from_manifest gsm8k_mid)"
GSM8K_HIGH_PATH="$(dataset_path_from_manifest gsm8k_high)"

if [[ "$REQUESTED_TUNING_MODE" == "auto" ]]; then
    log "STEP 2/7 probe whether full finetuning fits on GPU $GPU_ID"
    RESOLVED_TUNING_MODE="$(probe_tuning_mode "$WIKITEXT2_PATH" > "$LOG_DIR/probe_tuning_mode.log" 2>&1; tail -n 1 "$LOG_DIR/probe_tuning_mode.log")"
else
    log "STEP 2/7 use the requested tuning mode: $REQUESTED_TUNING_MODE"
fi
log "Resolved tuning mode: $RESOLVED_TUNING_MODE"

log "STEP 3/7 train wikitext2 on GPU $GPU_ID"
run_train wikitext2 "$WIKITEXT2_PATH" > "$LOG_DIR/train_wikitext2.log" 2>&1

log "STEP 4/7 train gsm8k_low on GPU $GPU_ID"
run_train gsm8k_low "$GSM8K_LOW_PATH" > "$LOG_DIR/train_gsm8k_low.log" 2>&1

log "STEP 5/7 train gsm8k_mid on GPU $GPU_ID"
run_train gsm8k_mid "$GSM8K_MID_PATH" > "$LOG_DIR/train_gsm8k_mid.log" 2>&1

log "STEP 6/7 train gsm8k_high on GPU $GPU_ID"
run_train gsm8k_high "$GSM8K_HIGH_PATH" > "$LOG_DIR/train_gsm8k_high.log" 2>&1

log "STEP 7/7 analyze stable layer gradients and write the report"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$SCRIPT_DIR/analyze_stable_layer_gradients.py" \
    --base-model "$BASE_MODEL" \
    --experiment-root "$EXPERIMENT_ROOT" \
    --device cuda:0 \
    --dtype bfloat16 \
    --max-samples 128 \
    --max-length 512 \
    > "$LOG_DIR/analyze_gradients.log" 2>&1

log "ALL DONE"