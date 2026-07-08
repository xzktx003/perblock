#!/usr/bin/env bash
# Run one calib checkpoint seven-task eval. Usage:
#   run_calib_eval_one.sh <gpu> <suffix> <variant> <eval_key>
set -euo pipefail

GPU="${1:?gpu}"
SUFFIX="${2:?suffix}"
VARIANT="${3:?variant}"
KEY="${4:?eval_key}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
export CUDA_VISIBLE_DEVICES="$GPU"
trap '' HUP

# shellcheck source=lib_model.sh
source "$ROOT/scripts/lib_model.sh"
# shellcheck source=eval_tasks.sh
source "$ROOT/scripts/eval_tasks.sh"
resolve_model qwen3_8b

LOG="$ROOT/logs/calib_eval_one_${SUFFIX}_${VARIANT}_gpu${GPU}.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

PREP_DIR="$BIT4_DIR/eval_prep"
mkdir -p "$PREP_DIR"
FP_TRIM="$PREP_DIR/fp_eval_${EVAL_TASKS//,/_}.json"
[[ -f "$FP_TRIM" ]] || "$PY" "$ROOT/scripts/trim_eval_tasks.py" --tasks "$EVAL_TASKS" \
  --in-file "$FP_EVAL_SRC" --out-file "$FP_TRIM"

mp="$BIT4_DIR/models_calib_${SUFFIX}/${VARIANT}"
partial="$BIT4_DIR/eval.partial.${KEY}.json"
logf="$ROOT/logs/full_eval_${MODEL_ID}_${SUFFIX}_${VARIANT}_gpu${GPU}.log"

[[ -f "$mp/config.json" ]] || { log "skip $KEY (no ckpt)"; exit 0; }

if [[ -f "$partial" ]]; then
  if "$PY" - <<PY
import json, sys
from pathlib import Path
tasks = "${EVAL_TASKS}".split(",")
d = json.loads(Path("$partial").read_text())
tm = d.get("results", {}).get("$KEY", {}).get("task_metrics", {})
sys.exit(0 if all(t in tm for t in tasks) else 1)
PY
  then
    log "skip $KEY (7/7)"
    exit 0
  fi
fi

log "eval $KEY gpu=$GPU -> $mp"
"$PY" "$EVAL_SCRIPT" --out-file "$partial" --reuse-fp-results-file "$FP_TRIM" \
  --tasks "$EVAL_TASKS" --device cuda:0 --dtype bfloat16 \
  --batch-size "${BATCH_SIZE:-16}" --max-batch-size "${MAX_BATCH_SIZE:-32}" \
  --trust-remote-code --transformers-src "$TRANSFORMERS_SRC" --task-by-task \
  --model-spec "${KEY}=${mp}" >> "$logf" 2>&1
log "done $KEY"
