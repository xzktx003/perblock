#!/usr/bin/env bash
# Run multiple W4 eval jobs on one GPU (separate processes, partial JSON, then merge).
# Leaves RESERVE_GIB VRAM headroom (default 15) for long-context spikes.
#
# Usage: bash run_eval_parallel_gpu.sh [gpu_id] [model_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU=${1:-0}
MODEL_ID=${2:-qwen3_8b}

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

EVAL="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANS="$WORKSPACE_ROOT/research/research-20260406/third_party/transformers_main"
RES="$ROOT/results/$MODEL_ID"
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,winogrande,hellaswag,piqa,mathqa"
OUT="$RES/bit4/eval.json"
EXP2_EVAL="$WORKSPACE_ROOT/research/research_0528/exp2_rkl_loss/results/$MODEL_ID/bit4/eval.json"
LOG_DIR="$ROOT/logs/${MODEL_ID}_eval_parallel"

# 80GB card default; override if needed: TOTAL_VRAM_MIB=97871
TOTAL_VRAM_MIB=${TOTAL_VRAM_MIB:-81920}
RESERVE_MIB=${RESERVE_MIB:-15360}
EST_JOB_MIB=${EST_JOB_MIB:-20000}
BATCH_SIZE=${BATCH_SIZE:-3}
MAX_BATCH_SIZE=${MAX_BATCH_SIZE:-6}

AVAIL=$((TOTAL_VRAM_MIB - RESERVE_MIB))
MAX_PARALLEL=${MAX_PARALLEL:-$(( AVAIL / EST_JOB_MIB ))}
if [ "$MAX_PARALLEL" -lt 1 ]; then MAX_PARALLEL=1; fi
if [ "$MAX_PARALLEL" -gt 3 ]; then MAX_PARALLEL=3; fi

mkdir -p "$LOG_DIR"
"$PY" "$ROOT/scripts/import_baseline_scores.py" "$MODEL_ID"

# Ordered specs; skip models with 10/10 tasks in main eval.json
SPECS=(
  "w4_mse_chrkl=$RES/bit4/models/mse_chrkl"
  "w4_mse_rca=$RES/bit4/models/mse_rca"
  "w4_chrkl=$RES/bit4/models/chrkl"
  "w4_trunc_rkl=$RES/bit4/models/trunc_rkl"
)

pending_specs=()
for spec in "${SPECS[@]}"; do
  name="${spec%%=*}"
  path="${spec#*=}"
  [ -f "$path/config.json" ] || { echo "skip missing $path"; continue; }
  if [ -f "$OUT" ] && "$PY" -c "
import json, sys
from pathlib import Path
out, name, tasks = Path(sys.argv[1]), sys.argv[2], [t.strip() for t in sys.argv[3].split(',')]
d = json.loads(out.read_text())
tm = d.get('results', {}).get(name, {}).get('task_metrics', {})
sys.exit(0 if len(tm) >= len(tasks) else 1)
" "$OUT" "$name" "$TASKS" 2>/dev/null; then
    echo "[$(date '+%H:%M:%S')] skip complete $name"
    continue
  fi
  pending_specs+=("$spec")
done

if [ "${#pending_specs[@]}" -eq 0 ]; then
  echo "all models complete"
  "$PY" "$ROOT/scripts/build_report.py"
  exit 0
fi

echo "[$(date '+%H:%M:%S')] GPU${GPU} parallel eval: ${#pending_specs[@]} models, MAX_PARALLEL=${MAX_PARALLEL}, reserve=${RESERVE_MIB}MiB, batch=${BATCH_SIZE}"

run_one() {
  local spec=$1
  local name="${spec%%=*}"
  local partial="$RES/bit4/eval.partial.${name}.json"
  local log="$LOG_DIR/${name}.log"
  echo "[$(date '+%H:%M:%S')] start $name -> $log"
  "$PY" "$EVAL" \
    --out-file "$partial" \
    --reuse-fp-results-file "$RES/fp_eval.json" \
    --reuse-results-file "$OUT" \
    --reuse-results-file "$EXP2_EVAL" \
    --tasks "$TASKS" \
    --device cuda:0 --dtype bfloat16 \
    --batch-size "$BATCH_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
    --trust-remote-code --transformers-src "$TRANS" \
    --task-by-task \
    --model-spec "$spec" \
    >"$log" 2>&1
  echo "[$(date '+%H:%M:%S')] done $name"
}

active=0
for spec in "${pending_specs[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
    sleep 30
  done
  run_one "$spec" &
  active=$((active + 1))
done

wait || true
"$PY" "$ROOT/scripts/merge_eval_partials.py" "$MODEL_ID"
"$PY" "$ROOT/scripts/build_report.py"
echo "[$(date '+%H:%M:%S')] parallel eval finished"
