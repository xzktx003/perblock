#!/usr/bin/env bash
# Detached GPU0 downstream eval daemon — survives IDE/session close.
# Usage: nohup setsid bash scripts/run_eval_daemon_gpu0.sh >> logs/eval_daemon_nohup.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU=0
PIDFILE="$ROOT/logs/eval_daemon_gpu0.pid"
LOG="$ROOT/logs/eval_daemon_gpu0.log"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

VARIANTS=(
  abl_tail_a2_mse_last_band_fkl
  abl_mid_h3_huber
  loq_huber_last_band
)
TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

pending_for() {
  local name="$1"
  local key="w4_loq_${name}"
  local partial="$ROOT/results/qwen3_8b/bit4/eval.partial.${key}.json"
  "$PY" - <<PY
import json
from pathlib import Path
tasks = "$TASKS".split(",")
p = Path("$partial")
if not p.exists():
    print(7)
    raise SystemExit
d = json.loads(p.read_text())
tm = d.get("results", {}).get("$key", {}).get("task_metrics", {})
print(len([t for t in tasks if t not in tm]))
PY
}

all_done() {
  for name in "${VARIANTS[@]}"; do
    [[ "$(pending_for "$name")" == "0" ]] || return 1
  done
  return 0
}

log "daemon started pid=$$ gpu=$GPU"

while ! all_done; do
  export BATCH_SIZE="${BATCH_SIZE:-16}"
  export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
  log "launch parallel eval batch=$BATCH_SIZE max_batch=$MAX_BATCH_SIZE"
  if bash "$ROOT/scripts/run_parallel_eval_gpu0.sh" "$GPU"; then
    log "parallel round finished"
  else
    log "parallel round had failures — will retry after sleep"
  fi
  if all_done; then
    break
  fi
  log "still incomplete; sleeping 120s before retry"
  sleep 120
done

log "all variants 7/7 — rebuilding table"
"$PY" "$ROOT/scripts/build_downstream_table.py"
"$PY" "$ROOT/scripts/update_report_downstream.py" 2>/dev/null || log "update_report_downstream skipped"
log "daemon finished successfully"
rm -f "$PIDFILE"
