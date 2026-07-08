#!/usr/bin/env bash
# Persistent calib-robustness supervisor on GPU0 — survives IDE/session close.
#
# Launch once (idempotent):
#   cd research_rkd/research_0609
#   nohup setsid -f bash scripts/run_persistent_calib_gpu0.sh >> logs/persistent_nohup.log 2>&1 &
#
# Recovery after new chat:
#   python scripts/collect_calib_status.py
#   tail -f logs/persistent_calib_gpu0.log
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/xhquant_22/bin/python
GPU=0
PIDFILE="$ROOT/logs/persistent_calib_gpu0.pid"
LOCKFILE="$ROOT/logs/persistent_calib_gpu0.lock"
LOG="$ROOT/logs/persistent_calib_gpu0.log"
POLL_SEC="${POLL_SEC:-90}"

log() { echo "[$(date '+%F %T')] $*"; }

# Single-instance lock (survives within one machine).
exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] another persistent calib supervisor holds the lock — exit" >>"$LOG"
  exit 0
fi

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1

trap 'log "received signal — supervisor exiting"; rm -f "$PIDFILE"; exit 0' HUP INT TERM

log "persistent calib supervisor started pid=$$ sid=$$ gpu=$GPU env=xhquant_22"

is_complete() {
  "$PY" - "$ROOT/STATUS.json" <<'PY'
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(0 if s.get("phase") == "calib_complete" else 1)
PY
}

count_running() {
  local q e
  q=$(pgrep -f 'quantize_(loq|with_objective)\.py.*models_calib_' 2>/dev/null | wc -l | tr -d ' \n' || true)
  e=$(pgrep -f 'evaluate_full_tasks\.py.*models_calib_' 2>/dev/null | wc -l | tr -d ' \n' || true)
  echo "${q:-0} ${e:-0}"
}

work_round() {
  log "=== work round: parallel quant ==="
  bash "$ROOT/scripts/run_calib_robustness_parallel_gpu0.sh" "$GPU" || log "WARN: quant round had errors"

  log "=== work round: parallel eval ==="
  bash "$ROOT/scripts/run_parallel_eval_calib_gpu0.sh" "$GPU" || log "WARN: eval round had errors"

  "$PY" "$ROOT/scripts/collect_calib_status.py" || true
  "$PY" "$ROOT/scripts/build_downstream_table.py" 2>/dev/null || true
  "$PY" "$ROOT/scripts/update_report_downstream.py" 2>/dev/null || true
}

# Main supervise loop.
while true; do
  cd "$ROOT"
  "$PY" "$ROOT/scripts/collect_calib_status.py" || true

  if is_complete 2>/dev/null; then
    log "all calib quant+eval complete"
    break
  fi

  read -r nq ne <<<"$(count_running)"
  nq="${nq:-0}"
  ne="${ne:-0}"

  if [[ "$nq" == "0" && "$ne" == "0" ]]; then
    log "no active calib jobs — launching work round"
    work_round
    sleep "$POLL_SEC"
  else
    log "active jobs: quant=$nq eval=$ne — sleeping ${POLL_SEC}s"
    sleep "$POLL_SEC"
  fi
done

log "final artifact refresh"
"$PY" "$ROOT/scripts/build_downstream_table.py"
"$PY" "$ROOT/scripts/update_report_downstream.py" 2>/dev/null || true
"$PY" "$ROOT/scripts/collect_calib_status.py"

log "persistent calib supervisor finished successfully"
rm -f "$PIDFILE"
