#!/usr/bin/env bash
# ~14h overnight queue on GPU0: calib eval (sequential) → LR ablation quant+eval → report refresh.
# Launch: setsid -f bash scripts/run_overnight_gpu0.sh >> logs/overnight_gpu0_nohup.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU=0
PIDFILE="$ROOT/logs/overnight_gpu0.pid"
LOCKFILE="$ROOT/logs/overnight_gpu0.lock"
LOG="$ROOT/logs/overnight_gpu0.log"
POLL_SEC="${POLL_SEC:-1800}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

refresh_report() {
  log "refresh report/tables"
  "$PY" "$ROOT/scripts/build_downstream_table.py" >>"$LOG" 2>&1 || true
  "$PY" "$ROOT/scripts/update_report_figures.py" >>"$LOG" 2>&1 || true
  "$PY" "$ROOT/scripts/update_report_full.py" --model qwen3_8b >>"$LOG" 2>&1 || true
  "$PY" "$ROOT/scripts/collect_calib_status.py" >>"$LOG" 2>&1 || true
}

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] overnight lock held" >>"$LOG"
  exit 0
fi

echo $$ >"$PIDFILE"
trap '' HUP
trap 'log "overnight exit"; rm -f "$PIDFILE"; exit 0' INT TERM

log "=== overnight GPU${GPU} start pid=$$ (est. 14h) ==="
log "queue: (1) calib eval sequential GPU0 (2) LR LOQ-only quant+eval GPU0 incl. Arabic ⑤ (3) final collect"

refresh_report

log "=== phase 1: calib eval sequential (GPU0) ==="
bash "$ROOT/scripts/run_calib_eval_sequential.sh" "$GPU" >>"$LOG" 2>&1 || log "WARN calib sequential"

refresh_report

log "=== phase 2: LR ablation LOQ-only on GPU0 (Arabic ⑤ before LR eval) ==="
export LR_LOQ_ONLY=1
bash "$ROOT/scripts/run_lr_ablation_master.sh" "$GPU" >>"$LOG" 2>&1 || log "WARN lr ablation gpu0"

log "=== final report (GPU0 path) ==="
"$PY" "$ROOT/scripts/build_lr_ablation_table.py" >>"$LOG" 2>&1 || true
refresh_report

log "=== overnight GPU${GPU} complete ==="
rm -f "$PIDFILE"
