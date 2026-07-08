#!/usr/bin/env bash
# LR ablation batch on GPU0:
#   pile quant → arabic quant → Arabic ⑤ main eval (7 tasks) → pile LR eval (4 tasks) → arabic LR eval (4 tasks)
# Launch: setsid -f bash scripts/run_lr_ablation_master.sh 0 >> logs/lr_ablation_nohup.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPU="${1:-0}"
LOG="$ROOT/logs/lr_ablation_master.log"
LR_LOCK="$ROOT/logs/lr_ablation.lock"
PIDFILE="$ROOT/logs/lr_ablation_master.pid"

export LR_LOQ_ONLY=1
export LR_SERIAL_QUANT=1

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

refresh_report() {
  "$PY" "$ROOT/scripts/build_downstream_table.py" >>"$LOG" 2>&1 || true
  "$PY" "$ROOT/scripts/build_lr_ablation_table.py" >>"$LOG" 2>&1 || true
  "$PY" "$ROOT/scripts/update_report_full.py" --model qwen3_8b >>"$LOG" 2>&1 || true
  "$PY" "$ROOT/scripts/collect_calib_status.py" >>"$LOG" 2>&1 || true
}

exec 8>"$LR_LOCK"
if ! flock -n 8; then
  log "LR ablation lock held — exit (another GPU worker running)"
  exit 0
fi

echo $$ >"$PIDFILE"
trap '' HUP

log "=== LR ablation master GPU${GPU}: pile+arabic quant, main Arabic ⑤ eval, 4-task LR eval ==="

log "=== phase 1: pile LOQ e2e quant ==="
for middle in 0.0025 0.01 0.025 0.05; do
  bash "$ROOT/scripts/run_lr_ablation_pile.sh" "$GPU" "$middle" >>"$LOG" 2>&1 || log "WARN pile quant middle=$middle"
done
bash -c "source $ROOT/scripts/lib_model.sh && source $ROOT/scripts/lib_lr_ablation.sh && resolve_model qwen3_8b && link_baseline_lr_checkpoints 0.005" >>"$LOG" 2>&1

log "=== phase 2: arabic LOQ e2e quant ==="
for middle in 0.0025 0.01 0.025 0.05; do
  bash "$ROOT/scripts/run_lr_ablation_arabic.sh" "$GPU" "$middle" >>"$LOG" 2>&1 || log "WARN arabic quant middle=$middle"
done
bash -c "source $ROOT/scripts/lib_model.sh && source $ROOT/scripts/lib_lr_ablation.sh && resolve_model qwen3_8b && link_baseline_lr_checkpoints_arabic 0.005" >>"$LOG" 2>&1

refresh_report

log "=== phase 3: Arabic ⑤ main eval (if not running) + parallel LR eval (pile+arabic, 4 tasks) ==="
if ! pgrep -f 'evaluate_full_tasks.py.*w4_loq_arabic_loq_huber_last_band=' >/dev/null 2>&1; then
  bash "$ROOT/scripts/run_calib_eval_one.sh" "$GPU" arabic loq_huber_last_band \
    w4_loq_arabic_loq_huber_last_band >>"$LOG" 2>&1 &
  log "launched Arabic ⑤ main eval in background pid=$!"
else
  log "Arabic ⑤ main eval already running — skip relaunch"
fi

MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-3}" BATCH_SIZE=12 MAX_BATCH_SIZE=24 \
  bash "$ROOT/scripts/run_lr_ablation_eval_parallel.sh" "$GPU" >>"$LOG" 2>&1 || log "WARN parallel lr eval"

refresh_report
log "=== LR ablation master done ==="
rm -f "$PIDFILE"
flock -u 8
