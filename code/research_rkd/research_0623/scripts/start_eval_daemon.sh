#!/usr/bin/env bash
# Wait for 3-GPU TLAS eval jobs, then merge + collect report.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$ROOT/logs"
PID_FILE="$LOG_DIR/eval_daemon.pid"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/eval_daemon.log"; }

worker() {
    mapfile -t PIDS < <(grep -E '^[0-9]+$' "$LOG_DIR/eval_pids.txt" 2>/dev/null || true)
    if [[ ${#PIDS[@]} -eq 0 ]]; then
        log "ERROR: eval_pids.txt empty"
        exit 1
    fi
    log "Waiting for PIDs: ${PIDS[*]}"
    while true; do
        alive=0
        for pid in "${PIDS[@]}"; do
            kill -0 "$pid" 2>/dev/null && alive=$((alive + 1))
        done
        [[ "$alive" -eq 0 ]] && break
        log "Running: $alive / ${#PIDS[@]}"
        sleep 300
    done
    log "All eval jobs finished"
    source /data01/home/chenzx/anaconda3/etc/profile.d/conda.sh
    conda activate calib_bench
    cd "$ROOT"
    if python "$SCRIPT_DIR/merge_tlas_eval.py" >> "$LOG_DIR/eval_daemon.log" 2>&1; then
        python "$SCRIPT_DIR/collect_results.py" >> "$LOG_DIR/eval_daemon.log" 2>&1
        log "Report updated: $ROOT/report.md"
    else
        log "MERGE FAILED — check logs/eval_tlas_g*.log"
        exit 1
    fi
}

if [[ "${1:-}" == "_worker" ]]; then
    worker
    exit 0
fi

if [[ -f "$PID_FILE" ]]; then
    old=$(cat "$PID_FILE")
    if kill -0 "$old" 2>/dev/null; then
        log "Daemon already running PID $old"
        exit 0
    fi
fi

setsid nohup bash "$SCRIPT_DIR/start_eval_daemon.sh" _worker >> "$LOG_DIR/eval_daemon.out" 2>&1 &
echo $! > "$PID_FILE"
log "Daemon started PID $(cat "$PID_FILE")"
