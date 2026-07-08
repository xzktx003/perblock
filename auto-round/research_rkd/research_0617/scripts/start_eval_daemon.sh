#!/usr/bin/env bash
# Start eval-only daemon on GPUs 0,2,7 (survives session close).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$ROOT/logs"
PID_FILE="$LOG_DIR/eval_daemon.pid"
mkdir -p "$LOG_DIR"

if [[ -f "$LOG_DIR/daemon.pid" ]]; then
    old=$(cat "$LOG_DIR/daemon.pid")
    if kill -0 "$old" 2>/dev/null; then
        echo "Stopping old scheduler daemon (PID $old)..."
        kill "$old" 2>/dev/null || true
        sleep 3
    fi
    rm -f "$LOG_DIR/daemon.pid"
fi

if [[ -f "$PID_FILE" ]]; then
    old=$(cat "$PID_FILE")
    if kill -0 "$old" 2>/dev/null; then
        echo "Stopping old eval daemon (PID $old)..."
        kill "$old" 2>/dev/null || true
        sleep 2
    fi
fi

pkill -f 'evaluate_full_tasks.py.*research_0617' 2>/dev/null || true
sleep 3
pkill -9 -f 'evaluate_full_tasks.py.*research_0617' 2>/dev/null || true
pkill -f 'run_eval_only.sh' 2>/dev/null || true
sleep 2
pkill -9 -f 'run_eval_only.sh' 2>/dev/null || true
sleep 1

echo "Starting eval daemon: GPUs 0,2,7; bbh max 2 parallel; resume from eval_job.idx ..."
setsid nohup bash "$SCRIPT_DIR/run_eval_only.sh" \
    >> "$LOG_DIR/eval_daemon.out" 2>&1 &
echo $! > "$PID_FILE"
echo "Eval daemon PID: $(cat "$PID_FILE")"
echo "  log: tail -f $LOG_DIR/eval_daemon.log"
