#!/usr/bin/env bash
# Detached daemon for calib-robustness quant + eval (survives IDE session close).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDFILE="$ROOT/logs/calib_daemon_gpu0.pid"
LOG="$ROOT/logs/calib_daemon_gpu0.log"

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T')] calib daemon started pid=$$"

bash "$ROOT/scripts/run_calib_robustness_gpu0.sh" 0
echo "[$(date '+%F %T')] calib daemon finished"
rm -f "$PIDFILE"
