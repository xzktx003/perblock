#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDFILE="$ROOT/logs/calib_parallel_daemon_gpu0.pid"
LOG="$ROOT/logs/calib_parallel_daemon_gpu0.log"

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T')] calib parallel daemon started pid=$$"

# Delegate to session-safe persistent supervisor (idempotent).
bash "$ROOT/scripts/run_persistent_calib_gpu0.sh"
echo "[$(date '+%F %T')] calib parallel daemon finished"
rm -f "$PIDFILE"
