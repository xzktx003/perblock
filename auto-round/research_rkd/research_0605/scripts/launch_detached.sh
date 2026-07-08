#!/usr/bin/env bash
# Detached launcher — survives Cursor session close (uses setsid).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/parallel_launch.log"
mkdir -p "$ROOT/logs"
setsid bash -c "cd '$ROOT' && exec bash scripts/run_eval_parallel.sh" >>"$LOG" 2>&1 </dev/null &
echo "detached eval launcher pid=$! (see $LOG and logs/parallel_eval.pids)"
