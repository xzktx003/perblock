#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDFILE="$ROOT/logs/gpu0.pid"
LOG="$ROOT/logs/phase2_nohup.log"
MODE="${1:-phase2}"

mkdir -p "$ROOT/logs"

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "[running] pid=$(cat "$PIDFILE")"
  exit 0
fi

SCRIPT="$ROOT/scripts/run_phase2_gpu0.sh"
[[ "$MODE" == "quant" && -f "$ROOT/scripts/run_loq_pipeline.sh" ]] && SCRIPT="$ROOT/scripts/run_loq_pipeline.sh"

echo "[launch] $(date '+%F %T') mode=$MODE"
setsid bash "$SCRIPT" 0 >>"$LOG" 2>&1 < /dev/null &
echo $! >"$PIDFILE"
echo "[launch] pid=$(cat "$PIDFILE") log=$LOG"
