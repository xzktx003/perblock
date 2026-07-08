#!/usr/bin/env bash
# Monitor standard eval completion and auto-start hard task eval
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_DIR="$ROOT/results/qwen3.5_9b/bit4"
LOG_DIR="$ROOT/logs"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

G1_PID=${1:-1547179}
G2_PID=${2:-1547180}

G1_HARD_STARTED=false
G2_HARD_STARTED=false

log "Monitoring standard eval: G1 PID=$G1_PID, G2 PID=$G2_PID"

while true; do
    if [[ "$G1_HARD_STARTED" == "false" ]] && ! kill -0 "$G1_PID" 2>/dev/null; then
        log "G1 standard eval finished! Starting hard tasks on GPU 0..."
        nohup bash "$SCRIPT_DIR/eval_all.sh" eval_hard_g1 > "$LOG_DIR/eval_hard_g1.log" 2>&1 &
        G1_HARD_PID=$!
        log "Hard G1 started: PID=$G1_HARD_PID"
        G1_HARD_STARTED=true
    fi

    if [[ "$G2_HARD_STARTED" == "false" ]] && ! kill -0 "$G2_PID" 2>/dev/null; then
        log "G2 standard eval finished! Starting hard tasks on GPU 7..."
        nohup bash "$SCRIPT_DIR/eval_all.sh" eval_hard_g2 > "$LOG_DIR/eval_hard_g2.log" 2>&1 &
        G2_HARD_PID=$!
        log "Hard G2 started: PID=$G2_HARD_PID"
        G2_HARD_STARTED=true
    fi

    if [[ "$G1_HARD_STARTED" == "true" && "$G2_HARD_STARTED" == "true" ]]; then
        log "Both hard task evals launched. Monitor done."
        break
    fi

    sleep 300
done
