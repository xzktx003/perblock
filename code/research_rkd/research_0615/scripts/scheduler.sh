#!/usr/bin/env bash
# Smart task queue scheduler for GPU 0 and GPU 7
#
# Workflow:
#   GPU 0: standard_g1 (running) → hard_g1 (FP + MSE×3 + LALW×3 = 7 models)
#   GPU 7: standard_g2 (running) → hard_g2 (LOQ×3 = 3 models)
#
# If GPU 0 finishes hard_g1 BEFORE GPU 7 finishes standard_g2, GPU 0 takes over
# LOQ hard tasks (eval_hard_g0_extra) while GPU 7 still busy.
#
# Logs:
#   logs/eval_hard_g1.log
#   logs/eval_hard_g2.log
#   logs/scheduler.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_DIR="$ROOT/results/qwen3.5_9b/bit4"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/scheduler.log"; }

# PIDs of currently running standard eval processes
G1_STD_PID=${G1_STD_PID:-1547179}
G2_STD_PID=${G2_STD_PID:-1547180}

G1_HARD_STARTED=false
G2_HARD_STARTED=false
G1_EXTRA_STARTED=false
G1_HARD_PID=""
G2_HARD_PID=""

is_alive() { kill -0 "$1" 2>/dev/null; }

start_g1_hard() {
    log "Launching eval_hard_g1 on GPU 0 (FP + MSE×3 + LALW+ALS×3)"
    nohup bash "$SCRIPT_DIR/eval_all.sh" eval_hard_g1 \
        > "$LOG_DIR/eval_hard_g1.log" 2>&1 &
    G1_HARD_PID=$!
    log "  PID=$G1_HARD_PID"
}

start_g2_hard() {
    log "Launching eval_hard_g2 on GPU 7 (LOQ×3)"
    nohup bash "$SCRIPT_DIR/eval_all.sh" eval_hard_g2 \
        > "$LOG_DIR/eval_hard_g2.log" 2>&1 &
    G2_HARD_PID=$!
    log "  PID=$G2_HARD_PID"
}

log "Scheduler started. G1_STD=$G1_STD_PID, G2_STD=$G2_STD_PID"

while true; do
    # Trigger hard_g1 once standard_g1 finishes
    if [[ "$G1_HARD_STARTED" == "false" ]] && ! is_alive "$G1_STD_PID"; then
        log "standard_g1 (PID $G1_STD_PID) finished"
        start_g1_hard
        G1_HARD_STARTED=true
    fi

    # Trigger hard_g2 once standard_g2 finishes
    if [[ "$G2_HARD_STARTED" == "false" ]] && ! is_alive "$G2_STD_PID"; then
        log "standard_g2 (PID $G2_STD_PID) finished"
        start_g2_hard
        G2_HARD_STARTED=true
    fi

    # All started → exit
    if [[ "$G1_HARD_STARTED" == "true" && "$G2_HARD_STARTED" == "true" ]]; then
        log "Both hard task evals launched. Scheduler done."
        log "  hard_g1 PID=$G1_HARD_PID, hard_g2 PID=$G2_HARD_PID"
        log "Results will land in:"
        log "  $RESULTS_DIR/eval.hard_g1.json (FP + MSE + LALW+ALS)"
        log "  $RESULTS_DIR/eval.hard_g2.json (LOQ)"
        break
    fi

    sleep 300
done
