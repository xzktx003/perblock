#!/usr/bin/env bash
# Parallel eval scheduler: GPU7 runs pile then gsm8k; GPU0 runs arabic.
# Launches both chains in parallel. Each chain is sequential within its GPU.
set -uo pipefail   # not -e: keep running the chain even if one model fails
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOGS_DIR="$ROOT/logs"
mkdir -p "$LOGS_DIR"

# GPU7 chain: pile -> gsm8k  (each step independent; failures don't abort the chain)
( bash "$SCRIPT_DIR/run_eval_one.sh" simselect_pile 7 || echo "[gpu7] pile FAILED, continuing"
  bash "$SCRIPT_DIR/run_eval_one.sh" simselect_gsm8k 7 || echo "[gpu7] gsm8k FAILED, continuing" ) > "$LOGS_DIR/eval_chain_gpu7.log" 2>&1 &
GPU7_PID=$!

# GPU0 chain: arabic
( bash "$SCRIPT_DIR/run_eval_one.sh" simselect_arabic 0 || echo "[gpu0] arabic FAILED, continuing" ) > "$LOGS_DIR/eval_chain_gpu0.log" 2>&1 &
GPU0_PID=$!

echo "[$(date '+%H:%M:%S')] Launched: GPU7 chain (pile->gsm8k) pid=$GPU7_PID, GPU0 (arabic) pid=$GPU0_PID"
wait $GPU7_PID $GPU0_PID
echo "[$(date '+%H:%M:%S')] === ALL PARALLEL EVALS DONE ==="
