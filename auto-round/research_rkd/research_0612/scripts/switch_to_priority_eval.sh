#!/usr/bin/env bash
# After lalw_pile full eval finishes, kill the sequential eval
# and start priority evaluations for Arabic models (degradation tasks only)
# Usage: bash scripts/switch_to_priority_eval.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Kill the sequential eval if still running
EVAL_PID=$(pgrep -f "run_eval_all.sh" || true)
if [[ -n "$EVAL_PID" ]]; then
    echo "Killing sequential eval (PID $EVAL_PID)..."
    kill $EVAL_PID 2>/dev/null || true
fi

# Also kill the python eval process for the sequential run (only if it's not on lalw_pile)
PY_PID=$(pgrep -f "evaluate_full_tasks.*run_eval_all\|evaluate_full_tasks.*lalw_pile" || true)
# Wait — we need to be careful. Only kill if lalw_pile is done
if python3 -c "
import json
d = json.load(open('$ROOT/results/qwen3_8b/bit4/eval.lalw_pile.json'))
tasks = list(d['results']['lalw_pile']['task_metrics'].keys())
if len(tasks) < 7:
    print(f'lalw_pile only has {len(tasks)}/7 tasks - NOT killing eval yet')
    exit(1)
print(f'lalw_pile complete ({len(tasks)} tasks)')
exit(0)
"; then
    echo "lalw_pile is complete, switching to priority eval..."
    # Kill current sequential process
    CURRENT_PY=$(pgrep -f "evaluate_full_tasks.*run_eval_all" 2>/dev/null || true)
    if [[ -n "$CURRENT_PY" ]]; then
        kill $CURRENT_PY 2>/dev/null || true
        echo "Killed PID $CURRENT_PY"
        sleep 2
    fi
    # Start priority eval
    echo "Starting priority evaluation..."
    exec bash "$SCRIPT_DIR/run_eval_priority.sh"
else
    echo "lalw_pile not done yet. Wait and retry later."
    exit 1
fi
