#!/usr/bin/env bash
# One-shot: collect all eval results, fill report.md tables, print summary.
# Run this AFTER all evals complete (check logs/eval_chain_gpu{0,7}.log for
# "ALL EVALS DONE" / "ALL ... EVALS DONE").
#
# Usage: bash scripts/finish_and_report.sh
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python

echo "=== 1) Check eval completion ==="
for f in eval_chain_gpu0 eval_chain_gpu7; do
  echo "--- $f.log (tail) ---"
  tail -3 "$ROOT/logs/$f.log" 2>/dev/null || echo "(missing)"
done
echo
echo "=== 2) Eval JSON files ==="
ls -la "$ROOT/results/qwen3_8b/bit4/"/eval.*.json 2>/dev/null || echo "(no eval jsons found)"
echo

echo "=== 3) Collect results & build tables ==="
cd "$ROOT"
$PY scripts/collect_results.py 2>&1 | tee logs/collect_results_$(date +%Y%m%d_%H%M%S).log

echo
echo "=== 4) Inject tables into report.md ==="
$PY scripts/finalize_report.py 2>&1

echo
echo "=== 5) Current report status section ==="
grep -A 12 "## 6. 实验状态" "$ROOT/report.md" 2>/dev/null || true

echo
echo "=== DONE ==="
echo "Review: $ROOT/report.md"
echo "If any task shows '—', rerun the corresponding eval (run_eval_one.sh <model> <gpu>)"
echo "then re-run this script."
