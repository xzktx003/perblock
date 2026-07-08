#!/usr/bin/env bash
set -euo pipefail

ROOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python

"$PY" "$ROOT/scripts/build_report.py"

echo "== report =="
echo "$ROOT/report.md"
echo

echo "== active resumable queues =="
ps -eo pid,ppid,stat,etime,cmd | rg 'run_resumable_eval_queue|evaluate_full_tasks' | rg -v rg || true
echo

echo "== eval json progress =="
"$PY" - <<'PY'
import json
from pathlib import Path

root = Path('/data01/home/chenzx/project/auto-round/research_rkd/research_0519')
tasks = ['agieval', 'mmlu', 'gsm8k', 'bbh', 'truthfulqa_mc2', 'arc_challenge']
models = ['qwen3_8b', 'qwen35_9b']

def task_count(path: Path, model_name: str) -> tuple[int, list[str]]:
    if not path.is_file():
        return 0, []
    payload = json.loads(path.read_text(encoding='utf-8'))
    metrics = payload.get('results', {}).get(model_name, {}).get('task_metrics', {})
    done = [task for task in tasks if task in metrics]
    return len(done), done

for model_id in models:
    fp_count, fp_done = task_count(root / 'results' / model_id / 'fp_eval.json', 'fp')
    print(f'{model_id} FP {fp_count}/6 {fp_done}')
    for bit in (2, 3, 4):
        eval_file = root / 'results' / model_id / f'bit{bit}' / 'eval.json'
        mse_count, mse_done = task_count(eval_file, f'w{bit}_mse')
        method_count, method_done = task_count(eval_file, f'w{bit}_overlap_peak')
        print(f'{model_id} W{bit} MSE {mse_count}/6 {mse_done}; Overlap+Head+Peak {method_count}/6 {method_done}')
PY
echo

echo "== result files =="
find "$ROOT/results/qwen3_8b" "$ROOT/results/qwen35_9b" -maxdepth 2 -type f \
  \( -name 'fp_eval.json' -o -name 'eval.json' \) \
  -printf '%TY-%Tm-%Td %TH:%TM %10s %p\n' | sort || true
echo

echo "== latest resumable logs =="
for log_file in $(ls -t "$ROOT"/logs/*resumable_nohup*.log 2>/dev/null | head -4); do
  echo "-- $log_file --"
  tail -20 "$log_file"
done