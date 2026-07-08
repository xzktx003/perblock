#!/usr/bin/env bash
# Parallel band-method eval: GPU0=band_rkl, GPU6=other three (concurrent).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONE="$ROOT/scripts/run_eval_one_model.sh"
MODELS_ROOT="$ROOT/results/qwen3_8b/bit4/models"
PIDFILE="$ROOT/logs/parallel_eval.pids"
PROGRESS="$ROOT/PROGRESS.json"

mkdir -p "$ROOT/logs"
: > "$PIDFILE"

launch() {
  local gpu="$1" key="$2"
  local path="$MODELS_ROOT/$key"
  nohup bash "$ONE" "$gpu" "$key" "$path" >> "$ROOT/logs/parallel_launch.log" 2>&1 &
  echo "$!" >> "$PIDFILE"
  echo "[$(date '+%H:%M:%S')] launched gpu${gpu} ${key} pid=$!"
}

# Stop prior sequential all-in-one job if still running
pkill -f "evaluate_full_tasks.py.*research_0605/results/qwen3_8b/bit4/eval.json.*w4_band_rkl_lr025" 2>/dev/null || true
sleep 2

launch 0 band_rkl
sleep 3
launch 6 band_rkl_lr025
sleep 3
launch 6 band_rkl_rel
sleep 3
launch 6 mse_band_rkl

python3 <<PY
import json
from datetime import datetime
from pathlib import Path
p = Path("$PROGRESS")
data = {
  "started": datetime.now().isoformat(timespec="seconds"),
  "layout": {
    "gpu0": ["band_rkl"],
    "gpu6": ["band_rkl_lr025", "band_rkl_rel", "mse_band_rkl"]
  },
  "pidfile": "logs/parallel_eval.pids",
  "logs": {
    "band_rkl": "logs/eval_band_rkl_gpu0.log",
    "band_rkl_lr025": "logs/eval_band_rkl_lr025_gpu6.log",
    "band_rkl_rel": "logs/eval_band_rkl_rel_gpu6.log",
    "mse_band_rkl": "logs/eval_mse_band_rkl_gpu6.log"
  },
  "partials": "results/qwen3_8b/bit4/eval.partial.w4_*.json",
  "merge_cmd": "python scripts/merge_eval_partials.py && python scripts/build_report.py",
  "status": "running"
}
p.write_text(json.dumps(data, indent=2) + "\n")
print("wrote", p)
PY

echo "parallel eval launched; pids in $PIDFILE"
