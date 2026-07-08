#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
"$PY" "$ROOT/scripts/build_report.py"
"$PY" - <<'PY'
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] if False else Path("$ROOT")
ROOT = Path("$ROOT")
status = json.loads((ROOT / "STATUS.json").read_text())
status["eval"]["status"] = "complete"
(ROOT / "STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
print("STATUS.json updated")
PY
