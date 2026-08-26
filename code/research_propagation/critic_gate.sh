#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"

PYTHONPATH="$ROOT_DIR/code${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q code/research_propagation/tests
test -s code/research_propagation/results/iclr_evidence_manifest.json
python - <<'PY'
import json
from pathlib import Path

path = Path("code/research_propagation/results/iclr_evidence_manifest.json")
data = json.loads(path.read_text())
required = {
    "cross_architecture",
    "documented_budget_w2",
    "hard_reasoning_generation",
    "paper_artifacts_complete",
    "safe_model_selection",
    "two_model_scales",
    "w3_and_harder_setting",
    "deployment_geometry_causal_ablation",
    "required_six_tasks",
    "ppl_seqlen_2048",
    "strong_baselines",
    "propagation_ablation",
    "reproducible_commands",
    "w4_downstream_tasks",
}
missing = sorted(key for key in required if not data.get(key, False))
if missing:
    raise SystemExit("ICLR evidence gate failed: " + ", ".join(missing))
PY
