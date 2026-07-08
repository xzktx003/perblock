#!/usr/bin/env python3
"""Import complete w4_mse / w4_rkl scores from exp2 into local eval.json (no re-run)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RESEARCH_ROOT.parents[1]
EXP2_ROOT = WORKSPACE_ROOT / "research" / "research_0528" / "exp2_rkl_loss" / "results"

# Same checkpoint as symlinked mse; Naive-RKL is failure baseline only.
BASELINE_KEYS = ("w4_mse", "w4_rkl")


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else "qwen3_8b"
    exp2_path = EXP2_ROOT / model_id / "bit4" / "eval.json"
    out_path = RESEARCH_ROOT / "results" / model_id / "bit4" / "eval.json"

    if not exp2_path.is_file():
        print(f"skip: no exp2 eval at {exp2_path}")
        return

    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {
        "tasks": exp2.get("tasks", []),
        "models": [],
        "eval_protocol": exp2.get("eval_protocol", {}),
        "results": {},
    }
    if not payload.get("tasks"):
        payload["tasks"] = exp2.get("tasks", [])

    results = payload.setdefault("results", {})
    for key in BASELINE_KEYS:
        if key not in exp2.get("results", {}):
            continue
        results[key] = exp2["results"][key]
        print(f"imported {key} from exp2 ({len(results[key].get('task_metrics', {}))} tasks)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
