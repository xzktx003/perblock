#!/usr/bin/env python3
"""Merge per-model eval.partial.*.json into main eval.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RESEARCH_ROOT.parents[1]
EXP2_EVAL = WORKSPACE_ROOT / "research" / "research_0528" / "exp2_rkl_loss" / "results"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else "qwen3_8b"
    res = RESEARCH_ROOT / "results" / model_id / "bit4"
    out_path = res / "eval.json"
    partials = sorted(res.glob("eval.partial.*.json"))

    if out_path.is_file():
        payload = load_json(out_path)
    elif partials:
        payload = load_json(partials[0])
        payload["results"] = {}
    else:
        print("nothing to merge")
        return

    for p in partials:
        # eval.partial.w4_mse_chrkl.json -> only merge that model (not reused baselines in file)
        stem = p.stem  # eval.partial.w4_mse_chrkl
        if not stem.startswith("eval.partial."):
            continue
        model_name = stem[len("eval.partial.") :]
        part = load_json(p)
        if model_name not in part.get("results", {}):
            print(f"skip {p.name}: missing {model_name}")
            continue
        payload.setdefault("results", {})[model_name] = part["results"][model_name]
        n = len(part["results"][model_name].get("task_metrics", {}))
        print(f"merged {model_name} from {p.name} ({n} tasks)")

    exp2_path = EXP2_EVAL / model_id / "bit4" / "eval.json"
    if exp2_path.is_file():
        exp2 = load_json(exp2_path)
        for key in ("w4_mse", "w4_rkl", "fp"):
            if key in exp2.get("results", {}) and key not in payload.get("results", {}):
                payload["results"][key] = exp2["results"][key]

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
