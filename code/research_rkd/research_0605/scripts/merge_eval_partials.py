#!/usr/bin/env python3
"""Merge eval.partial.w4_*.json into research_0605 eval.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
EXP2_EVAL = WORKSPACE / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "eval.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    res_dir = ROOT / "results" / "qwen3_8b" / "bit4"
    out_path = res_dir / "eval.json"
    partials = sorted(res_dir.glob("eval.partial.w4_*.json"))

    if out_path.is_file():
        payload = load(out_path)
    elif partials:
        payload = load(partials[0])
        payload["results"] = {}
    else:
        print("nothing to merge")
        return

    payload.setdefault("results", {})
    for p in partials:
        stem = p.stem.replace("eval.partial.", "")
        part = load(p)
        if stem not in part.get("results", {}):
            print(f"skip {p.name}: missing {stem}")
            continue
        payload["results"][stem] = part["results"][stem]
        n = len(part["results"][stem].get("task_metrics", {}))
        print(f"merged {stem} ({n} tasks)")

    if EXP2_EVAL.is_file():
        exp2 = load(EXP2_EVAL)
        for key in ("fp", "w4_mse", "w4_rkl"):
            if key in exp2.get("results", {}) and key not in payload["results"]:
                payload["results"][key] = exp2["results"][key]

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
