#!/usr/bin/env python3
"""Merge eval.partial.w4_* into research_0608 eval.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
MSE_EVAL = WORKSPACE / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "eval.json"
BASE0605 = WORKSPACE / "research_rkd" / "research_0605" / "results" / "qwen3_8b" / "bit4" / "eval.json"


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

    for src, keys in ((MSE_EVAL, ("fp", "w4_mse")), (BASE0605, ("w4_band_rkl_lr025",))):
        if not src.is_file():
            continue
        data = load(src)
        for key in keys:
            if key in data.get("results", {}) and key not in payload["results"]:
                payload["results"][key] = data["results"][key]

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
