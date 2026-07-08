#!/usr/bin/env python3
"""Parse per-block loss trajectories from quantization logs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BLOCK_RE = re.compile(
    r"Quantizing (model\.layers\.\d+).*?"
    r"loss iter 0: ([-\d.eE+]+) -> iter (\d+): ([-\d.eE+]+)",
    re.DOTALL,
)


def parse_log(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = []
    for m in BLOCK_RE.finditer(text):
        rows.append(
            {
                "block": m.group(1),
                "loss_init": float(m.group(2)),
                "best_iter": int(m.group(3)),
                "loss_final": float(m.group(4)),
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    inits = [r["loss_init"] for r in rows]
    finals = [r["loss_final"] for r in rows]
    return {
        "n_blocks": len(rows),
        "loss_init_min": min(inits),
        "loss_init_max": max(inits),
        "loss_init_mean": sum(inits) / len(inits),
        "loss_final_min": min(finals),
        "loss_final_max": max(finals),
        "loss_final_mean": sum(finals) / len(finals),
        "negative_init_blocks": sum(1 for x in inits if x < 0),
        "negative_final_blocks": sum(1 for x in finals if x < 0),
        "collapsed_final_blocks": sum(1 for x in finals if abs(x) < 1e-6),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    logs_dir = Path(args.logs_dir)
    out: dict[str, dict] = {}
    for log_path in sorted(logs_dir.glob("*_quant.log")):
        obj = log_path.stem.replace("_quant", "").replace("qwen3_8b_", "")
        rows = parse_log(log_path)
        out[obj] = {"per_block": rows, "summary": summarize(rows)}

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(out)} objectives)")


if __name__ == "__main__":
    main()
