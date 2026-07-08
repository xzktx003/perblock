#!/usr/bin/env python3
"""Build task-subset fp eval json for early screening."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="agieval,mmlu")
    p.add_argument("--src", default=str(ROOT / "results" / "qwen3_8b" / "fp_eval.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "qwen3_8b" / "fp_eval_early.json"))
    args = p.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    src = json.loads(Path(args.src).read_text(encoding="utf-8"))
    fp_metrics = src["results"]["fp"]["task_metrics"]
    subset = {t: fp_metrics[t] for t in tasks if t in fp_metrics}

    out = {
        "tasks": tasks,
        "models": src.get("models", []),
        "eval_protocol": src.get("eval_protocol", {}),
        "results": {
            "fp": {
                "task_metrics": subset,
            }
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(subset)} tasks)")


if __name__ == "__main__":
    main()
