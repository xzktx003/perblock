#!/usr/bin/env python3
"""Trim eval JSON to a subset of tasks (for seven-task downstream protocol)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def trim(data: dict, tasks: list[str]) -> dict:
    out = dict(data)
    out["tasks"] = tasks
    results = {}
    for name, res in data.get("results", {}).items():
        tm = res.get("task_metrics", {})
        sub = {t: tm[t] for t in tasks if t in tm}
        if not sub:
            continue
        nr = dict(res)
        nr["task_metrics"] = sub
        scores = [sub[t]["primary_score"] for t in tasks if t in sub]
        if scores:
            nr["mean_primary_score"] = sum(scores) / len(scores)
        results[name] = nr
    out["results"] = results
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--in-file", required=True)
    p.add_argument("--out-file", required=True)
    args = p.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    data = json.loads(Path(args.in_file).read_text(encoding="utf-8"))
    Path(args.out_file).write_text(
        json.dumps(trim(data, tasks), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
