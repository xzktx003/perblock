#!/usr/bin/env python3
"""Merge 2-GPU RLAS eval shards into final standard/hard JSON files."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

STANDARD_TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
HARD_TASKS = ["ifeval", "humaneval_plus"]


def load(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def merge_tlas_tasks(main: dict, tmp: dict, model_name: str = "tlas_pile") -> None:
    if model_name not in tmp.get("results", {}):
        return
    main.setdefault("results", {})
    entry = main["results"].setdefault(model_name, {"task_metrics": {}, "elapsed_seconds": 0.0})
    src = tmp["results"][model_name]
    for task, metric in src.get("task_metrics", {}).items():
        entry["task_metrics"][task] = metric
    entry["elapsed_seconds"] = float(entry.get("elapsed_seconds") or 0) + float(
        src.get("elapsed_seconds") or 0
    )


def build_standard(baseline_g1: Path, g0: Path, out: Path) -> None:
    main = deepcopy(load(baseline_g1))
    main["tasks"] = STANDARD_TASKS
    merge_tlas_tasks(main, load(g0))
    tlas = main.get("results", {}).get("tlas_pile", {}).get("task_metrics", {})
    missing = [t for t in STANDARD_TASKS if t not in tlas]
    if missing:
        raise SystemExit(f"standard tasks incomplete: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(main, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")


def build_hard(baseline_hard: Path, g7: Path, out: Path) -> None:
    main = deepcopy(load(baseline_hard))
    main["tasks"] = HARD_TASKS
    merge_tlas_tasks(main, load(g7))
    tlas = main.get("results", {}).get("tlas_pile", {}).get("task_metrics", {})
    missing = [t for t in HARD_TASKS if t not in tlas]
    if missing:
        raise SystemExit(f"hard tasks incomplete: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(main, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    workspace = root.parents[1]
    res = root / "results" / "qwen3.5_9b" / "bit4"
    tmp = res / "tmp_eval"
    baseline = workspace / "research_rkd" / "research_0617" / "results" / "qwen3.5_9b" / "bit4"

    build_standard(
        baseline / "eval.ablation_g1.json",
        tmp / "tlas_g0.json",
        res / "eval.tlas_standard.json",
    )
    build_hard(
        baseline / "eval.ablation_hard_g3.json",
        tmp / "tlas_g7.json",
        res / "eval.tlas_hard.json",
    )


if __name__ == "__main__":
    main()
