#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

from _run_compiled_entry import run_compiled_entry


def _argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        return None
    return sys.argv[index + 1]


def _maybe_add_matching_fp_eval_file() -> None:
    if _argv_value("--fp-eval-file"):
        return
    model_id = _argv_value("--model-id")
    tasks = _argv_value("--tasks")
    if not model_id or not tasks:
        return
    task_names = [item.strip() for item in tasks.split(",") if item.strip()]
    if not task_names:
        return
    shared_root = Path(__file__).resolve().parents[1] / "results" / "_shared" / model_id
    candidate = shared_root / f"fp_eval__{'__'.join(task_names)}.json"
    if candidate.is_file():
        sys.argv.extend(["--fp-eval-file", str(candidate)])


if __name__ == "__main__":
    _maybe_add_matching_fp_eval_file()
    raise SystemExit(run_compiled_entry("run_dataset_compare"))