#!/usr/bin/env python
"""BBH slot helpers for eval scheduling.

Exit codes (default mode):
  0 = model still needs a BBH slot now (bbh is the next pending task)
  1 = no BBH slot needed right now

Optional --pending-tasks prints comma-separated pending tasks and exits 0 if any remain.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def pending_tasks(main_path: Path, tmp_path: Path, model_name: str, tasks: list[str]) -> list[str]:
    body: dict = {"task_metrics": {}}
    if main_path.is_file():
        main = json.loads(main_path.read_text())
        src = main.get("results", {}).get(model_name, {})
        body["task_metrics"].update(src.get("task_metrics", {}))
    if tmp_path.is_file():
        tmp = json.loads(tmp_path.read_text())
        src = tmp.get("results", {}).get(model_name, {})
        body["task_metrics"].update(src.get("task_metrics", {}))
    done = set(body.get("task_metrics", {}))
    return [t for t in tasks if t not in done]


def needs_bbh_slot_now(tasks: list[str], pending: list[str]) -> bool:
    if "bbh" not in pending:
        return False
    for task in tasks:
        if task in pending:
            return task == "bbh"
    return False


def main() -> None:
    main_path = Path(sys.argv[1])
    tmp_path = Path(sys.argv[2])
    model_name = sys.argv[3]
    tasks = sys.argv[4].split(",")
    pending = pending_tasks(main_path, tmp_path, model_name, tasks)

    if len(sys.argv) > 5 and sys.argv[5] == "--pending-tasks":
        if pending:
            print(",".join(pending))
            raise SystemExit(0)
        raise SystemExit(1)

    raise SystemExit(0 if needs_bbh_slot_now(tasks, pending) else 1)


if __name__ == "__main__":
    main()
