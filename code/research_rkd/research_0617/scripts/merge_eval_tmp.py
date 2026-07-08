#!/usr/bin/env python
"""Merge one model's eval tmp JSON into the main ablation result file."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def merge_model(main: dict, tmp: dict, model_name: str) -> None:
    if model_name not in tmp.get("results", {}):
        return
    main.setdefault("tasks", tmp.get("tasks", main.get("tasks", [])))
    main.setdefault("results", {})
    main["results"][model_name] = tmp["results"][model_name]


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: merge_eval_tmp.py MAIN.json TMP.json MODEL_NAME")
    main_path = Path(sys.argv[1])
    tmp_path = Path(sys.argv[2])
    model_name = sys.argv[3]

    main = load(main_path)
    tmp = load(tmp_path)
    merge_model(main, tmp, model_name)
    main_path.parent.mkdir(parents=True, exist_ok=True)
    main_path.write_text(json.dumps(main, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
