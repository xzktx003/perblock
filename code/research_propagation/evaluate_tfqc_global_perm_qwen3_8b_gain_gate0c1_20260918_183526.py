#!/usr/bin/env python3
"""Require a small mean PPL gain in addition to the shared full-quality gate."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any


def add_minimum_mean_ppl_gain(
    result: dict[str, Any], *, min_mean_improvement_percent: float = 0.1
) -> dict[str, Any]:
    updated = deepcopy(result)
    metrics = updated.get("metrics", {})
    wiki = metrics.get("wikitext2_test", {})
    c4 = metrics.get("c4_validation", {})
    try:
        wiki_change = float(wiki["candidate_change_percent"])
        c4_change = float(c4["candidate_change_percent"])
    except (KeyError, TypeError, ValueError):
        wiki_change = math.nan
        c4_change = math.nan
    mean_change = (wiki_change + c4_change) / 2.0
    check = (
        math.isfinite(mean_change)
        and mean_change <= -min_mean_improvement_percent
    )
    updated.setdefault("thresholds", {})[
        "minimum_mean_wikitext2_c4_ppl_improvement_percent"
    ] = min_mean_improvement_percent
    updated.setdefault("checks", {})["mean_wikitext2_c4_ppl_gain_meets_minimum"] = check
    updated.setdefault("metrics", {})["mean_wikitext2_c4_ppl_change_percent"] = (
        mean_change if math.isfinite(mean_change) else None
    )
    updated["passed"] = bool(updated.get("passed")) and all(updated["checks"].values())
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-mean-improvement-percent", type=float, default=0.1)
    args = parser.parse_args()
    base = json.loads(args.base_gate.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("base gate must contain a JSON object")
    result = add_minimum_mean_ppl_gain(
        base,
        min_mean_improvement_percent=args.min_mean_improvement_percent,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
