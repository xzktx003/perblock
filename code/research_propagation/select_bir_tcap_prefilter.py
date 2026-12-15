"""Freeze a train-only BIR shortlist for a downstream TCAP-Synth probe.

This is deliberately only a prefilter: TCAP-Synth still evaluates the legal
one-step W3 candidate and suffix NLL inside the shortlist.  BIR does not get
to decide the deployed blocks, so its source--anchor proxy cannot silently
replace the discrete downstream gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(probe: Mapping[str, Any], *, shortlist_size: int = 20) -> dict[str, Any]:
    if shortlist_size < 1:
        raise ValueError("shortlist_size must be positive")
    audit = probe.get("audit", {})
    if audit.get("heldout_or_test_read") is not False:
        raise ValueError("BIR probe must be train-only")
    if audit.get("c4_read") is not False or audit.get("lm_eval_read") is not False:
        raise ValueError("BIR probe must not read quality evaluations")
    linear = probe.get("linear_mean")
    if not isinstance(linear, list) or not linear:
        raise ValueError("BIR probe must contain linear_mean")
    values = []
    for block, value in enumerate(linear):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"non-finite BIR linear score at block {block}")
        values.append({"block": block, "linear_mean": value})
    if shortlist_size > len(values):
        raise ValueError("shortlist_size exceeds BIR depth")
    ranked = sorted(values, key=lambda row: (row["linear_mean"], row["block"]))
    selected = ranked[:shortlist_size]
    return {
        "method": "BIR-TCAP-Synth train-only linear prefilter",
        "selected_blocks": [int(row["block"]) for row in selected],
        "shortlist_size": int(shortlist_size),
        "rank_formula": "ascending train-only BIR source-anchor block-output linear term; ties by block id",
        "ranked_blocks": ranked,
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
        "selection_split": "train",
        "heldout_or_test_read": False,
        "downstream_selector": "TCAP-Synth suffix NLL over legal one-step W3 candidates",
        "candidate_parent_models": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shortlist-size", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(probe, shortlist_size=args.shortlist_size)
    result.update(
        {
            "probe": str(probe_path),
            "probe_sha256": sha256(probe_path),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": result["selected_blocks"], "shortlist_size": result["shortlist_size"]}))


if __name__ == "__main__":
    main()
