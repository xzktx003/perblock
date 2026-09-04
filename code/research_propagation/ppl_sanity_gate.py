#!/usr/bin/env python3
"""Fail fast when a quantized checkpoint is clearly unfit for costly evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _read_ppl(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"PPL artifact must contain a JSON object: {path}")
    if int(payload.get("seqlen", -1)) != 2048:
        raise ValueError(f"PPL artifact must use seqlen=2048: {path}")
    if int(payload.get("segments", 0)) <= 0:
        raise ValueError(f"PPL artifact contains no evaluated segments: {path}")
    perplexity = float(payload.get("perplexity", math.nan))
    if not math.isfinite(perplexity) or perplexity <= 0:
        raise ValueError(f"PPL must be positive and finite: {path}")
    return payload


def build_gate(
    candidate_path: Path,
    *,
    max_ppl: float,
    reference_path: Path | None = None,
    max_relative_regression: float | None = None,
) -> dict[str, Any]:
    """Return an auditable compute-allocation gate for a PPL artifact."""

    if not math.isfinite(max_ppl) or max_ppl <= 0:
        raise ValueError("max_ppl must be positive and finite")
    if max_relative_regression is not None and (
        not math.isfinite(max_relative_regression) or max_relative_regression < 0
    ):
        raise ValueError("max_relative_regression must be finite and non-negative")
    if reference_path is None and max_relative_regression is not None:
        raise ValueError("max_relative_regression requires a reference PPL artifact")

    candidate = _read_ppl(candidate_path)
    candidate_ppl = float(candidate["perplexity"])
    checks = {"absolute_ppl": candidate_ppl <= max_ppl}
    payload: dict[str, Any] = {
        "purpose": "early_compute_sanity_gate_before_six_task_evaluation",
        "candidate_artifact": str(candidate_path.resolve()),
        "candidate_ppl": candidate_ppl,
        "seqlen": 2048,
        "segments": int(candidate["segments"]),
        "thresholds": {"max_ppl": max_ppl},
        "checks": checks,
        "reference": None,
    }

    if reference_path is not None:
        reference = _read_ppl(reference_path)
        if candidate.get("dataset") != reference.get("dataset"):
            raise ValueError("candidate and reference PPL datasets do not match")
        reference_ppl = float(reference["perplexity"])
        relative_regression = candidate_ppl / reference_ppl - 1.0
        payload["reference"] = {
            "artifact": str(reference_path.resolve()),
            "ppl": reference_ppl,
            "relative_regression": relative_regression,
        }
        if max_relative_regression is not None:
            payload["thresholds"]["max_relative_regression"] = max_relative_regression
            checks["relative_to_reference"] = (
                relative_regression <= max_relative_regression
            )

    payload["passed"] = all(checks.values())
    payload["decision"] = (
        "continue_expensive_evaluation"
        if payload["passed"]
        else "stop_before_expensive_evaluation"
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ppl", type=float, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-relative-regression", type=float)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = build_gate(
        args.candidate,
        max_ppl=args.max_ppl,
        reference_path=args.reference,
        max_relative_regression=args.max_relative_regression,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
