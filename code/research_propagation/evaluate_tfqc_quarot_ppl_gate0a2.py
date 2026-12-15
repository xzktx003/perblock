#!/usr/bin/env python3
"""Paired short-screen PPL gate for the existing BF16 QuaRot export."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


EXPECTED_DATASET = "wikitext-2-raw-v1:validation"
EXPECTED_SEQLEN = 2048
EXPECTED_SEGMENTS = 8
EXPECTED_TOKENS = EXPECTED_SEGMENTS * (EXPECTED_SEQLEN - 1)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _finite_positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _validate_result(result: Mapping[str, Any], physical_gpu: str) -> dict[str, bool]:
    checks = {
        "dataset": result.get("dataset") == EXPECTED_DATASET,
        "seqlen": result.get("seqlen") == EXPECTED_SEQLEN,
        "segments": result.get("segments") == EXPECTED_SEGMENTS,
        "tokens": result.get("tokens") == EXPECTED_TOKENS,
        "dtype": result.get("dtype") == "bfloat16",
        "loader": result.get("loader") == "transformers",
        "physical_gpu": str(result.get("physical_gpu")) == physical_gpu,
    }
    rows = result.get("segment_results")
    structure_ok = isinstance(rows, list) and len(rows) == EXPECTED_SEGMENTS
    if structure_ok:
        structure_ok = all(
            isinstance(row, Mapping)
            and row.get("segment") == index
            and row.get("tokens") == EXPECTED_SEQLEN - 1
            and isinstance(row.get("input_sha256"), str)
            and SHA256_PATTERN.fullmatch(row["input_sha256"]) is not None
            and _finite_positive(row.get("nll_sum"))
            for index, row in enumerate(rows)
        )
    checks["segment_structure"] = structure_ok

    mean_nll = result.get("mean_nll")
    perplexity = result.get("perplexity")
    metrics_ok = _finite_positive(mean_nll) and _finite_positive(perplexity)
    checks["finite_metrics"] = metrics_ok
    checks["ppl_matches_mean_nll"] = (
        metrics_ok and math.isclose(math.exp(mean_nll), perplexity, rel_tol=1e-6, abs_tol=1e-9)
    )
    return checks


def evaluate_pair_results(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    physical_gpu: str = "0",
    max_ppl_increase_percent: float = 1.0,
) -> dict[str, Any]:
    reference_checks = _validate_result(reference, physical_gpu)
    candidate_checks = _validate_result(candidate, physical_gpu)
    ref_rows = reference.get("segment_results", [])
    candidate_rows = candidate.get("segment_results", [])
    same_windows = (
        isinstance(ref_rows, list)
        and isinstance(candidate_rows, list)
        and len(ref_rows) == EXPECTED_SEGMENTS
        and len(candidate_rows) == EXPECTED_SEGMENTS
        and all(
            isinstance(ref, Mapping)
            and isinstance(cur, Mapping)
            and ref.get("input_sha256") == cur.get("input_sha256")
            for ref, cur in zip(ref_rows, candidate_rows, strict=True)
        )
    )

    relative_change: float | None = None
    metrics_available = _finite_positive(reference.get("perplexity")) and _finite_positive(
        candidate.get("perplexity")
    )
    if metrics_available:
        relative_change = (
            candidate["perplexity"] / reference["perplexity"] - 1.0
        ) * 100.0

    checks = {
        "reference_protocol": all(reference_checks.values()),
        "candidate_protocol": all(candidate_checks.values()),
        "same_token_windows": same_windows,
        "ppl_increase_within_limit": (
            relative_change is not None and relative_change <= max_ppl_increase_percent
        ),
    }
    return {
        "gate": "TFQC-Gate-0A2-QuaRot-short-WikiText2-validation-PPL",
        "passed": all(checks.values()),
        "thresholds": {
            "max_relative_ppl_increase_percent": max_ppl_increase_percent,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "tokens": EXPECTED_TOKENS,
            "dtype": "bfloat16",
            "physical_gpu": physical_gpu,
        },
        "checks": checks,
        "reference_checks": reference_checks,
        "candidate_checks": candidate_checks,
        "metrics": {
            "reference_ppl": reference.get("perplexity"),
            "candidate_ppl": candidate.get("perplexity"),
            "relative_ppl_change_percent": relative_change,
        },
        "scope_limit": (
            "This is a short validation-split screen for the already exported BF16 QuaRot model. "
            "It does not reverse the failed Gate-0A1 logits-equivalence result, establish full-corpus "
            "quality, evaluate W3, or validate TFQC training or novelty."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--candidate-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="0")
    parser.add_argument("--max-ppl-increase-percent", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference = json.loads(args.reference_result.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_result.read_text(encoding="utf-8"))
    result = evaluate_pair_results(
        reference,
        candidate,
        physical_gpu=args.physical_gpu,
        max_ppl_increase_percent=args.max_ppl_increase_percent,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
