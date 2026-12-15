#!/usr/bin/env python3
"""Apply a sample-size-aware gate to a frozen CIRS proposal."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping


def paired_hoeffding_radius(bound: float, samples: int, delta: float) -> float:
    """One-sided radius for a paired difference in [-bound, bound]."""

    if bound <= 0 or samples <= 0:
        raise ValueError("bound and samples must be positive")
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0, 1)")
    return bound * math.sqrt(2.0 * math.log(1.0 / delta) / samples)


def _confident_tokens(risk: Mapping[str, float | int]) -> int:
    if "confident_tokens" in risk:
        count = int(risk["confident_tokens"])
        if count <= 0:
            raise ValueError("confident token count must be positive")
        return count
    flips = int(risk["confident_flips"])
    rate = float(risk["confident_flip_rate"])
    if flips == 0:
        raise ValueError(
            "zero flips cannot recover the confident-token denominator; "
            "regenerate the risk artifact with confident_tokens"
        )
    if rate <= 0:
        raise ValueError("positive flip count requires a positive flip rate")
    return round(flips / rate)


def finite_sample_screen_tolerances(
    risk: Mapping[str, float | int],
    *,
    confidence_delta: float,
    margin_cap: float,
) -> dict[str, float | int]:
    """Return screen-stage non-inferiority tolerances from its sample size.

    ``confidence_delta`` is the failure budget allocated to this stage. The
    remaining budget is split evenly between bounded margin and flip-rate
    differences, matching :func:`resolution_gate`'s union-bound convention.
    Callers that run multiple stages/lanes should allocate a family-wise delta
    across those comparisons before calling this helper.
    """

    tokens = int(risk["tokens"])
    confident_tokens = _confident_tokens(risk)
    component_delta = confidence_delta / 2.0
    margin_radius = paired_hoeffding_radius(margin_cap, tokens, component_delta)
    flip_rate_radius = paired_hoeffding_radius(1.0, confident_tokens, component_delta)
    return {
        "max_margin_violation_regression": margin_radius,
        "max_confident_flip_increase": math.floor(flip_rate_radius * confident_tokens),
        "margin_radius": margin_radius,
        "flip_rate_radius": flip_rate_radius,
        "tokens": tokens,
        "confident_tokens": confident_tokens,
        "stage_confidence": 1.0 - confidence_delta,
        "component_delta": component_delta,
    }


def resolution_gate(
    anchor: Mapping[str, float | int],
    proposal: Mapping[str, float | int],
    *,
    confidence_delta: float,
    margin_cap: float,
    min_nll_improvement: float,
) -> dict[str, object]:
    """Accept regressions smaller than the held-out sample's risk resolution."""

    # Split the failure budget between margin and flip bounds by a union bound.
    component_delta = confidence_delta / 2.0
    tokens = min(int(anchor["tokens"]), int(proposal["tokens"]))
    confident_tokens = min(_confident_tokens(anchor), _confident_tokens(proposal))
    margin_radius = paired_hoeffding_radius(margin_cap, tokens, component_delta)
    flip_rate_radius = paired_hoeffding_radius(1.0, confident_tokens, component_delta)
    nll_improvement = float(anchor["mean_nll"]) - float(proposal["mean_nll"])
    margin_regression = float(proposal["mean_margin_violation"]) - float(
        anchor["mean_margin_violation"]
    )
    flip_rate_regression = float(proposal["confident_flip_rate"]) - float(
        anchor["confident_flip_rate"]
    )
    upper_bounds = {
        "mean_margin_violation": margin_regression + margin_radius,
        "confident_flip_rate": flip_rate_regression + flip_rate_radius,
    }
    checks = {
        "nll": nll_improvement >= min_nll_improvement,
        "margin_within_resolution": margin_regression <= margin_radius,
        "flip_rate_within_resolution": flip_rate_regression <= flip_rate_radius,
    }
    return {
        "accepted": all(checks.values()),
        "checks": checks,
        "deltas": {
            "nll_improvement": nll_improvement,
            "mean_margin_violation": margin_regression,
            "confident_flip_rate": flip_rate_regression,
        },
        "resolution": {
            "confidence": 1.0 - confidence_delta,
            "union_bound_components": 2,
            "margin_radius": margin_radius,
            "flip_rate_radius": flip_rate_radius,
            "tokens": tokens,
            "confident_tokens": confident_tokens,
            "conditional_expected_regression_upper_bounds": upper_bounds,
            "worst_case_upper_bounds_when_accepted": {
                "mean_margin_violation": 2.0 * margin_radius,
                "confident_flip_rate": 2.0 * flip_rate_radius,
            },
        },
        "interpretation": (
            "for bounded adapted paired differences, the conditional Hoeffding-Azuma "
            "upper bound is empirical regression plus one radius; acceptance caps it "
            "at two radii and is not an absolute non-regression claim"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--confidence-delta", type=float, default=0.05)
    parser.add_argument("--margin-cap", type=float, default=4.0)
    parser.add_argument("--min-nll-improvement", type=float, default=1e-5)
    args = parser.parse_args()

    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    proposed = [int(index) for index in source["proposed_blocks"]]
    gate = resolution_gate(
        source["certification_anchor_risk"],
        source["certification_proposal_risk"],
        confidence_delta=args.confidence_delta,
        margin_cap=args.margin_cap,
        min_nll_improvement=args.min_nll_improvement,
    )
    accepted = proposed if proposed and gate["accepted"] else []
    result = {
        "method": "finite_resolution_counterfactual_interaction_risk",
        "anchor": source["anchor"],
        "candidate": source["candidate"],
        "source_selection": str(Path(args.input).resolve()),
        "proposed_blocks": proposed,
        "accepted_blocks": accepted,
        "gate": gate,
        "test_metrics_used": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
