"""Select the smallest train-only CPC prefix with an exclusion certificate.

The ordinary CPC selector keeps every lower-confidence Pareto point.  That is
safe as a containment heuristic but makes the budget look like a fixed tuning
choice.  This selector turns the same train-only intervals into a *minimal
certificate*: a block outside the chosen prefix must either be lower-bound
dominated by a chosen block, or have a PPL-proxy upper bound below the weakest
chosen PPL lower bound.  The smallest prefix for which every remaining block
has one of those explanations is frozen for exact TCAP.

The certificate is intentionally a screening statement, not a deployment
guarantee.  It consumes no held-out/test quality, candidate checkpoint, or
post-selection field; exact TCAP and CIRS remain mandatory downstream gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

from research_propagation.select_confidence_pareto_cover_lazytcap import select as select_cpc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strictly_dominates(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    return (
        a["ppl_lower"] >= b["ppl_lower"]
        and a["capability_lower"] >= b["capability_lower"]
        and (
            a["ppl_lower"] > b["ppl_lower"]
            or a["capability_lower"] > b["capability_lower"]
        )
    )


def _explanation(
    block: int,
    selected: list[int],
    intervals: Mapping[int, Mapping[str, float]],
) -> dict[str, Any] | None:
    if not selected:
        return None
    witnesses = [
        candidate
        for candidate in selected
        if _strictly_dominates(intervals[candidate], intervals[block])
    ]
    if witnesses:
        return {
            "reason": "strict_lower_bound_dominance",
            "witness_blocks": witnesses,
        }
    weakest_ppl_lower = min(intervals[candidate]["ppl_lower"] for candidate in selected)
    if intervals[block]["ppl_upper"] < weakest_ppl_lower:
        return {
            "reason": "ppl_upper_below_selected_lower_floor",
            "witness_blocks": list(selected),
            "selected_ppl_lower_floor": weakest_ppl_lower,
        }
    return None


def select(
    probe: Mapping[str, Any],
    *,
    exact_k: int = 1,
    confidence_z: float = 1.96,
    uncertainty_penalty: float = 0.25,
    epsilon: float = 0.10,
    depth_strata: int = 4,
) -> dict[str, Any]:
    """Return a minimal CPC prefix justified only by train-probe bounds."""

    if exact_k <= 0:
        raise ValueError("exact_k must be positive")
    if probe.get("quality_metrics_read", False) is not False:
        raise ValueError("certificate selector consumed quality metrics")
    if probe.get("heldout_or_test_read", False) is not False:
        raise ValueError("certificate selector is not train-only")
    # Run CPC with an unconstrained budget to obtain the deterministic
    # lower-confidence frontier order.  This call performs the train-only
    # audit and is the sole source of the intervals used below.
    full = select_cpc(
        probe,
        exact_k=exact_k,
        min_budget=exact_k,
        max_budget=len(probe.get("scores", [])),
        confidence_z=confidence_z,
        uncertainty_penalty=uncertainty_penalty,
        epsilon=epsilon,
        coverage_threshold=1.0,
        depth_strata=depth_strata,
    )
    intervals = {int(block): value for block, value in full["intervals"].items()}
    order: list[int] = []
    for row in full.get("coverage_trace", []):
        block = int(row["block"])
        if block not in order:
            order.append(block)
    if len(order) < len(intervals):
        # The base selector normally emits the complete frontier before its
        # greedy completion.  A deterministic fallback keeps the certificate
        # total if a future selector changes that implementation detail.
        order.extend(block for block in sorted(intervals) if block not in order)

    minimality: list[dict[str, Any]] = []
    selected: list[int] | None = None
    final_explanations: dict[str, Any] = {}
    for prefix_len in range(1, len(order) + 1):
        prefix = order[:prefix_len]
        if prefix_len < exact_k:
            unexplained = sorted(block for block in intervals if block not in prefix)
            minimality.append(
                {
                    "prefix_length": prefix_len,
                    "prefix_blocks": prefix,
                    "unexplained_blocks": unexplained,
                    "certificate_passed": False,
                    "reason": "below_exact_k",
                }
            )
            continue
        explanations: dict[str, Any] = {}
        unexplained: list[int] = []
        for block in sorted(intervals):
            if block in prefix:
                continue
            explanation = _explanation(block, prefix, intervals)
            if explanation is None:
                unexplained.append(block)
            else:
                explanations[str(block)] = explanation
        passed = not unexplained
        minimality.append(
            {
                "prefix_length": prefix_len,
                "prefix_blocks": prefix,
                "unexplained_blocks": unexplained,
                "certificate_passed": passed,
            }
        )
        if passed:
            selected = prefix
            final_explanations = explanations
            break

    if selected is None:
        raise RuntimeError("train-only CPC certificate could not explain the full block pool")

    return {
        # The certificate is defined by the CPC frontier prefix and the two
        # exclusion rules below; epsilon only parameterizes the inherited CPC
        # ordering and is therefore not part of the method name.
        "method": "RAUBA-CPC-Minimal-Certificate-TCAP-Synth",
        "selector_audit_version": "cpc-minimal-certificate-train-only-v1",
        "selected_blocks": sorted(selected),
        "selected_order": selected,
        "exact_k": exact_k,
        "shortlist_budget": len(selected),
        "confidence_z": confidence_z,
        "uncertainty_penalty": uncertainty_penalty,
        "epsilon": epsilon,
        "certificate_rule": {
            "prefix_order": "CPC lower-confidence Pareto frontier order",
            "exclusion": "strict lower-bound dominance OR ppl_upper < min(selected ppl_lower)",
            "objective": "smallest prefix that explains every unselected block",
        },
        "base_cpc_method": full["method"],
        "base_pareto_front": full["pareto_front"],
        "intervals": full["intervals"],
        "rank_views": full["rank_views"],
        "minimality_audit": minimality,
        "exclusion_audit": final_explanations,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_exists_at_freeze": False,
        "proxy_is_not_deployment_decision": True,
        "certificate_is_not_cirs": True,
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=1)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--uncertainty-penalty", type=float, default=0.25)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--depth-strata", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(
        probe,
        exact_k=args.exact_k,
        confidence_z=args.confidence_z,
        uncertainty_penalty=args.uncertainty_penalty,
        epsilon=args.epsilon,
        depth_strata=args.depth_strata,
    )
    result.update(
        {
            "probe": str(probe_path),
            "probe_sha256": _sha256(probe_path),
            "screening_elapsed_seconds": float(probe.get("timing", {}).get("elapsed_seconds", 0.0)),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_blocks": result["selected_blocks"],
                "shortlist_budget": result["shortlist_budget"],
            }
        )
    )


if __name__ == "__main__":
    main()
