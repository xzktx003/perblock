"""Confidence-Pareto Cover (CPC) shortlist selection for lazy TCAP.

The selector addresses a failure mode of scalar rank fusion: a block that is
useful for preserving downstream capability can be different from a block that
is useful for reducing reconstruction/PPL error.  Instead of choosing one
fixed weighted sum, CPC builds two train-only proxy objectives and selects a
small epsilon-Pareto cover.  Confidence widths are subtracted before the cover
is built, so uncertain blocks cannot dominate solely because of a noisy point
estimate.

The implementation deliberately consumes only the DCEP-Sketch train probe.
It does not read quality metrics, held-out/test fields, or materialise any
candidate checkpoint.  The returned budget is adaptive in ``[min_budget,
max_budget]`` and is capped by the exact TCAP budget.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from research_propagation.select_confidence_bounded_lazy_tcap import (
    _depth_bin,
    _finite,
    _rank,
    _validate_train_probe,
)


EPS = 1e-12


def _normalise(values: Mapping[int, float]) -> dict[int, float]:
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= EPS:
        return {block: 0.5 for block in values}
    return {block: (value - lo) / (hi - lo) for block, value in values.items()}


def _weighted_mean(values: list[dict[int, float]], weights: list[float]) -> dict[int, float]:
    total = sum(weights)
    if total <= 0:
        raise ValueError("objective weights must contain a positive value")
    blocks = values[0].keys()
    return {
        block: sum(weight * view[block] for view, weight in zip(values, weights)) / total
        for block in blocks
    }


def _dominates(a: tuple[float, float], b: tuple[float, float], *, strict: bool = True) -> bool:
    ge = a[0] >= b[0] and a[1] >= b[1]
    if not ge:
        return False
    return (a[0] > b[0] or a[1] > b[1]) if strict else True


def _pareto_front(points: Mapping[int, tuple[float, float]]) -> list[int]:
    front: list[int] = []
    for block, point in points.items():
        if any(_dominates(other, point) for other_block, other in points.items() if other_block != block):
            continue
        front.append(block)
    return sorted(front)


def select(
    probe: Mapping[str, Any],
    *,
    exact_k: int = 4,
    min_budget: int = 4,
    max_budget: int = 8,
    confidence_z: float = 1.96,
    uncertainty_penalty: float = 0.25,
    epsilon: float = 0.10,
    coverage_threshold: float = 0.90,
    depth_strata: int = 4,
) -> dict[str, Any]:
    """Return an adaptive train-only epsilon-Pareto cover.

    ``ppl`` combines local reconstruction risk, the RIUB-style residual
    transport proxy, and a source-anchor response magnitude (the V37-style
    train proxy). ``capability`` combines optimistic/conservative DCEP bounds
    with a *stability* view (the inverse local risk). The exact coefficients
    are objective definitions (0.45/0.35/0.20), not a tunable final scalar;
    the cover, not a weighted sum, makes the final selection.
    """

    _validate_train_probe(probe)
    if exact_k <= 0 or min_budget < exact_k or max_budget < min_budget:
        raise ValueError("require max_budget >= min_budget >= exact_k > 0")
    if confidence_z <= 0 or uncertainty_penalty < 0 or epsilon < 0:
        raise ValueError("confidence_z must be positive; penalties must be non-negative")
    if not 0 < coverage_threshold <= 1:
        raise ValueError("coverage_threshold must lie in (0, 1]")
    if depth_strata <= 0:
        raise ValueError("depth_strata must be positive")

    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty score rows")
    by_block: dict[int, dict[str, float]] = {}
    for row in rows:
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate block {block}")
        score = _finite(row["score"], name=f"score[{block}]")
        se = _finite(row["standard_error"], name=f"standard_error[{block}]")
        if se < 0:
            raise ValueError(f"standard_error[{block}] must be non-negative")
        by_block[block] = {"score": score, "se": se}
    blocks = sorted(by_block)
    depth = max(blocks) + 1
    if blocks != list(range(depth)):
        raise ValueError("CPC selector expects contiguous decoder block scores")
    if max_budget > len(blocks):
        max_budget = len(blocks)
    if min_budget > max_budget:
        raise ValueError("min_budget exceeds available blocks")

    def array_view(name: str, *, absolute: bool = False) -> dict[int, float]:
        raw = probe.get(name)
        if not isinstance(raw, list) or len(raw) < depth:
            raise ValueError(f"probe must contain {name} for every block")
        result = {}
        for block in blocks:
            value = _finite(raw[block], name=f"{name}[{block}]")
            result[block] = abs(value) if absolute else value
        return result

    score = {block: row["score"] for block, row in by_block.items()}
    se = {block: row["se"] for block, row in by_block.items()}
    ucb = {block: score[block] + confidence_z * se[block] for block in blocks}
    lcb = {block: score[block] - confidence_z * se[block] for block in blocks}
    response = array_view("block_linear_displacement_gain", absolute=True)
    residual = array_view("residual_norm", absolute=True)
    cotangent = array_view("cotangent_norm", absolute=True)
    riub = {block: residual[block] * cotangent[block] for block in blocks}

    # Rank views remove scale sensitivity across the heterogeneous proxies.
    rank_lcb = _rank(lcb)
    rank_ucb = _rank(ucb)
    rank_response = _rank(response)
    rank_residual = _rank(residual)
    rank_riub = _rank(riub)
    rank_stability = _rank({block: 1.0 / (1.0 + residual[block]) for block in blocks})
    ppl_point = _weighted_mean([rank_residual, rank_riub, rank_response], [0.45, 0.35, 0.20])
    capability_point = _weighted_mean([rank_ucb, rank_lcb, rank_stability], [0.45, 0.35, 0.20])

    # Convert the DCEP standard error to a conservative objective width.  The
    # normalisation is explicit in the manifest and only uses train-probe rows.
    se_norm = _normalise(se)
    width = {block: min(1.0, uncertainty_penalty * (0.25 + se_norm[block])) for block in blocks}
    ppl_lower = {block: ppl_point[block] - width[block] for block in blocks}
    ppl_upper = {block: ppl_point[block] + width[block] for block in blocks}
    cap_lower = {block: capability_point[block] - width[block] for block in blocks}
    cap_upper = {block: capability_point[block] + width[block] for block in blocks}
    lower_points = {block: (ppl_lower[block], cap_lower[block]) for block in blocks}
    pareto = _pareto_front(lower_points)

    strata = {_depth_bin(block, depth, depth_strata) for block in blocks}
    selected: list[int] = []
    covered: set[int] = set()
    trace: list[dict[str, Any]] = []

    def covers(candidate: int, target: int) -> bool:
        return (
            ppl_lower[candidate] + epsilon >= ppl_lower[target]
            and cap_lower[candidate] + epsilon >= cap_lower[target]
        )

    def add(block: int, reason: str, gain: int) -> None:
        selected.append(block)
        for target in blocks:
            if covers(block, target):
                covered.add(target)
        trace.append(
            {
                "step": len(selected),
                "block": block,
                "reason": reason,
                "newly_covered_blocks": gain,
                "ppl_lower": ppl_lower[block],
                "capability_lower": cap_lower[block],
                "uncertainty_width": width[block],
                "depth_bin": _depth_bin(block, depth, depth_strata),
            }
        )

    # Seed with the complete lower-confidence Pareto frontier first.  This is
    # the defining difference from scalar rank fusion: a depth representative
    # may supplement the frontier, but it cannot displace a non-dominated
    # trade-off when the minimum exact budget is tight.
    frontier_order = sorted(
        pareto,
        key=lambda block: (ppl_lower[block] + cap_lower[block], ppl_lower[block], -block),
        reverse=True,
    )
    for block in frontier_order:
        if len(selected) >= max_budget:
            break
        gain = sum(1 for target in blocks if target not in covered and covers(block, target))
        add(block, "pareto_front_seed", gain)

    # If the frontier is smaller than the minimum exact budget, add structural
    # depth representatives.  These are explicitly secondary and never
    # replace a non-dominated point.
    seeds: list[tuple[int, str]] = []
    seeds.append((max(blocks, key=lambda block: (ppl_lower[block], -block)), "ppl_extreme"))
    seeds.append((max(blocks, key=lambda block: (cap_lower[block], -block)), "capability_extreme"))
    for depth_bin in sorted(strata):
        candidates = [block for block in blocks if _depth_bin(block, depth, depth_strata) == depth_bin]
        seeds.append((max(candidates, key=lambda block: (ppl_lower[block] + cap_lower[block], -block)), f"depth_{depth_bin}"))
    for block, reason in seeds:
        if len(selected) >= min_budget or block in selected:
            continue
        gain = sum(1 for target in blocks if target not in covered and covers(block, target))
        add(block, reason, gain)

    while len(selected) < max_budget:
        coverage = len(covered) / len(blocks)
        if len(selected) >= min_budget and coverage >= coverage_threshold:
            break
        candidates = [block for block in blocks if block not in selected]
        if not candidates:
            break
        scored: list[tuple[float, int, int]] = []
        for candidate in candidates:
            gain = sum(1 for target in blocks if target not in covered and covers(candidate, target))
            new_stratum = int(_depth_bin(candidate, depth, depth_strata) not in {_depth_bin(x, depth, depth_strata) for x in selected})
            frontier_bonus = int(candidate in pareto)
            value = gain + 0.25 * new_stratum + 0.10 * frontier_bonus
            scored.append((value, gain, candidate))
        _, gain, candidate = max(scored, key=lambda item: (item[0], item[1], -item[2]))
        add(candidate, "coverage_greedy", gain)

    if len(selected) < min_budget:
        raise RuntimeError("adaptive CPC cover failed to reach min_budget")
    selected = sorted(set(selected))
    if len(selected) < exact_k:
        raise RuntimeError("adaptive CPC cover is smaller than exact_k")
    return {
        "method": "Confidence-Pareto Cover Lazy TCAP (CPC-LazyTCAP)",
        "selected_blocks": selected,
        "exact_k": exact_k,
        "min_budget": min_budget,
        "max_budget": max_budget,
        "shortlist_budget": len(selected),
        "confidence_z": confidence_z,
        "uncertainty_penalty": uncertainty_penalty,
        "epsilon": epsilon,
        "coverage_threshold": coverage_threshold,
        "objective_formula": {
            "ppl": "0.45*rank(abs(residual_norm)) + 0.35*rank(residual_norm*cotangent_norm) + 0.20*rank(abs(block_linear_displacement_gain))",
            "capability": "0.45*rank(UCB) + 0.35*rank(LCB) + 0.20*rank(1/(1+residual_norm))",
            "interval": "lower=point-uncertainty_penalty*(0.25+normalized_train_SE)",
            "selection": "epsilon-Pareto cover with depth-stratum seeds and coverage-greedy completion",
        },
        "rank_views": {
            "lcb": rank_lcb,
            "ucb": rank_ucb,
            "context_response": rank_response,
            "local_error": rank_residual,
            "riub_proxy": rank_riub,
        },
        "intervals": {
            str(block): {
                "ppl_point": ppl_point[block],
                "ppl_lower": ppl_lower[block],
                "ppl_upper": ppl_upper[block],
                "capability_point": capability_point[block],
                "capability_lower": cap_lower[block],
                "capability_upper": cap_upper[block],
                "uncertainty_width": width[block],
            }
            for block in blocks
        },
        "pareto_front": pareto,
        "coverage_trace": trace,
        "covered_blocks": sorted(covered),
        "coverage_fraction": len(covered) / len(blocks),
        "adaptive_stop_reason": (
            "coverage_threshold_reached" if len(selected) < max_budget and len(covered) / len(blocks) >= coverage_threshold
            else "max_budget_reached"
        ),
        "selection_split": probe.get("input_audit", {}).get("selection_split", "train"),
        "heldout_or_test_read": False,
        "candidate_exists_at_freeze": False,
        "quality_metrics_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=4)
    parser.add_argument("--min-budget", type=int, default=4)
    parser.add_argument("--max-budget", type=int, default=8)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--uncertainty-penalty", type=float, default=0.25)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--coverage-threshold", type=float, default=0.90)
    parser.add_argument("--depth-strata", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    result = select(
        probe,
        exact_k=args.exact_k,
        min_budget=args.min_budget,
        max_budget=args.max_budget,
        confidence_z=args.confidence_z,
        uncertainty_penalty=args.uncertainty_penalty,
        epsilon=args.epsilon,
        coverage_threshold=args.coverage_threshold,
        depth_strata=args.depth_strata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
