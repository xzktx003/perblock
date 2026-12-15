"""Risk-constrained submodular coverage acquisition.

The unconstrained RCCA/coverage composition can use a diverse block whose
proxy utility is materially below the best remaining eligible block.  This
selector first freezes a *budget-matched utility-admissibility frontier* from
the top ``B`` RCCA blocks, then optimizes coverage only among blocks whose
train-only RCCA utility is at least ``rho`` times the lowest utility on that
fixed frontier.  If the coverage queue does not contain an admissible block,
the next admissible RCCA block is used.

The resulting policy is a constrained greedy rule, not an unconditional
quality guarantee.  RCCA rejection remains conditional on its structural
proxy assumption, while the utility floor prevents diversity from silently
overriding the risk score.  All inputs are checked as train-only before the
queue is emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_propagation.select_risk_budgeted_coverage_acquisition import _assert_train_only


METHOD = "RAUBA-RCCA-risk-constrained-coverage-v1"
EPS = 1e-12


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_selector(selector: Mapping[str, Any], name: str) -> None:
    _assert_train_only(dict(selector))
    if selector.get("method") is None:
        raise ValueError(f"{name} is missing method provenance")
    if not isinstance(selector.get("ordered_acquisition_queue"), list):
        raise ValueError(f"{name} is missing ordered_acquisition_queue")


def _ordered_unique(values: Sequence[int]) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        block = int(value)
        if block not in seen:
            result.append(block)
            seen.add(block)
    return result


def _risk_rows(selector: Mapping[str, Any]) -> tuple[set[int], dict[int, dict[str, Any]]]:
    raw = selector.get("intervals")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("RCCA selector must contain intervals")
    eligible: set[int] = set()
    intervals: dict[int, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(value, Mapping):
            raise ValueError("RCCA interval must be an object")
        block = int(key)
        row = dict(value)
        if "precertificate_rejected" not in row:
            raise ValueError("RCCA interval lacks explicit precertificate_rejected")
        intervals[block] = row
        if not bool(row["precertificate_rejected"]):
            eligible.add(block)
    return eligible, intervals


def _risk_score(row: Mapping[str, Any], block: int) -> float:
    # Prefer the score used by RCCA's rejection certificate.  The fallbacks
    # allow train-only legacy selectors to be audited without inventing a
    # held-out signal.
    for key in ("net_benefit_ucb", "risk_adjusted_ucb", "proxy_ucb", "proxy_mean"):
        value = row.get(key)
        if value is not None:
            return _finite(value, f"{key}[{block}]")
    raise ValueError(f"RCCA interval for block {block} has no utility score")


def _coverage_trace(selector: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    raw = selector.get("coverage_objective_trace")
    if raw is None:
        raw = selector.get("coverage_trace")
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise ValueError("coverage trace must be a list")
    result: dict[int, dict[str, Any]] = {}
    for row in raw:
        if not isinstance(row, Mapping) or "block" not in row:
            raise ValueError("coverage trace rows must contain block")
        block = int(row["block"])
        result[block] = dict(row)
    return result


def _coverage_key(
    block: int,
    *,
    marginal_coverage: float,
    trace: Mapping[int, Mapping[str, Any]],
    risk_scores: Mapping[int, float],
    order_index: Mapping[int, int],
) -> tuple[float, float, float, int]:
    row = trace.get(block, {})
    gain_per_cost = float(row.get("marginal_gain_per_cost", 0.0) or 0.0)
    return (
        _finite(marginal_coverage, f"marginal_coverage[{block}]"),
        _finite(gain_per_cost, f"marginal_gain_per_cost[{block}]"),
        _finite(risk_scores[block], f"risk_score[{block}]"),
        -int(order_index.get(block, 10**9)),
    )


def _atom_representation(
    selector: Mapping[str, Any],
) -> tuple[dict[int, dict[str, float]], dict[str, float]] | None:
    raw_atoms = selector.get("coverage_atoms")
    raw_weights = selector.get("coverage_atom_weights")
    if not isinstance(raw_atoms, Mapping) or not isinstance(raw_weights, Mapping):
        return None
    atoms: dict[int, dict[str, float]] = {}
    for key, value in raw_atoms.items():
        if not isinstance(value, Mapping):
            raise ValueError("coverage_atoms rows must be objects")
        block = int(key)
        atoms[block] = {
            str(atom): min(1.0, max(0.0, _finite(strength, f"coverage_atoms[{block}][{atom}]")))
            for atom, strength in value.items()
        }
    weights = {
        str(atom): max(0.0, _finite(weight, f"coverage_atom_weights[{atom}]"))
        for atom, weight in raw_weights.items()
    }
    if not weights:
        raise ValueError("coverage_atom_weights must not be empty")
    return atoms, weights


def _recomputed_marginal(
    block: int,
    selected: Sequence[int],
    atoms: Mapping[int, Mapping[str, float]],
    weights: Mapping[str, float],
) -> float:
    marginal = 0.0
    block_atoms = atoms.get(block, {})
    for atom, weight in weights.items():
        residual = 1.0
        for chosen in selected:
            residual *= 1.0 - min(1.0, max(0.0, float(atoms.get(chosen, {}).get(atom, 0.0))))
        coverage = min(1.0, max(0.0, float(block_atoms.get(atom, 0.0))))
        marginal += float(weight) * residual * coverage
    return marginal


def select(
    coverage_selector: Mapping[str, Any],
    risk_selector: Mapping[str, Any],
    *,
    soft_budget: int | None = None,
    hard_budget: int | None = None,
    risk_floor_ratio: float = 0.90,
) -> dict[str, Any]:
    """Select a coverage-diverse queue under a train-only RCCA utility floor."""

    _check_selector(coverage_selector, "coverage selector")
    _check_selector(risk_selector, "RCCA selector")
    rho = _finite(risk_floor_ratio, "risk_floor_ratio")
    if not 0.0 < rho <= 1.0:
        raise ValueError("risk_floor_ratio must lie in (0, 1]")
    eligible, intervals = _risk_rows(risk_selector)
    coverage_order = _ordered_unique([int(block) for block in coverage_selector["ordered_acquisition_queue"]])
    risk_order = _ordered_unique([int(block) for block in risk_selector["ordered_acquisition_queue"]])
    universe_order = _ordered_unique(coverage_order + risk_order + sorted(eligible))
    risk_scores = {block: _risk_score(intervals[block], block) for block in eligible}
    trace = _coverage_trace(coverage_selector)
    atom_representation = _atom_representation(coverage_selector)
    atom_map = None if atom_representation is None else atom_representation[0]
    atom_weights = None if atom_representation is None else atom_representation[1]
    order_index = {block: index for index, block in enumerate(universe_order)}
    default_soft = int(coverage_selector.get("soft_max_generate", coverage_selector.get("soft_budget", 1)))
    default_hard = int(coverage_selector.get("hard_max_generate", coverage_selector.get("hard_budget", len(universe_order))))
    soft = default_soft if soft_budget is None else int(soft_budget)
    hard = default_hard if hard_budget is None else int(hard_budget)
    if soft <= 0 or hard < soft:
        raise ValueError("require hard_budget >= soft_budget > 0")

    selected: list[int] = []
    remaining = set(eligible)
    # Anchor the frontier to the budget-matched RCCA baseline rather than to
    # the current maximum.  A moving floor would become vacuous after the
    # high-utility candidates are consumed and could re-admit a low-utility
    # block at the tail of a larger queue.
    baseline_order = [block for block in risk_order if block in eligible]
    baseline_order.extend(
        block
        for block in sorted(eligible, key=lambda value: (-risk_scores[value], value))
        if block not in baseline_order
    )
    baseline_frontier = baseline_order[: min(hard, len(baseline_order))]
    if not baseline_frontier:
        raise ValueError("RCCA risk frontier is empty")
    baseline_floor_reference = min(risk_scores[block] for block in baseline_frontier)
    frontier_floor = (
        baseline_floor_reference * rho
        if baseline_floor_reference >= 0.0
        else baseline_floor_reference * (2.0 - rho)
    )
    frontier_best = max(risk_scores[block] for block in baseline_frontier)
    selection_trace: list[dict[str, Any]] = []
    while remaining and len(selected) < hard:
        admissible = {
            block for block in remaining if risk_scores[block] + EPS >= frontier_floor
        }
        if not admissible:
            break
        coverage_admissible = [block for block in coverage_order if block in admissible]
        if coverage_admissible:
            block = max(
                coverage_admissible,
                key=lambda value: _coverage_key(
                    value,
                    marginal_coverage=(
                        _recomputed_marginal(value, selected, atom_map, atom_weights)
                        if atom_map is not None and atom_weights is not None
                        else float(
                            trace.get(value, {}).get(
                                "marginal_coverage",
                                trace.get(value, {}).get("coverage_gain", 0.0),
                            )
                            or 0.0
                        )
                    ),
                    trace=trace,
                    risk_scores=risk_scores,
                    order_index=order_index,
                ),
            )
            source = "coverage_within_risk_frontier"
        else:
            block = max(
                admissible,
                key=lambda value: (risk_scores[value], -order_index.get(value, 10**9)),
            )
            source = "rcca_fallback_within_risk_frontier"
        selected.append(block)
        remaining.remove(block)
        if atom_map is not None and atom_weights is not None:
            marginal = _recomputed_marginal(block, selected[:-1], atom_map, atom_weights)
            marginal_source = "recomputed_train_atom_map"
        else:
            marginal = float(
                trace.get(block, {}).get(
                    "marginal_coverage",
                    trace.get(block, {}).get("coverage_gain", 0.0),
                )
                or 0.0
            )
            marginal_source = "legacy_selector_trace"
        selection_trace.append(
            {
                "step": len(selected),
                "block": block,
                "risk_score": risk_scores[block],
                "risk_frontier_best": frontier_best,
                "risk_frontier_floor": frontier_floor,
                "risk_frontier_reference_blocks": baseline_frontier,
                "coverage_marginal": marginal,
                "coverage_marginal_source": marginal_source,
                "source": source,
            }
        )

    initial = selected[: min(soft, len(selected))]
    reserve = selected[len(initial) :]
    rejected = sorted(block for block, row in intervals.items() if bool(row["precertificate_rejected"]))
    return {
        "method": METHOD,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "depth": max(intervals, default=-1) + 1,
        "soft_max_generate": soft,
        "hard_max_generate": hard,
        "ordered_acquisition_queue": selected,
        "candidate_budget": len(selected),
        "initial_exploitation_blocks": initial,
        "reserved_exploration_blocks": reserve,
        "rcca_screened_out_blocks": rejected,
        "rcca_eligible_blocks": sorted(eligible),
        "screening": {
            "available_block_count": len(intervals),
            "screened_out_block_count": len(rejected),
            "eligible_block_count": len(eligible),
            "queue_shortfall": max(0, hard - len(selected)),
            "anchor_fallback_if_queue_empty": not bool(selected),
        },
        "intervals": {
            str(block): {
                "proxy_mean": row.get("proxy_mean"),
                "proxy_lcb": row.get("proxy_lcb"),
                "proxy_ucb": row.get("proxy_ucb"),
                "risk_adjusted_lcb": row.get("risk_adjusted_lcb"),
                "risk_adjusted_ucb": row.get("risk_adjusted_ucb"),
                "net_benefit_ucb": row.get("net_benefit_ucb"),
                "precertificate_rejected": bool(row["precertificate_rejected"]),
            }
            for block, row in intervals.items()
        },
        "risk_constrained_coverage_contract": {
            "objective": "budget-matched greedy coverage maximization subject to a fixed rho-admissible RCCA frontier",
            "risk_floor_ratio": rho,
            "frontier_reference": "lowest train-only RCCA utility among the budget-matched top-B baseline blocks",
            "frontier_reference_blocks": baseline_frontier,
            "frontier_floor": frontier_floor,
            "marginal_source": (
                "recomputed_train_atom_map"
                if atom_map is not None and atom_weights is not None
                else "legacy_selector_trace_compatibility"
            ),
            "coverage_source": coverage_selector.get("method"),
            "risk_source": risk_selector.get("method"),
            "conditional_rejection": "RCCA proxy upper-bound assumption remains required",
            "authoritative_gate": "exact validation/CIRS after queue freeze",
            "non_guarantee": "not an unconditional held-out PPL or accuracy guarantee",
        },
        "risk_constrained_selection_trace": selection_trace,
        "provenance": {
            "coverage_selector_method": coverage_selector.get("method"),
            "risk_selector_method": risk_selector.get("method"),
        },
    }


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-selector", type=Path, required=True)
    parser.add_argument("--rcca-selector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-budget", type=int, default=None)
    parser.add_argument("--hard-budget", type=int, default=None)
    parser.add_argument("--risk-floor-ratio", type=float, default=0.90)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    coverage_path = args.coverage_selector.resolve()
    risk_path = args.rcca_selector.resolve()
    result = select(
        _load(coverage_path),
        _load(risk_path),
        soft_budget=args.soft_budget,
        hard_budget=args.hard_budget,
        risk_floor_ratio=args.risk_floor_ratio,
    )
    result.update(
        {
            "input_coverage_selector": str(coverage_path),
            "input_coverage_selector_sha256": _sha256(coverage_path),
            "input_rcca_selector": str(risk_path),
            "input_rcca_selector_sha256": _sha256(risk_path),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"queue": result["ordered_acquisition_queue"], "risk_floor_ratio": args.risk_floor_ratio}, ensure_ascii=False))


if __name__ == "__main__":
    main()
