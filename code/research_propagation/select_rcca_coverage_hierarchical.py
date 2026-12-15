"""Risk-gated submodular coverage acquisition for RAUBA.

The existing RCCA-ACE composition filters a queue and preserves a single
benefit ranking.  This selector keeps the RCCA candidate-free risk gate, but
chooses the final fixed-budget queue from a larger train-only coverage order.
The coverage order is produced before candidate construction and is based on
fold/feature sign, quantile, and depth atoms.  Thus a low-risk block can be
chosen for complementary evidence instead of merely being the next scalar
score item.

The method is a deterministic composition, not a held-out guarantee:
RCCA rejection remains conditional on its structural proxy assumption and the
coverage objective only has the usual monotone-submodular greedy rationale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_propagation.select_risk_budgeted_coverage_acquisition import _assert_train_only


METHOD = "RAUBA-RCCA-risk-gated-submodular-coverage-v1"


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


def _risk_intervals(selector: Mapping[str, Any]) -> tuple[set[int], dict[int, dict[str, Any]]]:
    raw = selector.get("intervals")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("RCCA selector must contain intervals")
    eligible: set[int] = set()
    intervals: dict[int, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(value, Mapping):
            raise ValueError("RCCA interval must be an object")
        block = int(key)
        if "precertificate_rejected" not in value:
            raise ValueError("RCCA interval lacks explicit precertificate_rejected")
        row = dict(value)
        intervals[block] = row
        if not bool(row["precertificate_rejected"]):
            eligible.add(block)
    return eligible, intervals


def _ordered_unique(values: Sequence[int]) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        block = int(value)
        if block not in seen:
            result.append(block)
            seen.add(block)
    return result


def _coverage_trace(selector: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    trace = selector.get("coverage_objective_trace")
    if not isinstance(trace, list):
        raise ValueError("coverage selector lacks coverage_objective_trace")
    result: dict[int, dict[str, Any]] = {}
    for row in trace:
        if not isinstance(row, Mapping) or "block" not in row:
            raise ValueError("coverage trace rows must contain block")
        block = int(row["block"])
        if block in result:
            raise ValueError(f"coverage trace repeats block {block}")
        result[block] = dict(row)
    return result


def select(
    coverage_selector: Mapping[str, Any],
    risk_selector: Mapping[str, Any],
    *,
    soft_budget: int | None = None,
    hard_budget: int | None = None,
) -> dict[str, Any]:
    """Compose a risk gate with a fixed-budget coverage queue."""

    _check_selector(coverage_selector, "coverage selector")
    _check_selector(risk_selector, "RCCA selector")
    eligible, intervals = _risk_intervals(risk_selector)
    trace = _coverage_trace(coverage_selector)
    coverage_order = _ordered_unique([int(block) for block in coverage_selector["ordered_acquisition_queue"]])
    if not coverage_order:
        raise ValueError("coverage queue is empty")
    default_soft = int(coverage_selector.get("soft_max_generate", coverage_selector.get("soft_budget", 1)))
    default_hard = int(coverage_selector.get("hard_max_generate", coverage_selector.get("hard_budget", len(coverage_order))))
    soft = default_soft if soft_budget is None else int(soft_budget)
    hard = default_hard if hard_budget is None else int(hard_budget)
    if soft <= 0 or hard < soft:
        raise ValueError("require hard_budget >= soft_budget > 0")

    # The coverage selector may look farther ahead than the final generation
    # budget.  Filter that deterministic order by the RCCA eligible set, then
    # complete from the RCCA order without ever re-admitting a rejected block.
    queue = [block for block in coverage_order if block in eligible][:hard]
    rcca_order = _ordered_unique([int(block) for block in risk_selector["ordered_acquisition_queue"]])
    rcca_order.extend(block for block in sorted(eligible) if block not in rcca_order)
    for block in rcca_order:
        if len(queue) >= hard:
            break
        if block in eligible and block not in queue:
            queue.append(block)
    initial = queue[: min(soft, len(queue))]
    reserve = queue[len(initial) :]
    rejected = sorted(block for block, row in intervals.items() if bool(row["precertificate_rejected"]))
    coverage_shortfall = max(0, hard - len(queue))
    queue_trace = []
    for index, block in enumerate(queue, start=1):
        risk_row = intervals[block]
        cov_row = trace.get(block, {})
        queue_trace.append(
            {
                "step": index,
                "block": block,
                "stage": "coverage_exploitation" if index <= len(initial) else "coverage_reserve",
                "marginal_coverage": cov_row.get("marginal_coverage"),
                "coverage_gain_per_cost": cov_row.get("marginal_gain_per_cost"),
                "rcca_net_benefit_ucb": risk_row.get("net_benefit_ucb"),
                "rcca_precertificate_rejected": False,
            }
        )
    return {
        "method": METHOD,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "depth": max(max(intervals, default=-1), max(coverage_order, default=-1)) + 1,
        "soft_max_generate": soft,
        "hard_max_generate": hard,
        "ordered_acquisition_queue": queue,
        "candidate_budget": len(queue),
        "initial_exploitation_blocks": initial,
        "reserved_exploration_blocks": reserve,
        "rcca_screened_out_blocks": rejected,
        "rcca_eligible_blocks": sorted(eligible),
        "screening": {
            "available_block_count": len(intervals),
            "screened_out_block_count": len(rejected),
            "eligible_block_count": len(eligible),
            "queue_shortfall": coverage_shortfall,
            "anchor_fallback_if_queue_empty": not bool(queue),
        },
        "intervals": {
            str(block): {
                "proxy_mean": _finite(row.get("proxy_mean", 0.0), f"proxy_mean[{block}]"),
                "proxy_lcb": _finite(row.get("proxy_lcb", 0.0), f"proxy_lcb[{block}]"),
                "proxy_ucb": _finite(row.get("proxy_ucb", 0.0), f"proxy_ucb[{block}]"),
                "risk_adjusted_lcb": row.get("risk_adjusted_lcb"),
                "risk_adjusted_ucb": row.get("risk_adjusted_ucb"),
                "net_benefit_ucb": row.get("net_benefit_ucb"),
                "precertificate_rejected": bool(row["precertificate_rejected"]),
            }
            for block, row in intervals.items()
        },
        "coverage_contract": {
            "objective": "greedy monotone submodular fold/feature/depth atom coverage within RCCA eligible set",
            "coverage_order_source": coverage_selector.get("method"),
            "risk_gate_source": risk_selector.get("method"),
            "coverage_lookahead_budget": len(coverage_order),
            "conditional_rejection": "RCCA proxy upper-bound assumption remains required",
            "authoritative_gate": "exact validation/CIRS after the queue is frozen",
            "non_guarantee": "not an unconditional held-out PPL or accuracy guarantee",
        },
        "provenance": {
            "coverage_selector_method": coverage_selector.get("method"),
            "risk_selector_method": risk_selector.get("method"),
            "coverage_selector_sha256": coverage_selector.get("input_sha256", coverage_selector.get("input_path_sha256")),
            "risk_selector_sha256": risk_selector.get("input_probe_sha256", risk_selector.get("source_probe_sha256")),
        },
        "coverage_trace": queue_trace,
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
    print(json.dumps({"queue": result["ordered_acquisition_queue"], "screened_out": len(result["rcca_screened_out_blocks"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
