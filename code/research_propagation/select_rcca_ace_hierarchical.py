"""Compose a train-only RCCA screen with the RC2A-ACE adaptive queue.

The two-stage policy is deliberately explicit:

1. RCCA removes blocks whose structural risk-adjusted upper benefit is not
   positive.  This gate runs before any candidate is materialised.
2. RC2A-ACE orders the surviving blocks into an exploitation prefix and an
   uncertainty/residual reserve.  The existing exact runner may stop after a
   positive validation-fold certificate.

The composition is not a held-out guarantee.  It is a candidate-acquisition
policy whose safe-rejection claim remains conditional on the RCCA proxy
upper-bound assumption; exact validation and CIRS remain authoritative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_risk_budgeted_coverage_acquisition import (  # noqa: E402
    _assert_train_only,
)


METHOD = "RAUBA-RCCA-ACE-hierarchical-v1"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _risk_eligible(risk_selector: Mapping[str, Any]) -> tuple[set[int], dict[int, dict[str, Any]]]:
    raw_intervals = risk_selector.get("intervals")
    if not isinstance(raw_intervals, Mapping):
        raise ValueError("RCCA selector is missing intervals")
    intervals: dict[int, dict[str, Any]] = {}
    eligible: set[int] = set()
    for key, value in raw_intervals.items():
        if not isinstance(value, Mapping):
            raise ValueError("RCCA interval must be an object")
        block = int(key)
        row = dict(value)
        rejected = bool(row.get("precertificate_rejected"))
        # Require an explicit decision field: silently treating a legacy
        # selector without the risk certificate as eligible would invalidate
        # the candidate-free screening claim.
        if "precertificate_rejected" not in row:
            raise ValueError("RCCA interval lacks precertificate_rejected")
        intervals[block] = row
        if not rejected:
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


def select(
    ace_selector: Mapping[str, Any],
    risk_selector: Mapping[str, Any],
    *,
    soft_budget: int | None = None,
    hard_budget: int | None = None,
) -> dict[str, Any]:
    """Build the hierarchical queue without reading quality/held-out data."""

    _check_selector(ace_selector, "ACE selector")
    _check_selector(risk_selector, "RCCA selector")
    eligible, risk_intervals = _risk_eligible(risk_selector)
    ace_queue = _ordered_unique([int(block) for block in ace_selector["ordered_acquisition_queue"]])
    if not ace_queue:
        raise ValueError("ACE queue is empty")
    ace_soft = int(ace_selector.get("soft_max_generate", 0))
    ace_hard = int(ace_selector.get("hard_max_generate", len(ace_queue)))
    soft = ace_soft if soft_budget is None else int(soft_budget)
    hard = ace_hard if hard_budget is None else int(hard_budget)
    if soft <= 0 or hard < soft:
        raise ValueError("require hard_budget >= soft_budget > 0")

    # Preserve ACE's deterministic order among risk-eligible blocks.  The
    # RCCA stage only removes blocks; it cannot introduce a block outside the
    # already frozen ACE queue.  If the queue is short, the anchor is the
    # documented fallback rather than silently relaxing the risk gate.
    eligible_ace = [block for block in ace_queue if block in eligible]
    if len(eligible_ace) < min(hard, len(eligible)):
        # A risk selector may have a wider eligible set than the ACE queue.
        # Append its risk-adjusted order only when it is still train-only.
        risk_order = _ordered_unique([int(block) for block in risk_selector["ordered_acquisition_queue"]])
        eligible_ace.extend(block for block in risk_order if block in eligible and block not in eligible_ace)
    queue = eligible_ace[: min(hard, len(eligible_ace))]
    initial = queue[: min(soft, len(queue))]
    reserve = queue[len(initial) :]
    risk_rejected = sorted(
        block for block, row in risk_intervals.items() if bool(row.get("precertificate_rejected"))
    )
    queue_set = set(queue)
    trace = []
    for index, block in enumerate(queue, start=1):
        risk_row = risk_intervals.get(block, {})
        trace.append(
            {
                "step": index,
                "block": block,
                "stage": "exploitation" if index <= len(initial) else "exploration_reserve",
                "rcca_net_benefit_ucb": risk_row.get("net_benefit_ucb"),
                "rcca_precertificate_rejected": False,
                "source": "ace_order_intersected_with_rcca_eligible_set",
            }
        )
    depth = max(max(risk_intervals, default=-1), max(ace_queue, default=-1)) + 1
    return {
        "method": METHOD,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "depth": depth,
        "soft_max_generate": soft,
        "hard_max_generate": hard,
        "ordered_acquisition_queue": queue,
        "candidate_budget": len(queue),
        "initial_exploitation_blocks": initial,
        "reserved_exploration_blocks": reserve,
        "rcca_screened_out_blocks": risk_rejected,
        "rcca_eligible_blocks": sorted(eligible),
        "rcca_eligible_queue_blocks": sorted(queue_set),
        # The exact runner consumes these train-only proxy intervals for its
        # certificate audit.  Keep the full RCCA interval map, including
        # screened-out blocks, so the freeze manifest is self-contained.
        "intervals": {
            str(block): {
                "proxy_mean": _finite(row.get("proxy_mean", 0.0), f"proxy_mean[{block}]"),
                "proxy_lcb": _finite(row.get("proxy_lcb", 0.0), f"proxy_lcb[{block}]"),
                "proxy_ucb": _finite(row.get("proxy_ucb", 0.0), f"proxy_ucb[{block}]"),
                "risk_adjusted_lcb": row.get("risk_adjusted_lcb"),
                "risk_adjusted_ucb": row.get("risk_adjusted_ucb"),
                "net_benefit_ucb": row.get("net_benefit_ucb"),
                "precertificate_rejected": bool(row.get("precertificate_rejected")),
            }
            for block, row in risk_intervals.items()
        },
        "screening": {
            "available_block_count": len(risk_intervals),
            "screened_out_block_count": len(risk_rejected),
            "eligible_block_count": len(eligible),
            "queue_shortfall": max(0, hard - len(queue)),
            "anchor_fallback_if_queue_empty": not bool(queue),
        },
        "adaptive_stop": {
            "rule": "after the ACE exploitation prefix, stop on a strict positive exact train-fold LCB",
            "quality_metrics_used": False,
            "heldout_or_test_used": False,
        },
        "hierarchical_contract": {
            "stage_1": "RCCA train-only risk-adjusted net-benefit upper bound screens candidates before construction",
            "stage_2": "RC2A-ACE exploitation prefix plus residual/uncertainty reserve orders survivors",
            "conditional_rejection": "RCCA safety depends on its structural risk proxy upper-bound assumption",
            "authoritative_gate": "exact validation and post-freeze CIRS",
            "non_guarantee": "not an unconditional held-out PPL or accuracy guarantee",
        },
        "provenance": {
            "ace_method": ace_selector.get("method"),
            "rcca_method": risk_selector.get("method"),
            "ace_source_probe_sha256": ace_selector.get("input_probe_sha256", ace_selector.get("source_probe_sha256")),
            "rcca_source_probe_sha256": risk_selector.get("input_probe_sha256", risk_selector.get("source_probe_sha256")),
        },
        "coverage_trace": trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ace-selector", type=Path, required=True)
    parser.add_argument("--rcca-selector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-budget", type=int, default=None)
    parser.add_argument("--hard-budget", type=int, default=None)
    args = parser.parse_args()
    ace = _load(args.ace_selector)
    rcca = _load(args.rcca_selector)
    payload = select(ace, rcca, soft_budget=args.soft_budget, hard_budget=args.hard_budget)
    payload["input_ace_selector"] = str(args.ace_selector.resolve())
    payload["input_ace_selector_sha256"] = _sha256(args.ace_selector)
    payload["input_rcca_selector"] = str(args.rcca_selector.resolve())
    payload["input_rcca_selector_sha256"] = _sha256(args.rcca_selector)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ordered_acquisition_queue": payload["ordered_acquisition_queue"],
                "rcca_screened_out": len(payload["rcca_screened_out_blocks"]),
                "candidate_budget": payload["candidate_budget"],
            }
        )
    )


if __name__ == "__main__":
    main()
