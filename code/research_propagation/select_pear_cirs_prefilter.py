"""Freeze a train-only Predictive Empirical Acceptance-Risk shortlist.

PEAR-CIRS targets the failure mode exposed by structural rank fusion: a block
can look structurally promising while its reachable events are too uncertain
or too boundary-heavy to survive a downstream CIRS gate.  For each block we
therefore keep three train-only views:

* signed event gain, the directional benefit estimate;
* bounded directional efficiency, signed gain divided by the finite event
  upper bound; and
* event safety, one minus the blocked-event fraction.

The selector geometric-rank-fuses the three views.  The efficiency term
prevents a large but poorly resolved upper-bound mass from dominating, while
the safety term is a proxy for the margin/flip fragility that CIRS checks
after exact candidate construction.  This is an acquisition prior only:
exact TCAP and the held-out CIRS gate remain the deployment decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

from research_propagation.select_rank_fusion_tcap_prefilter import (
    _finite,
    _train_only_audit,
)


METHOD = "RAUBA-PEAR-CIRS-event-acceptance-risk-TCAP-Synth"
AUDIT_VERSION = "pear-cirs-train-only-v1"
EPS = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rank(values: Mapping[int, float]) -> dict[int, float]:
    ordered = sorted(values, key=lambda block: (-values[block], block))
    denominator = float(len(ordered))
    return {block: (len(ordered) - position) / denominator for position, block in enumerate(ordered)}


def _row_value(row: Mapping[str, Any], key: str, *, block: int, default: float | None = None) -> float:
    value = row.get(key, default)
    if value is None:
        raise ValueError(f"PEAR-CIRS probe row {block} lacks {key}")
    return _finite(value, name=f"scores[{block}].{key}")


def _event_count(row: Mapping[str, Any], key: str, *, block: int, module_key: str) -> float:
    """Read a block event count, falling back to module-level samples."""

    if key in row:
        return _row_value(row, key, block=block)
    modules = row.get("modules")
    if isinstance(modules, list) and modules:
        values = [_finite(module.get(module_key, 0.0), name=f"scores[{block}].modules.{module_key}") for module in modules]
        return sum(values)
    return 0.0


def _event_upper_bound(row: Mapping[str, Any], *, block: int) -> float:
    """Use the packed-event bound or an equivalent confidence interval width."""

    if "event_gain_upper_bound" in row:
        return _row_value(row, "event_gain_upper_bound", block=block)
    if "upper_confidence_bound" in row:
        return abs(_row_value(row, "upper_confidence_bound", block=block))
    if "standard_error" in row:
        score = _row_value(row, "score", block=block)
        standard_error = _row_value(row, "standard_error", block=block)
        if standard_error < 0.0:
            raise ValueError(f"scores[{block}].standard_error must be non-negative")
        return abs(score) + 1.96 * standard_error
    raise ValueError(f"PEAR-CIRS probe row {block} lacks an event upper bound or confidence interval")


def select(probe: Mapping[str, Any], *, shortlist_size: int = 8) -> dict[str, Any]:
    """Select a fixed PEAR-CIRS train-only shortlist."""

    _train_only_audit(probe)
    if shortlist_size <= 0:
        raise ValueError("shortlist_size must be positive")
    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty score rows")

    by_block: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("score rows must be mappings")
        block = int(row.get("block", -1))
        if block in by_block or block < 0:
            raise ValueError(f"invalid or duplicate block {block}")
        by_block[block] = row
    blocks = sorted(by_block)
    if blocks != list(range(len(blocks))):
        raise ValueError("PEAR-CIRS expects contiguous decoder block scores")
    if shortlist_size > len(blocks):
        raise ValueError("shortlist_size exceeds decoder depth")

    signed_gain: dict[int, float] = {}
    efficiency: dict[int, float] = {}
    safety: dict[int, float] = {}
    diagnostics: dict[int, dict[str, float]] = {}
    for block in blocks:
        row = by_block[block]
        gain = _row_value(row, "score", block=block)
        upper = _event_upper_bound(row, block=block)
        if upper < 0.0:
            raise ValueError(f"scores[{block}].event_gain_upper_bound must be non-negative")
        blocked = _event_count(row, "blocked_events", block=block, module_key="sampled_blocked_events")
        potential = _event_count(row, "potential_events", block=block, module_key="sampled_potential_events")
        if blocked < 0.0 or potential < 0.0 or blocked > potential + EPS:
            raise ValueError(f"invalid event counts for block {block}")
        safe = 1.0 - (blocked / max(potential, 1.0))
        signed_gain[block] = gain
        efficiency[block] = gain / max(upper, EPS)
        safety[block] = min(1.0, max(0.0, safe))
        diagnostics[block] = {
            "signed_event_gain": gain,
            "event_gain_upper_bound": upper,
            "directional_efficiency": efficiency[block],
            "blocked_events": blocked,
            "potential_events": potential,
            "event_safety": safety[block],
        }

    rank_views = {
        "signed_event_gain": _rank(signed_gain),
        "directional_efficiency": _rank(efficiency),
        "event_safety": _rank(safety),
    }
    fused = {
        block: math.prod(rank_views[name][block] for name in rank_views) ** (1.0 / len(rank_views))
        for block in blocks
    }
    ranked = sorted(
        (
            {
                "block": block,
                "pear_score": fused[block],
                "signed_gain_rank": rank_views["signed_event_gain"][block],
                "efficiency_rank": rank_views["directional_efficiency"][block],
                "safety_rank": rank_views["event_safety"][block],
                **diagnostics[block],
            }
            for block in blocks
        ),
        key=lambda row: (-row["pear_score"], row["block"]),
    )
    selected = ranked[:shortlist_size]
    return {
        "method": METHOD,
        "selector_audit_version": AUDIT_VERSION,
        "forbidden_posthoc_key_scan": True,
        "selected_blocks": [int(row["block"]) for row in selected],
        "shortlist_size": int(shortlist_size),
        "rank_views": ["signed_event_gain", "directional_efficiency", "event_safety"],
        "formula": "geometric_mean(rank(signed_gain), rank(signed_gain/event_upper_bound), rank(1-blocked_events/max(potential_events,1)))",
        "rank_formula": "equal-weight geometric rank fusion; ties by block id",
        "ranked_blocks": ranked,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_exists_at_freeze": False,
        "candidate_parent_models": 0,
        "exact_downstream_gate": "TCAP-Synth followed by the formal CIRS held-out gate",
        "proxy_is_not_deployment_decision": True,
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shortlist-size", type=int, default=8)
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
            "screening_elapsed_seconds": float(
                probe.get("timing", {}).get("elapsed_seconds", 0.0)
            ),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": result["selected_blocks"], "shortlist_size": result["shortlist_size"]}))


if __name__ == "__main__":
    main()
