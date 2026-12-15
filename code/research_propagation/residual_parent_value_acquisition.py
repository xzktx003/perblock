"""Rank expensive parent candidates by residual value after cheap W3 moves.

This is a research gate, not a certified upper bound on a trained parent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def residual_parent_value_scores(
    ideal_repair_proxy: dict[int, float], cheap_action_gain: dict[int, float]
) -> dict[int, float]:
    """Return ``max(0, ideal-repair proxy - cheap finite-action gain)`` per block.

    Both inputs are first-order quantities measured on the same frozen anchor
    context. This difference is only a candidate-acquisition heuristic; it is
    not a guarantee of the gain attainable by a 50-step parent optimizer.
    """

    if set(ideal_repair_proxy) != set(cheap_action_gain):
        raise ValueError("ideal and cheap-action block sets must match")
    result: dict[int, float] = {}
    for block in sorted(ideal_repair_proxy):
        ideal = float(ideal_repair_proxy[block])
        cheap = float(cheap_action_gain[block])
        if not math.isfinite(ideal) or ideal < 0:
            raise ValueError(f"ideal repair proxy must be finite and nonnegative: {block}")
        if not math.isfinite(cheap):
            raise ValueError(f"cheap action gain must be finite: {block}")
        result[block] = max(0.0, ideal - max(0.0, cheap))
    return result


def _top_k(rows: list[dict[str, Any]], key: str, count: int) -> list[int]:
    if count < 0 or count > len(rows):
        raise ValueError("top-k count is outside the row set")
    return [int(row["block"]) for row in sorted(rows, key=lambda row: (-float(row[key]), int(row["block"])))[:count]]


def _rauba_top_k(rows: list[dict[str, Any]], count: int) -> list[int]:
    """Recreate the RAUBA core-plus-one-reachable-exception rule at budget K."""

    if count < 0 or count > len(rows):
        raise ValueError("top-k count is outside the row set")
    if count == 0:
        return []
    core = _top_k(rows, "repair_upper_bound_mean", count - 1)
    core_set = set(core)
    remainder = [row for row in rows if int(row["block"]) not in core_set]
    exception = _top_k(remainder, "acquisition_score", 1)
    return sorted(core + exception)


def build_acquisition_report(
    probe: dict[str, Any],
    repair: dict[str, Any],
    oracle: dict[str, Any],
    parent_selection: dict[str, Any],
    budgets: list[int],
) -> dict[str, Any]:
    """Combine frozen probe/action receipts and retrospective parent labels."""

    rows = probe.get("summary")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe has no per-block summary")
    candidate_blocks = sorted(map(int, probe.get("selected_blocks", [])))
    if not candidate_blocks:
        raise ValueError("probe has no frozen candidate block set")
    by_block = {int(row["block"]): row for row in rows}
    if len(by_block) != len(rows):
        raise ValueError("probe contains duplicate block rows")
    if any(block not in by_block for block in candidate_blocks):
        raise ValueError("frozen candidate set is absent from probe summary")

    joint_rows = repair.get("scores", {}).get("joint")
    if not isinstance(joint_rows, list):
        raise ValueError("repair receipt is missing joint action scores")
    cheap_gain = {block: 0.0 for block in candidate_blocks}
    for row in joint_rows:
        block = int(row["block"])
        if block in cheap_gain:
            gain = float(row["task_predicted_gain"])
            if not math.isfinite(gain):
                raise ValueError(f"nonfinite joint gain for block {block}")
            cheap_gain[block] += gain
    ideal_proxy = {block: float(by_block[block]["repair_upper_bound_mean"]) for block in candidate_blocks}
    residual = residual_parent_value_scores(ideal_proxy, cheap_gain)
    parent_gains = {int(block): float(gain) for block, gain in oracle["oracle_gains"].items()}
    if not set(candidate_blocks).issubset(parent_gains):
        raise ValueError("historical oracle is missing a candidate block")
    accepted = sorted(map(int, parent_selection.get("accepted_blocks", [])))

    result: dict[str, Any] = {
        "method": "residual-parent-value-screen-v0",
        "candidate_universe": candidate_blocks,
        "formula": "max(0, repair_upper_bound_mean - max(0, summed_joint_task_predicted_gain))",
        "warning": (
            "heuristic only: this score is not a certified bound on the utility of a trained parent; "
            "parent utilities below are historical retrospective labels and must not drive selection"
        ),
        "block_scores": {
            str(block): {
                "ideal_repair_proxy": ideal_proxy[block],
                "cheap_action_gain": cheap_gain[block],
                "residual_parent_value": residual[block],
                "historical_parent_utility": parent_gains[block],
            }
            for block in candidate_blocks
        },
        "budgets": {},
        "retrospective_only": True,
    }
    for count in budgets:
        if count <= 0 or count > len(candidate_blocks):
            raise ValueError("each budget must be positive and no larger than candidate set")
        rpv_selected = sorted(candidate_blocks, key=lambda block: (-residual[block], block))[:count]
        controls = {
            "residual_parent_value": rpv_selected,
            "RIUB": _top_k(rows, "repair_upper_bound_mean", count),
            "local_error": _top_k(rows, "reconstruction_norm_mean", count),
            "RAUBA_core_plus_exception": _rauba_top_k(rows, count),
        }
        result["budgets"][str(count)] = {
            name: {
                "selected_blocks": selected,
                "retrospective_parent_utility_sum": sum(parent_gains[b] for b in selected),
                "captured_historical_accepts": len(set(selected) & set(accepted)),
                "historical_accepts": accepted,
            }
            for name, selected in controls.items()
        }
    return result


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--repair", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--parent-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 6])
    args = parser.parse_args()
    payload = build_acquisition_report(
        _read(args.probe),
        _read(args.repair),
        _read(args.oracle),
        _read(args.parent_selection),
        args.budgets,
    )
    payload["input_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("probe", args.probe),
            ("repair", args.repair),
            ("oracle", args.oracle),
            ("parent_selection", args.parent_selection),
        )
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(payload["budgets"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
