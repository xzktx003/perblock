"""Diagnostic cross-fold sensitivity for incumbent-dominance certificates.

This audit deliberately does not change the production runner.  It splits the
already-recorded incumbent validation folds into calibration and decision
folds, then reports whether the dominance ordering is stable.  It is a
diagnostic, not a new held-out guarantee: no candidate is constructed and no
quality metric is read.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain an object")
    return payload


def _records(result: Mapping[str, Any], block: int) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    for record in result.get("records", []):
        for row in record.get("blocks", []):
            if int(row["block"]) == int(block):
                rows.append((int(row["fold"]), float(row["nll_gain"])))
    return sorted(rows)


def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) <= 1:
        return mean, math.inf
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance / len(values))


def audit_crossfold(
    *,
    selector: Mapping[str, Any],
    result: Mapping[str, Any],
    observed_block: int,
    target_blocks: Sequence[int],
    confidence_z: float = 1.0,
) -> dict[str, Any]:
    observed = _records(result, observed_block)
    intervals = selector["intervals"]
    output: dict[str, Any] = {
        "observed_block": int(observed_block),
        "fold_count": len(observed),
        "valid_splits": [],
        "invalid_reason": None,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
    }
    if len(observed) < 4:
        output["invalid_reason"] = (
            "at least four incumbent folds are required to keep two calibration "
            "and two decision folds independent"
        )
        return output

    values = [value for _, value in observed]
    proxy = float(intervals[str(observed_block)]["proxy_mean"])
    indices = range(len(values))
    for calibration_indices in itertools.combinations(indices, 2):
        calibration_set = set(calibration_indices)
        decision_indices = [index for index in indices if index not in calibration_set]
        calibration_values = [values[index] for index in calibration_indices]
        decision_values = [values[index] for index in decision_indices]
        slope = max(sum(calibration_values) / len(calibration_values) / proxy, 0.0)
        residual_radius = max(
            abs(value - slope * proxy) for value in calibration_values
        )
        decision_mean, decision_se = _mean_se(decision_values)
        incumbent_lcb = decision_mean - confidence_z * decision_se
        target_rows: list[dict[str, Any]] = []
        for target in target_blocks:
            proxy_ucb = float(intervals[str(target)]["proxy_ucb"])
            benefit_upper = slope * proxy_ucb + residual_radius
            target_rows.append(
                {
                    "block": int(target),
                    "benefit_upper_bound": benefit_upper,
                    "incumbent_lcb": incumbent_lcb,
                    "skip_under_dominance": bool(
                        math.isfinite(incumbent_lcb)
                        and benefit_upper <= incumbent_lcb
                    ),
                }
            )
        output["valid_splits"].append(
            {
                "calibration_folds": [observed[index][0] for index in calibration_indices],
                "decision_folds": [observed[index][0] for index in decision_indices],
                "proxy_slope": slope,
                "residual_radius": residual_radius,
                "incumbent_lcb": incumbent_lcb,
                "targets": target_rows,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--observed-block", type=int, required=True)
    parser.add_argument("--target-blocks", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selector = _load(args.selector)
    result = _load(args.result)
    targets = [int(value) for value in args.target_blocks.split(",") if value]
    payload = {
        "method": "RAUBA-dominance-crossfold-sensitivity-v1",
        "selector": str(args.selector.resolve()),
        "result": str(args.result.resolve()),
        "selection_frozen_before_quality": True,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "audit": audit_crossfold(
            selector=selector,
            result=result,
            observed_block=args.observed_block,
            target_blocks=targets,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "written", "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
