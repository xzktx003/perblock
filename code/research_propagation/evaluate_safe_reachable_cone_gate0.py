#!/usr/bin/env python3
"""CPU-only, prospective Gate-0 checks for safe reachable parent acquisition."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _rank(summary: list[dict[str, Any]], score: str, *, lower_is_better: bool = False) -> list[int]:
    return [
        int(row["block"])
        for row in sorted(
            summary,
            key=lambda row: (
                float(row[score]) if lower_is_better else -float(row[score]),
                int(row["block"]),
            ),
        )
    ]


def evaluate(
    probe: dict[str, Any],
    *,
    maximum_budget: int = 4,
    maximum_positive_pool: int = 8,
    baseline_probe_seconds: float = 177.0013581123203,
    baseline_generation_seconds: float = 858.807084929198,
    baseline_budget: int = 11,
    required_total_reduction: float = 0.20,
    residual_tolerance: float = 1e-6,
) -> dict[str, Any]:
    if probe.get("validation_or_test_input") is not None:
        raise ValueError("Gate-0 probe must not read validation/test input")
    audit = probe.get("audit", {})
    if audit.get("optimizer_updates_executed") != 0:
        raise ValueError("Gate-0 must not execute parent optimizer updates")
    summary = probe.get("summary")
    if not isinstance(summary, list) or not summary:
        raise ValueError("probe must contain per-block summaries")

    block_ids = [int(row["block"]) for row in summary]
    if len(set(block_ids)) != len(block_ids):
        raise ValueError("probe contains duplicate block ids")
    budget = int(probe.get("configuration", {}).get("selected_count", maximum_budget))
    if maximum_budget <= 0 or budget <= 0 or budget > maximum_budget:
        raise ValueError("invalid candidate budget")

    positive_feasible = [
        row
        for row in summary
        if bool(row.get("safe_cone_feasible"))
        and float(row.get("safe_cone_score", float("nan"))) > 0.0
    ]
    ranking = sorted(
        positive_feasible,
        key=lambda row: (-float(row["safe_cone_score"]), int(row["block"])),
    )
    expected = [int(row["block"]) for row in ranking[:budget]]
    selected = list(map(int, probe.get("selected_blocks", [])))

    controls = {
        "riub": _rank(summary, "repair_upper_bound_mean")[:budget],
        "local_error": _rank(summary, "local_error_mse", lower_is_better=True)[:budget],
        "lcg": _rank(summary, "lcg_acquisition_score")[:budget],
        "v37": _rank(summary, "v37_acquisition_score")[:budget],
    }
    safe_numeric_fields = (
        "safe_cone_score",
        "safe_cone_mean_gain",
        "safe_cone_standard_error",
        "repair_upper_bound_mean",
        "local_error_mse",
        "lcg_acquisition_score",
        "v37_acquisition_score",
    )
    finite = True
    solver_success = True
    residuals_satisfied = True
    for row in summary:
        solver_success = solver_success and bool(row.get("safe_cone_solver_success"))
        finite = finite and all(math.isfinite(float(row.get(key, float("nan")))) for key in safe_numeric_fields)
        for key in (
            "safe_cone_weights",
            "safe_cone_segment_gains",
            "safe_cone_segment_direction_gains",
            "safe_cone_base_task_deltas",
            "safe_cone_constraint_residuals",
        ):
            finite = finite and all(
                math.isfinite(float(value))
                for item in row.get(key, [])
                for value in (item if isinstance(item, list) else [item])
            )
        row_residuals = [float(value) for value in row.get("safe_cone_constraint_residuals", [])]
        if bool(row.get("safe_cone_feasible")):
            residuals_satisfied = residuals_satisfied and bool(row_residuals)
            residuals_satisfied = residuals_satisfied and all(
                value <= residual_tolerance for value in row_residuals
            )

    selected_rows = [row for row in summary if int(row["block"]) in set(selected)]
    selected_safe = all(
        bool(row.get("safe_cone_feasible"))
        and float(row["safe_cone_score"]) > 0.0
        and all(
            float(value) <= residual_tolerance
            for value in row.get("safe_cone_constraint_residuals", [])
        )
        for row in selected_rows
    ) and len(selected_rows) == len(selected)

    baseline_total = baseline_probe_seconds + baseline_generation_seconds
    historical_parent_seconds = baseline_generation_seconds / baseline_budget
    projected_total = float(probe["cost"]["elapsed_seconds"]) + len(selected) * historical_parent_seconds
    reduction = 1.0 - projected_total / baseline_total
    checks = {
        "selection_matches_frozen_positive_safe_cone_ranking": sorted(selected) == sorted(expected),
        "selected_nonempty_and_within_parent_budget": 0 < len(selected) <= maximum_budget,
        "positive_safe_pool_is_small_enough": 0 < len(positive_feasible) <= maximum_positive_pool,
        "all_block_solvers_succeeded": solver_success,
        "all_reported_values_are_finite": finite,
        "all_feasible_linearized_constraints_hold": residuals_satisfied and selected_safe,
        "selection_differs_from_each_same_probe_control": all(
            set(selected) != set(control) for control in controls.values()
        ),
        "probe_plus_projected_parents_save_at_least_20pct": reduction >= required_total_reduction,
        "probe_is_update_and_checkpoint_free": (
            audit.get("optimizer_updates_executed") == 0
            and audit.get("ephemeral_quantizer_updates_executed") == 0
            and not audit.get("model_checkpoint_written")
        ),
    }
    return {
        "model": probe.get("source"),
        "method": probe.get("method"),
        "budget": budget,
        "positive_feasible_pool_count": len(positive_feasible),
        "positive_feasible_pool_ranking": [int(row["block"]) for row in ranking],
        "selected_blocks": selected,
        "same_probe_controls": controls,
        "cost_projection": {
            "baseline_probe_seconds": baseline_probe_seconds,
            "baseline_parent_generation_seconds": baseline_generation_seconds,
            "baseline_parent_budget": baseline_budget,
            "historical_seconds_per_parent": historical_parent_seconds,
            "safe_cone_probe_seconds": probe["cost"]["elapsed_seconds"],
            "safe_cone_selected_parent_generation_seconds_projected": len(selected)
            * historical_parent_seconds,
            "baseline_total_seconds": baseline_total,
            "safe_cone_total_seconds_projected": projected_total,
            "projected_reduction": reduction,
            "projection_excludes_cirs_and_final_evaluation": True,
        },
        "checks": checks,
        "gate0_passed": all(checks.values()),
        "interpretation": (
            "a Gate-0 pass authorizes only the frozen parent-training pilot; it is not evidence of "
            "nonlinear safety, final-model quality, cross-model generalization, or ICLR-level novelty"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-budget", type=int, default=4)
    parser.add_argument("--maximum-positive-pool", type=int, default=8)
    parser.add_argument("--baseline-probe-seconds", type=float, default=177.0013581123203)
    parser.add_argument("--baseline-generation-seconds", type=float, default=858.807084929198)
    parser.add_argument("--baseline-budget", type=int, default=11)
    parser.add_argument("--required-total-reduction", type=float, default=0.20)
    args = parser.parse_args()
    result = evaluate(
        _load(args.probe),
        maximum_budget=args.maximum_budget,
        maximum_positive_pool=args.maximum_positive_pool,
        baseline_probe_seconds=args.baseline_probe_seconds,
        baseline_generation_seconds=args.baseline_generation_seconds,
        baseline_budget=args.baseline_budget,
        required_total_reduction=args.required_total_reduction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
