#!/usr/bin/env python3
"""CPU-only retrospective evaluation for a frozen PAFC acquisition probe."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from research_propagation.evaluate_acquisition_prediction import (
    extract_oracle_rows,
    infer_gain,
    metrics_for_ranking,
    rows_by_block,
    validate_universe,
)


def _load(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _metrics_for_score(
    score_by_block: dict[int, float],
    gains: dict[int, float],
    budget: int,
) -> dict[str, Any]:
    blocks = sorted(score_by_block)
    ranking = sorted(blocks, key=lambda block: (-score_by_block[block], block))
    return metrics_for_ranking(
        ranking,
        [score_by_block[block] for block in blocks],
        gains,
        k=budget,
        block_order=blocks,
    )


def evaluate(
    probe: dict[str, Any],
    oracle: Any,
    *,
    maximum_budget: int = 4,
    historical_accepted: list[int] | None = None,
    baseline_probe_seconds: float = 85.34504772908986,
    baseline_generation_seconds: float = 233.2650993000716,
    baseline_budget: int = 11,
    required_total_reduction: float = 0.20,
) -> dict[str, Any]:
    if probe.get("validation_or_test_input") is not None:
        raise ValueError("Gate-0 probe must not read validation/test input")
    audit = probe.get("audit", {})
    if audit.get("optimizer_updates_executed") != 0:
        raise ValueError("PAFC Gate-0 must not execute optimizer updates")
    summary = rows_by_block(probe.get("summary", []), name="PAFC probe")
    gains = {
        block: infer_gain(row)
        for block, row in rows_by_block(extract_oracle_rows(oracle), name="oracle").items()
    }
    blocks = validate_universe(summary, gains)
    feasible = {
        block: float(row["pafc_minimum_normalized_rms"])
        for block, row in summary.items()
        if bool(row.get("pafc_feasible_at_unit_trust"))
        and row.get("pafc_minimum_normalized_rms") is not None
    }
    pafc_ranking = sorted(feasible, key=lambda block: (feasible[block], block))
    selected = list(map(int, probe.get("selected_blocks", [])))
    budget = len(selected)
    if maximum_budget <= 0 or maximum_budget > len(blocks):
        raise ValueError("maximum budget must be between one and the block count")

    controls: dict[str, dict[int, float]] = {
        "riub": {block: float(row["repair_upper_bound_mean"]) for block, row in summary.items()},
        "local_error": {block: float(row["local_error_mse"]) for block, row in summary.items()},
        "lcg": {block: float(row["lcg_acquisition_score"]) for block, row in summary.items()},
        "v37_matched_context": {
            block: float(row["v37_acquisition_score"]) for block, row in summary.items()
        },
    }
    metrics: dict[str, dict[str, Any]] = {}
    if budget > 0:
        worst_feasible_score = -max(feasible.values(), default=0.0) - 1.0
        pafc_scores = {
            block: -feasible[block] if block in feasible else worst_feasible_score
            for block in blocks
        }
        metrics["pafc"] = _metrics_for_score(
            pafc_scores, gains, budget
        )
        metrics["pafc"]["selected_blocks"] = selected
        metrics["pafc"]["selection_order"] = pafc_ranking[:budget]
        for name, scores in controls.items():
            metrics[name] = _metrics_for_score(scores, gains, budget)

    accepted = sorted(historical_accepted or [])
    parent_seconds = baseline_generation_seconds / baseline_budget
    old_total = baseline_probe_seconds + baseline_generation_seconds
    new_total = float(probe["cost"]["elapsed_seconds"]) + budget * parent_seconds
    reduction = 1.0 - new_total / old_total
    expected_selected = pafc_ranking[:maximum_budget]
    all_solvers_succeeded = all(bool(row.get("pafc_solver_success")) for row in summary.values())
    finite_values = all(
        math.isfinite(float(row[key]))
        for row in summary.values()
        for key in (
            "lcg_acquisition_score",
            "repair_upper_bound_mean",
            "local_error_mse",
            "v37_acquisition_score",
        )
    ) and all(
        math.isfinite(float(value))
        for row in summary.values()
        for value in row.get("pafc_constraint_slack", [])
    ) and all(
        row.get("pafc_minimum_normalized_rms") is None
        or math.isfinite(float(row["pafc_minimum_normalized_rms"]))
        for row in summary.values()
    )
    checks = {
        "frozen_selection_matches_pafc_rule": sorted(selected) == sorted(expected_selected),
        "selected_nonempty_and_within_four_block_budget": 0 < budget <= maximum_budget,
        "all_historically_accepted_blocks_retained": set(accepted).issubset(selected),
        "pafc_utility_strictly_exceeds_riub_local_error_lcg_and_v37": budget > 0
        and all(
            metrics["pafc"]["selected_utility"] > metrics[name]["selected_utility"] + 1e-12
            for name in controls
        ),
        "selection_differs_from_every_matched_control": budget > 0
        and all(selected != metrics[name]["selected_blocks"] for name in controls),
        "no_more_than_eight_blocks_pass_certificate": len(feasible) <= 8,
        "all_block_solvers_succeeded": all_solvers_succeeded,
        "all_reported_values_are_finite": finite_values,
        "probe_plus_selected_generation_is_20pct_cheaper": reduction >= required_total_reduction,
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
        "maximum_budget": maximum_budget,
        "feasible_block_count": len(feasible),
        "feasible_blocks_sorted_by_required_rms": pafc_ranking,
        "selected_blocks": selected,
        "historical_accepted_blocks_used_after_selection_freeze": accepted,
        "metrics": metrics,
        "cost_projection": {
            "baseline_probe_seconds": baseline_probe_seconds,
            "baseline_candidate_generation_seconds": baseline_generation_seconds,
            "baseline_candidate_budget": baseline_budget,
            "historical_seconds_per_parent": parent_seconds,
            "pafc_probe_seconds": probe["cost"]["elapsed_seconds"],
            "pafc_selected_parent_generation_seconds_projected": budget * parent_seconds,
            "baseline_total_probe_plus_parent_generation_seconds": old_total,
            "pafc_total_probe_plus_parent_generation_seconds_projected": new_total,
            "total_cost_reduction_projected": reduction,
            "projection_excludes_cirs_and_final_evaluation": True,
        },
        "checks": checks,
        "gate0_passed": all(checks.values()),
        "interpretation": (
            "exploratory retrospective kill-test only: historical oracle outcomes were inspected "
            "in prior RAUBA analyses; passing is not independent confirmation or final-model evidence"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--maximum-budget", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-accepted", default="4,10")
    parser.add_argument("--baseline-probe-seconds", type=float, default=85.34504772908986)
    parser.add_argument("--baseline-generation-seconds", type=float, default=233.2650993000716)
    parser.add_argument("--baseline-budget", type=int, default=11)
    parser.add_argument("--required-total-reduction", type=float, default=0.20)
    args = parser.parse_args()
    accepted = [int(value) for value in args.historical_accepted.split(",") if value]
    result = evaluate(
        _load(args.probe),
        _load(args.oracle),
        maximum_budget=args.maximum_budget,
        historical_accepted=accepted,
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
