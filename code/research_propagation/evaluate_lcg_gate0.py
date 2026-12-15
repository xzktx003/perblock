#!/usr/bin/env python3
"""CPU-only retrospective kill-test for a frozen LCG probe."""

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


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _rank_metrics(scores: dict[int, float], gains: dict[int, float], budget: int) -> dict[str, Any]:
    blocks = sorted(scores)
    ranking = sorted(blocks, key=lambda block: (-scores[block], block))
    return metrics_for_ranking(
        ranking,
        [scores[block] for block in blocks],
        gains,
        k=budget,
        block_order=blocks,
    )


def evaluate(
    probe: dict[str, Any],
    oracle: Any,
    *,
    budget: int,
    legacy_probe: dict[str, Any] | None = None,
    historical_accepted: list[int] | None = None,
    baseline_probe_seconds: float = 85.34504772908986,
    baseline_generation_seconds: float = 233.2650993000716,
    baseline_budget: int = 11,
    required_total_reduction: float = 0.20,
) -> dict[str, Any]:
    if probe.get("validation_or_test_input") is not None:
        raise ValueError("Gate-0 probe must not read validation/test input")
    if probe.get("audit", {}).get("optimizer_updates_executed") != 0:
        raise ValueError("Gate-0 is statistics-only and must not execute optimizer updates")
    summary = rows_by_block(probe.get("summary", []), name="LCG probe")
    oracle_rows = rows_by_block(extract_oracle_rows(oracle), name="oracle")
    gains = {block: infer_gain(row) for block, row in oracle_rows.items()}
    blocks = validate_universe(summary, gains)
    if budget <= 0 or budget > len(blocks):
        raise ValueError("budget must be between one and the number of blocks")

    scores: dict[str, dict[int, float]] = {
        "lcg": {block: float(row["lcg_acquisition_score"]) for block, row in summary.items()},
        "riub": {block: float(row["repair_upper_bound_mean"]) for block, row in summary.items()},
        "local_error": {block: float(row["local_error_mse"]) for block, row in summary.items()},
        "v37_matched_pile_wiki": {block: float(row["v37_acquisition_score"]) for block, row in summary.items()},
    }
    metrics = {name: _rank_metrics(score_by_block, gains, budget) for name, score_by_block in scores.items()}
    if legacy_probe is not None:
        legacy_rows = rows_by_block(legacy_probe.get("summary", []), name="legacy V37 probe")
        if set(legacy_rows) != set(blocks):
            raise ValueError("legacy V37 and LCG block universes differ")
        legacy_scores = {
            block: float(row.get("acquisition_score", row.get("aligned_descent_mean")))
            for block, row in legacy_rows.items()
        }
        metrics["v37_historical_wikitext"] = _rank_metrics(legacy_scores, gains, budget)

    selected = sorted(map(int, probe.get("selected_blocks", [])))
    lcg_top = sorted(sorted(blocks, key=lambda block: (-scores["lcg"][block], block))[:budget])
    accepted = sorted(historical_accepted or [])
    parent_seconds = baseline_generation_seconds / baseline_budget
    old_total = baseline_probe_seconds + baseline_generation_seconds
    new_total = float(probe["cost"]["elapsed_seconds"]) + budget * parent_seconds
    reduction = 1.0 - new_total / old_total
    control_names = ["riub", "local_error", "v37_matched_pile_wiki"]
    control_metrics = {name: metrics[name] for name in control_names}
    all_solver_success = all(bool(row.get("lcg_solver_success")) for row in summary.values())
    finite_statistics = all(
        math.isfinite(float(row[key]))
        for row in summary.values()
        for key in (
            "lcg_acquisition_score",
            "lcg_mean_gain",
            "lcg_standard_error",
            "repair_upper_bound_mean",
            "local_error_mse",
            "v37_acquisition_score",
        )
    ) and all(
        math.isfinite(float(value))
        for row in summary.values()
        for key in ("lcg_selected_direction_weights", "lcg_segment_gains")
        for value in row[key]
    )
    checks = {
        "selected_set_matches_frozen_top_k": selected == lcg_top,
        "selected_budget_is_exact": len(selected) == budget and len(set(selected)) == budget,
        "all_qwen4_known_cirs_accepts_retained": set(accepted).issubset(selected),
        "lcg_utility_strictly_exceeds_riub_and_local_error_and_v37": all(
            metrics["lcg"]["selected_utility"] > control_metrics[name]["selected_utility"] + 1e-12
            for name in control_names
        ),
        "lcg_selection_differs_from_all_matched_controls": all(
            selected != control_metrics[name]["selected_blocks"] for name in control_names
        ),
        "solver_success_for_every_block": all_solver_success,
        "all_scored_statistics_are_finite": finite_statistics,
        "screen_plus_selected_generation_is_20pct_cheaper": reduction >= required_total_reduction,
        "probe_is_update_and_checkpoint_free": (
            probe["audit"]["optimizer_updates_executed"] == 0
            and probe["audit"]["ephemeral_quantizer_updates_executed"] == 0
            and not probe["audit"]["model_checkpoint_written"]
        ),
    }
    return {
        "model": probe["source"],
        "method": probe["method"],
        "budget": budget,
        "selected_blocks": selected,
        "historical_accepted_blocks_used_only_after_freeze": accepted,
        "metrics": metrics,
        "cost_projection": {
            "baseline_probe_seconds": baseline_probe_seconds,
            "baseline_candidate_generation_seconds": baseline_generation_seconds,
            "baseline_candidate_budget": baseline_budget,
            "historical_seconds_per_parent": parent_seconds,
            "lcg_probe_seconds": probe["cost"]["elapsed_seconds"],
            "lcg_selected_parent_generation_seconds_projected": budget * parent_seconds,
            "baseline_total_probe_plus_parent_generation_seconds": old_total,
            "lcg_total_probe_plus_parent_generation_seconds_projected": new_total,
            "total_cost_reduction_projected": reduction,
            "projection_excludes_cirs_and_final_evaluation": True,
        },
        "checks": checks,
        "gate0_passed": all(checks.values()),
        "interpretation": ("retrospective acquisition kill-test only; passing does not establish final-model quality"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--legacy-probe", type=Path)
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-accepted", default="4,10")
    parser.add_argument("--baseline-probe-seconds", type=float, default=85.34504772908986)
    parser.add_argument("--baseline-generation-seconds", type=float, default=233.2650993000716)
    parser.add_argument("--baseline-budget", type=int, default=11)
    parser.add_argument("--required-total-reduction", type=float, default=0.20)
    args = parser.parse_args()
    accepted = [int(value) for value in args.historical_accepted.split(",") if value]
    result = evaluate(
        load_json(args.probe),
        load_json(args.oracle),
        budget=args.budget,
        legacy_probe=load_json(args.legacy_probe) if args.legacy_probe else None,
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
