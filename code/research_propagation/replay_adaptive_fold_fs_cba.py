"""Replay an anytime, fold-sequential FS-CBA acquisition policy on CPU.

AFS-CBA is deliberately orthogonal to the block ranker.  The train-only
selector freezes an ordered queue first; this utility then *buys validation
folds one at a time* for the queue prefix.  A candidate is accepted once its
one-sided lower confidence bound is positive, rejected once its upper bound is
non-positive, and otherwise receives the next fold.  The replay never opens
quality or held-out metrics and never writes a candidate checkpoint.

The current probe format stores a four-fold result in one JSON artifact.  The
replay therefore reports ``fold_equivalent_cost`` rather than claiming that a
historical four-fold wall-clock run could literally be interrupted.  A future
GPU runner can use the trace as the schedule for independently materialized
folds.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_propagation.select_fs_cba_policy import (
    _assert_train_selector,
    _assert_validation_probe,
    _finite,
    _mean_se,
    _validation_rows,
)
from research_propagation.select_anchor_calibrated_fs_cba import build_certificate


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _ordered_fold_rows(rows: Sequence[Mapping[str, Any]], *, block: int) -> list[dict[str, Any]]:
    ordered = sorted(
        ({**row, "nll_gain": _finite(row["nll_gain"], f"nll_gain[{block}]")} for row in rows),
        key=lambda row: (int(row.get("fold", row.get("segment", 0))), int(row.get("segment", 0))),
    )
    folds = [int(row.get("fold", row.get("segment", index))) for index, row in enumerate(ordered)]
    if len(folds) != len(set(folds)):
        raise ValueError(f"block {block} contains duplicate validation folds")
    return ordered


def _decision(
    values: Sequence[float],
    *,
    min_folds: int,
    confidence_z: float,
    threshold: float,
    safety_margin_cap: float,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(values) < min_folds:
        return {
            "decision": "continue",
            "reason": "minimum_fold_evidence_not_reached",
            "fold_count": len(values),
        }
    mean, standard_error = _mean_se(values)
    lcb = mean - confidence_z * standard_error
    ucb = mean + confidence_z * standard_error
    optional = [
        _finite(row[key], key)
        for row in rows[: len(values)]
        for key in ("margin_violation_regression", "confident_flip_increase")
        if key in row
    ]
    safety = max(optional) if optional else None
    if safety is not None and safety > safety_margin_cap:
        decision = "reject"
        reason = "optional_safety_margin_exceeded"
    elif lcb > threshold:
        decision = "accept"
        reason = "lower_confidence_bound_above_threshold"
    elif ucb <= threshold:
        decision = "reject"
        reason = "upper_confidence_bound_at_or_below_threshold"
    else:
        decision = "continue"
        reason = "confidence_interval_overlaps_threshold"
    return {
        "decision": decision,
        "reason": reason,
        "fold_count": len(values),
        "mean_gain": mean,
        "standard_error": standard_error,
        "lower_confidence_bound": lcb,
        "upper_confidence_bound": ucb,
        "threshold": threshold,
        "confidence_z": confidence_z,
        "optional_safety_margin": safety,
    }


def _normalise_schedule(schedule: Sequence[int], *, max_folds: int, min_folds: int) -> list[int]:
    values = sorted({int(value) for value in schedule})
    if not values:
        raise ValueError("fold schedule must be non-empty")
    if any(value <= 0 or value > max_folds for value in values):
        raise ValueError(f"fold schedule must lie in [1, {max_folds}]")
    if min_folds < 2 or min_folds > max_folds:
        raise ValueError("min_folds must lie in [2, max_folds]")
    return values


def _prefix_probe(
    validation_probe: Mapping[str, Any],
    rows_by_block: Mapping[int, Sequence[Mapping[str, Any]]],
    observed_blocks: Sequence[int],
    fold_limits: Mapping[int, int],
) -> dict[str, Any]:
    """Build a validation-probe view containing only observed fold prefixes."""

    payload = copy.deepcopy(dict(validation_probe))
    max_fold = max((int(limit) for limit in fold_limits.values()), default=0)
    records: list[dict[str, Any]] = []
    for fold in range(max_fold):
        blocks: list[dict[str, Any]] = []
        for block in observed_blocks:
            limit = int(fold_limits[block])
            for row in rows_by_block[block]:
                row_fold = int(row.get("fold", row.get("segment", 0)))
                if row_fold == fold and row_fold < limit:
                    blocks.append(dict(row))
        if blocks:
            records.append({"segment": fold, "blocks": blocks})
    payload["records"] = records
    payload["selected_blocks"] = [int(block) for block in observed_blocks]
    return payload


def _certificate_summary(certificate: Mapping[str, Any]) -> dict[str, Any]:
    cert = certificate["certificate"]
    return {
        "stop": bool(cert["stop"]),
        "reason": cert["reason"],
        "accepted_blocks": [int(block) for block in certificate["accepted_blocks"]],
        "observed_validation_blocks": [
            int(block) for block in certificate["observed_validation_blocks"]
        ],
        "all_remaining_blocks_excluded": bool(cert["all_remaining_blocks_excluded"]),
        "max_unobserved_net_benefit_upper_bound": cert[
            "max_unobserved_net_benefit_upper_bound"
        ],
        "conformal_radius": cert["conformal_radius"],
        "cost_penalty": certificate["cost_model"]["cost_penalty"],
    }


def replay_adaptive_fold_certificate(
    train_selector: Mapping[str, Any],
    validation_probe: Mapping[str, Any],
    *,
    fold_schedule: Sequence[int] = (1, 2, 3, 4),
    min_folds: int = 2,
    confidence_z: float = 1.0,
    threshold: float = 0.0,
    safety_margin_cap: float = 0.0,
    max_relative_ppl_degradation: float = 0.01,
    candidate_cost_seconds: float | None = None,
) -> dict[str, Any]:
    """Replay sequential fold decisions and the complete AC-FS-CBA certificate."""

    _assert_train_selector(train_selector)
    _assert_validation_probe(validation_probe)
    confidence_z = _finite(confidence_z, "confidence_z")
    threshold = _finite(threshold, "threshold")
    safety_margin_cap = _finite(safety_margin_cap, "safety_margin_cap")
    max_relative_ppl_degradation = _finite(
        max_relative_ppl_degradation, "max_relative_ppl_degradation"
    )
    if max_relative_ppl_degradation < 0.0:
        raise ValueError("max_relative_ppl_degradation must be non-negative")
    if confidence_z < 0.0:
        raise ValueError("confidence_z must be non-negative")

    queue = [int(block) for block in train_selector["ordered_acquisition_queue"]]
    rows_by_block = {
        block: _ordered_fold_rows(rows, block=block)
        for block, rows in _validation_rows(validation_probe).items()
    }
    available = [len(rows_by_block[block]) for block in queue if block in rows_by_block]
    if not available:
        raise ValueError("validation probe contains no queued block")
    max_folds = max(available)
    schedule = _normalise_schedule(fold_schedule, max_folds=max_folds, min_folds=min_folds)
    historical_seconds = float(validation_probe.get("cost", {}).get("elapsed_seconds", 0.0))
    if historical_seconds <= 0.0:
        raise ValueError("validation probe must report a positive elapsed_seconds cost")
    if candidate_cost_seconds is None:
        candidate_cost_seconds = historical_seconds / max(1, len(rows_by_block))
    candidate_cost_seconds = _finite(candidate_cost_seconds, "candidate_cost_seconds")
    if candidate_cost_seconds <= 0.0:
        raise ValueError("candidate_cost_seconds must be positive")

    traces: list[dict[str, Any]] = []
    charged_fold_count = 0
    accepted_block: int | None = None
    rejected_blocks: list[int] = []
    observed_blocks: list[int] = []
    observed_fold_limits: dict[int, int] = {}
    adaptive_stop_certificate: dict[str, Any] | None = None
    for block in queue:
        rows = rows_by_block.get(block)
        if rows is None:
            traces.append(
                {
                    "block": block,
                    "status": "not_observed_in_replay_probe",
                    "steps": [],
                    "full_fold_count": None,
                }
            )
            continue
        block_steps: list[dict[str, Any]] = []
        block_decision = "continue"
        candidate_decision = "continue"
        used_folds = 0
        for fold_count in schedule:
            if fold_count > len(rows):
                continue
            values = [float(row["nll_gain"]) for row in rows[:fold_count]]
            step = _decision(
                values,
                min_folds=min_folds,
                confidence_z=confidence_z,
                threshold=threshold,
                safety_margin_cap=safety_margin_cap,
                rows=rows,
            )
            step["folds_used"] = fold_count
            raw_candidate_decision = str(step["decision"])
            if raw_candidate_decision in {"accept", "reject"}:
                candidate_decision = raw_candidate_decision
            # A candidate-level decision is not enough to stop AC-FS-CBA.  Add
            # the prefix to the observed queue and replay its remaining-block
            # upper bounds before deciding whether the whole certificate stops.
            if fold_count >= min_folds:
                candidate_observed = [*observed_blocks, block]
                fold_limits = dict(observed_fold_limits)
                fold_limits[block] = fold_count
                prefix_probe = _prefix_probe(
                    validation_probe,
                    rows_by_block,
                    candidate_observed,
                    fold_limits,
                )
                certificate = build_certificate(
                    train_selector,
                    prefix_probe,
                    alpha=0.10,
                    confidence_z=confidence_z,
                    min_validation_gain=threshold,
                    safety_margin_cap=safety_margin_cap,
                    cost_per_candidate_seconds=candidate_cost_seconds,
                    max_relative_ppl_degradation=max_relative_ppl_degradation,
                    observed_blocks=candidate_observed,
                    proxy_gate_mode="signed_mean",
                )
                step["full_certificate"] = _certificate_summary(certificate)
                if certificate["certificate"]["stop"]:
                    adaptive_stop_certificate = certificate
                    step["decision"] = "certificate_stop"
            block_steps.append(step)
            used_folds = fold_count
            if step["decision"] in {"accept", "reject", "certificate_stop"}:
                block_decision = str(step["decision"])
                break
        if used_folds == 0:
            raise ValueError(f"block {block} received no usable fold prefix")
        charged_fold_count += used_folds
        full_values = [float(row["nll_gain"]) for row in rows]
        full_step = _decision(
            full_values,
            min_folds=min_folds,
            confidence_z=confidence_z,
            threshold=threshold,
            safety_margin_cap=safety_margin_cap,
            rows=rows,
        )
        traces.append(
            {
                "block": block,
                "status": block_decision,
                "steps": block_steps,
                "full_fold_count": len(rows),
                "full_decision": full_step,
                "folds_used": used_folds,
                "candidate_decision": candidate_decision,
                "decision_matches_full_probe": candidate_decision == full_step["decision"],
            }
        )
        if block_decision in {"accept", "reject", "certificate_stop"}:
            observed_blocks.append(block)
            observed_fold_limits[block] = used_folds
        if candidate_decision == "accept":
            accepted_block = block
            if adaptive_stop_certificate is not None:
                break
        if block_decision == "certificate_stop":
            break
        if block_decision == "reject":
            rejected_blocks.append(block)

    available_fold_count = sum(len(rows_by_block[block]) for block in queue if block in rows_by_block)
    full_certificate: dict[str, Any] | None = None
    if observed_blocks:
        full_limits = {block: len(rows_by_block[block]) for block in observed_blocks}
        full_probe = _prefix_probe(
            validation_probe,
            rows_by_block,
            observed_blocks,
            full_limits,
        )
        full_certificate = build_certificate(
            train_selector,
            full_probe,
            alpha=0.10,
            confidence_z=confidence_z,
            min_validation_gain=threshold,
            safety_margin_cap=safety_margin_cap,
            cost_per_candidate_seconds=candidate_cost_seconds,
            max_relative_ppl_degradation=max_relative_ppl_degradation,
            observed_blocks=observed_blocks,
            proxy_gate_mode="signed_mean",
        )
    adaptive_summary = _certificate_summary(adaptive_stop_certificate) if adaptive_stop_certificate else None
    full_summary = _certificate_summary(full_certificate) if full_certificate else None
    full_decision_for_first_observed = next(
        (trace.get("full_decision") for trace in traces if trace.get("full_decision") is not None),
        None,
    )
    historical_candidate_count = max(1, len(rows_by_block))
    historical_fold_units = max_folds * historical_candidate_count
    per_fold_seconds = historical_seconds / max(1, historical_fold_units)
    return {
        "method": "RAUBA-AFS-CBA-adaptive-fold-sequential-replay-v1",
        "selection_split": "train_selector_then_validation_fold_prefix_replay",
        "train_selector_used": True,
        "validation_probe_used": True,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "selection_frozen_before_validation": True,
        "frozen_queue": queue,
        "accepted_block": accepted_block,
        "rejected_blocks": rejected_blocks,
        "observed_blocks": observed_blocks,
        "traces": traces,
        "certificate": {
            "status": "certificate_ready" if adaptive_stop_certificate is not None else (
                "candidate_accepted_but_certificate_unresolved"
                if accepted_block is not None
                else "no_acceptance"
            ),
            "accepted_block": accepted_block,
            "full_probe_decision": full_decision_for_first_observed,
            "all_decisions_match_full_probe": all(
                trace.get("decision_matches_full_probe", True) for trace in traces
            ),
            "afs_stop": adaptive_stop_certificate is not None,
            "afs_stop_certificate": adaptive_summary,
            "full_certificate": full_summary,
            "afs_stop_matches_full_certificate": (
                full_certificate is not None
                and (adaptive_stop_certificate is not None)
                == bool(full_certificate["certificate"]["stop"])
                and (
                    adaptive_stop_certificate["accepted_blocks"]
                    if adaptive_stop_certificate is not None
                    else ([accepted_block] if accepted_block is not None else [])
                )
                == full_certificate["accepted_blocks"]
            ),
            "afs_early_stop_is_certified": (
                adaptive_stop_certificate is not None
                and full_certificate is not None
                and bool(full_certificate["certificate"]["stop"])
                and adaptive_stop_certificate["accepted_blocks"]
                == full_certificate["accepted_blocks"]
            ),
            "observed_candidate_decision_only": adaptive_stop_certificate is None
            and accepted_block is not None,
            "fold_schedule": schedule,
            "min_folds": min_folds,
            "confidence_z": confidence_z,
            "threshold": threshold,
            "safety_margin_cap": safety_margin_cap,
            "max_relative_ppl_degradation": max_relative_ppl_degradation,
            "candidate_cost_seconds": candidate_cost_seconds,
        },
        "cost": {
            "historical_validation_seconds": historical_seconds,
            "historical_fold_count": max_folds,
            "historical_candidate_count": historical_candidate_count,
            "historical_candidate_fold_units": historical_fold_units,
            "fold_equivalent_seconds": per_fold_seconds,
            "charged_fold_count": charged_fold_count,
            "counterfactual_validation_seconds": charged_fold_count * per_fold_seconds,
                "counterfactual_saved_seconds": max(
                    0.0, historical_seconds - charged_fold_count * per_fold_seconds
                ),
            "cost_interpretation": (
                "candidate-fold-equivalent replay estimate using historical probe time divided by "
                "observed candidate count and fold count; not an interruptible historical wall-clock claim"
            ),
        },
        "audit": {
            "validation_probe_path": None,
            "source_dataset": validation_probe.get("dataset"),
            "available_block_count": len(rows_by_block),
            "available_fold_records": available_fold_count,
            "target_quality_metrics_read": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-selector", type=Path, required=True)
    parser.add_argument("--validation-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold-schedule", default="1,2,3,4")
    parser.add_argument("--min-folds", type=int, default=2)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--safety-margin-cap", type=float, default=0.0)
    parser.add_argument("--max-relative-ppl-degradation", type=float, default=0.01)
    parser.add_argument("--candidate-cost-seconds", type=float, default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    try:
        schedule = [int(token.strip()) for token in args.fold_schedule.split(",") if token.strip()]
    except ValueError as exc:
        raise SystemExit("--fold-schedule must be comma-separated integers") from exc
    result = replay_adaptive_fold_certificate(
        _load(args.train_selector),
        _load(args.validation_probe),
        fold_schedule=schedule,
        min_folds=args.min_folds,
        confidence_z=args.confidence_z,
        threshold=args.threshold,
        safety_margin_cap=args.safety_margin_cap,
        max_relative_ppl_degradation=args.max_relative_ppl_degradation,
        candidate_cost_seconds=args.candidate_cost_seconds,
    )
    result["audit"]["train_selector_path"] = str(args.train_selector.resolve())
    result["audit"]["validation_probe_path"] = str(args.validation_probe.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": result["certificate"]["status"],
                "accepted_block": result["accepted_block"],
                "charged_fold_count": result["cost"]["charged_fold_count"],
                "counterfactual_saved_seconds": result["cost"]["counterfactual_saved_seconds"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
