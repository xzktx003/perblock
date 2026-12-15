#!/usr/bin/env python3
"""Audit a frozen FHQE scope against an independent historical parent oracle.

The FHQE probe is construction-only.  This evaluator is deliberately separate:
it loads the post-generation oracle only after the probe receipt exists, applies
the pre-registered budget-six gates, and accounts for probe plus parent-training
wall time.  Passing the software checks is not an innovation-success verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from research_propagation.evaluate_acquisition_prediction import evaluate


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def historical_parent_seconds(exp_config: dict[str, Any]) -> list[float]:
    cost = exp_config.get("candidate_generation_cost", {})
    rows = cost.get("block_wall_seconds")
    if not isinstance(rows, list) or not rows:
        raise ValueError("full-candidate config lacks block wall-time rows")
    seconds = [float(row["elapsed_seconds"]) for row in rows]
    if any(not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("historical block wall times must be finite and positive")
    return seconds


def audit(
    probe: dict[str, Any],
    oracle: dict[str, Any],
    full_candidate_config: dict[str, Any],
    v37_summary: dict[str, Any],
    *,
    budget: int,
    evaluation_role: str = "blind",
) -> dict[str, Any]:
    if probe.get("method") not in {
        "FHQE-stable-first-passage-v1",
        "AFEC-anchor-referenced-event-continuation-v2",
    }:
        raise ValueError("unexpected probe method")
    if evaluation_role not in {"blind", "development"}:
        raise ValueError("evaluation_role must be blind or development")
    if int(probe.get("configuration", {}).get("selected_count", -1)) != budget:
        raise ValueError("probe budget differs from evaluator budget")
    audit_fields = probe.get("audit", {})
    if int(audit_fields.get("optimizer_updates_executed", -1)) != 0:
        raise ValueError("FHQE must execute zero optimizer updates")
    if bool(audit_fields.get("model_checkpoint_written", True)):
        raise ValueError("FHQE must not write a model checkpoint")

    ranking = evaluate(probe, oracle, budget=budget)
    rules = ranking["rules"]
    event = rules["frozen_rauba_selection"]
    riub = rules["riub"]
    local_error = rules["local_error"]

    parent_times = historical_parent_seconds(full_candidate_config)
    mean_parent_seconds = sum(parent_times) / len(parent_times)
    probe_seconds = float(probe["elapsed_seconds"])
    if not math.isfinite(probe_seconds) or probe_seconds <= 0:
        raise ValueError("probe elapsed time must be finite and positive")
    projected_total = probe_seconds + budget * mean_parent_seconds

    v37_cost = v37_summary.get("cost", {})
    v37_total = float(v37_cost["probe_seconds"]) + float(
        v37_cost["candidate_generation_seconds"]
    )
    if not math.isfinite(v37_total) or v37_total <= 0:
        raise ValueError("V37 comparison cost must be finite and positive")

    fallback_count = int(probe.get("selection", {}).get("riub_fallback_count", -1))
    gates = {
        "beats_riub6_utility": event["selected_utility"] > riub["selected_utility"],
        "beats_local_error6_utility": (
            event["selected_utility"] > local_error["selected_utility"]
        ),
        "positive_selected_utility": event["selected_utility"] > 0.0,
        "oracle_top6_recall_at_least_half": event["recall_at_k"] >= 0.5,
        "no_riub_fallback": fallback_count == 0,
        "projected_end_to_end_cost_below_v37": projected_total < v37_total,
    }
    component_gate_passed = all(gates.values())
    return {
        "method": probe["method"],
        "evaluation_role": evaluation_role,
        "budget": budget,
        "ranking": ranking,
        "selection": probe["selection"],
        "cost": {
            "probe_seconds": probe_seconds,
            "historical_mean_parent_seconds": mean_parent_seconds,
            "projected_selected_parent_seconds": budget * mean_parent_seconds,
            "projected_probe_plus_parent_seconds": projected_total,
            "v37_probe_plus_parent_seconds": v37_total,
            "projected_reduction_fraction_vs_v37": 1.0 - projected_total / v37_total,
            "note": (
                "Historical per-block time projects the prospective generation cost; "
                "it is not a new measured parent-training run."
            ),
        },
        "gates": gates,
        "component_gate_passed": component_gate_passed,
        "innovation_gate_passed": component_gate_passed and evaluation_role == "blind",
        "interpretation": (
            "A passing blind component earns a prospective parent-training run. "
            "A development result is never an innovation pass because its oracle has "
            "already been exposed. Neither role is a PPL, six-task, cross-model, or "
            "ICLR-level claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--full-candidate-config", type=Path, required=True)
    parser.add_argument("--v37-summary", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument(
        "--evaluation-role", choices=("blind", "development"), default="blind"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.budget <= 0:
        raise ValueError("budget must be positive")

    payload = audit(
        load_json(args.probe),
        load_json(args.oracle),
        load_json(args.full_candidate_config),
        load_json(args.v37_summary),
        budget=args.budget,
        evaluation_role=args.evaluation_role,
    )
    payload["inputs"] = {
        "probe": str(args.probe.resolve()),
        "probe_sha256": sha256(args.probe),
        "oracle": str(args.oracle.resolve()),
        "oracle_sha256": sha256(args.oracle),
        "full_candidate_config": str(args.full_candidate_config.resolve()),
        "full_candidate_config_sha256": sha256(args.full_candidate_config),
        "v37_summary": str(args.v37_summary.resolve()),
        "v37_summary_sha256": sha256(args.v37_summary),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "selected_blocks": payload["ranking"]["rules"][
                    "frozen_rauba_selection"
                ]["selected_blocks"],
                "gates": payload["gates"],
                "component_gate_passed": payload["component_gate_passed"],
                "innovation_gate_passed": payload["innovation_gate_passed"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
