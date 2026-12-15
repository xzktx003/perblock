#!/usr/bin/env python3
"""Evaluate the frozen RAUBA reachable-candidate acquisition goal."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def lane_cost(condition: dict, candidate: dict, selection: dict, *, full: bool) -> float:
    cost = candidate["cost"]
    final_composition = float(condition["full_final_composition_seconds"] if full else condition["rauba_final_composition_seconds"])
    diagnosis = 0.0 if full else float(cost["probe_seconds"])
    return sum(
        (
            diagnosis,
            float(cost["generation_seconds"]),
            float(cost["composition_seconds"]),
            float(cost["validation_seconds"]),
            float(selection["lane_seconds_including_load"]),
            float(selection["shared_teacher_seconds_to_charge_each_lane"]),
            final_composition,
        )
    )


def evaluate_condition(root: Path, condition: dict) -> dict:
    probe_path = resolve(root, condition["probe"])
    candidate_manifest_path = resolve(root, condition["candidate_manifest"])
    probe = load_json(probe_path)
    candidate_manifest = load_json(candidate_manifest_path)
    candidate = load_json(resolve(root, condition["candidate_summary"]))
    selection_manifest = load_json(resolve(root, condition["selection_manifest"]))
    selection = load_json(resolve(root, condition["selection"]))
    quality = load_json(resolve(root, condition["quality_summary"]))
    bits = load_json(resolve(root, condition["effective_bitwidth"]))
    full_candidate_raw = load_json(resolve(root, condition["full_candidate_summary"]))
    full_candidate = (
        full_candidate_raw[condition["full_candidate_lane"]]
        if condition.get("full_candidate_lane")
        else full_candidate_raw
    )
    full_selection = load_json(resolve(root, condition["full_selection"]))
    full_bits = load_json(resolve(root, condition["full_effective_bitwidth"]))
    controls = load_json(resolve(root, condition["controls_summary"]))

    selected = sorted(map(int, probe["selected_blocks"]))
    generated = sorted(map(int, candidate["blocks"]))
    frozen_checks = {
        "train_only_probe": (
            probe.get("candidate_input") is None
            and probe.get("validation_or_test_input") is None
            and probe.get("dataset", "").endswith(":train")
        ),
        "zero_persistent_probe_updates": (
            probe["audit"]["optimizer_updates_executed"] == 0
            and probe["audit"].get("ephemeral_quantizer_updates_executed", 0) == 0
            and not probe["audit"]["model_checkpoint_written"]
        ),
        "probe_hash_bound_to_candidate": (
            candidate_manifest["probe_sha256"] == sha256(probe_path)
        ),
        "candidate_scope_matches_frozen_probe": (
            selected == generated == sorted(candidate_manifest["lanes"]["qrca"])
        ),
        "selection_after_generation": (
            float(selection_manifest["frozen_at_unix"])
            >= float(candidate["cost"]["completed_at_unix"])
        ),
        "test_after_selection": (lambda quality_manifest: float(
            quality_manifest.get(
                "frozen_at_unix", quality_manifest.get("created_at_unix", 0.0)
            )
        ) >= float(selection_manifest["frozen_at_unix"]))(
            load_json(resolve(root, condition["quality_manifest"]))
        ),
    }
    reachable_checks = {
        "method": probe["method"] == "RAUBA-upper-bound-core-reachable-exception-v5",
        "quantizer_geometry": probe["configuration"]["score_geometry"] == "l2",
        "core_plus_exception": (
            probe["configuration"]["riub_core_count"] == 10
            and len(probe["reachable_exception_blocks"]) == 1
            and len(selected) == 11
        ),
        "nonzero_reachable_signal": any(
            float(row["acquisition_score"]) > 0 for row in probe["summary"]
        ),
        "quantizer_vjp_executed": probe["audit"]["w3_source_block_vjp_passes"] > 0,
    }

    full_steps = int(condition["depth"]) * int(condition["candidate_iterations"])
    sparse_steps = int(candidate["cost"]["candidate_block_steps"])
    steps_reduction = 1.0 - sparse_steps / full_steps
    rauba_incremental = lane_cost(condition, candidate, selection, full=False)
    full_incremental = lane_cost(condition, full_candidate, full_selection, full=True)
    incremental_reduction = 1.0 - rauba_incremental / full_incremental
    anchor_seconds = float(condition["shared_anchor_seconds"])
    total_reduction = 1.0 - (anchor_seconds + rauba_incremental) / (
        anchor_seconds + full_incremental
    )
    cost_checks = {
        "candidate_block_steps_reduction_at_least_50pct": steps_reduction >= 0.50,
        "incremental_wall_reduction_at_least_30pct": incremental_reduction >= 0.30,
        "total_wall_reduction_at_least_20pct": total_reduction >= 0.20,
    }

    intervals = quality["intervals"]
    packed_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
    full_packed_bits = float(full_bits["packed_checkpoint"]["effective_average_bits"])
    quality_checks = {
        "identical_actual_average_bits": abs(packed_bits - full_packed_bits) <= 1e-12,
        "ppl_ci_upper_at_most_plus_0p5pct": (
            float(intervals["ppl"]["ci95_relative_ppl_percent"][1]) <= 0.5
        ),
        "macro_ci_lower_at_least_minus_0p3pp": (
            float(intervals["macro"]["ci95_pp"][0]) >= -0.3
        ),
    }
    expected_control_names = {"qrca", "riub", "local_error", "depth_prefix"}
    control_checks = {
        "all_matched_controls_present": set(controls) == expected_control_names,
        "equal_candidate_budget": all(
            len(row["generated_scope"]) == len(selected) for row in controls.values()
        ),
        "validation_only_no_test_leakage": (
            probe.get("validation_or_test_input") is None
            and all("heldout_accepted" in row for row in controls.values())
        ),
    }
    identity = None
    if condition.get("identity_audit"):
        identity = load_json(resolve(root, condition["identity_audit"]))
    riub_advantage = {
        "fewer_candidates_than_riub12": len(selected) < int(condition["riub_budget"]),
        "inference_identical_to_riub": bool(
            identity and identity.get("inference_identical")
        ),
    }
    return {
        "model": condition["model"],
        "selected_blocks": selected,
        "accepted_blocks": selection["accepted_blocks"],
        "frozen_checks": frozen_checks,
        "reachable_checks": reachable_checks,
        "cost": {
            "candidate_block_steps": sparse_steps,
            "full_candidate_block_steps": full_steps,
            "candidate_block_steps_reduction": steps_reduction,
            "rauba_incremental_seconds": rauba_incremental,
            "full_incremental_seconds": full_incremental,
            "incremental_wall_reduction": incremental_reduction,
            "shared_anchor_seconds": anchor_seconds,
            "total_wall_reduction": total_reduction,
        },
        "cost_checks": cost_checks,
        "quality": {
            "ppl": quality["ppl"],
            "macro": quality["macro"],
            "ppl_ci95_relative_percent": intervals["ppl"]["ci95_relative_ppl_percent"],
            "macro_ci95_pp": intervals["macro"]["ci95_pp"],
            "actual_average_bits": packed_bits,
        },
        "quality_checks": quality_checks,
        "control_checks": control_checks,
        "riub_advantage": riub_advantage,
        "passed": all(
            [
                *frozen_checks.values(),
                *reachable_checks.values(),
                *cost_checks.values(),
                *quality_checks.values(),
                *control_checks.values(),
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest = load_json(args.manifest)
    conditions = [evaluate_condition(root, row) for row in manifest["conditions"]]
    advantage = any(
        row["riub_advantage"]["fewer_candidates_than_riub12"]
        and row["riub_advantage"]["inference_identical_to_riub"]
        for row in conditions
    )
    required_artifacts = [
        resolve(root, path) for path in manifest["required_artifacts"]
    ]
    artifact_checks = {
        str(path.relative_to(root)): path.is_file() and path.stat().st_size > 0
        for path in required_artifacts
    }
    test_audit_path = resolve(root, manifest["test_audit"])
    test_audit = load_json(test_audit_path) if test_audit_path.is_file() else {}
    global_checks = {
        "both_conditions_pass": len(conditions) == 2 and all(row["passed"] for row in conditions),
        "strict_riub_cost_quality_advantage": advantage,
        "raw_provenance_artifacts_present": all(artifact_checks.values()),
        "regression_tests_pass": bool(test_audit.get("passed")),
        "negative_results_retained": all(
            resolve(root, path).is_file() for path in manifest["negative_results"]
        ),
        "prior_art_distinctions_documented": len(manifest["prior_art_distinctions"]) >= 3,
    }
    result = {
        "objective": manifest["objective"],
        "conditions": conditions,
        "artifact_checks": artifact_checks,
        "global_checks": global_checks,
        "passed": all(global_checks.values()),
    }
    output = resolve(root, manifest["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
