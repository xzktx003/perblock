from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research_propagation.pcqr_v11_module_router import (  # type: ignore[import-untyped]
    route_bicardinality_supports,
    route_certificate_hash,
)
from research_propagation.pcqr_v16_v11_adapter import (  # type: ignore[import-untyped]
    solve_v11_with_v16_joint_projection,
    validate_v16_v11_adapter_certificate,
)
from research_propagation.run_pcqr_v16_v11_adapter_gate_a2 import (  # type: ignore[import-untyped]
    ADAPTER_PATH,
    CORE_PATH,
    RECEIPT_HASH_FIELD,
    RUNNER_PATH,
    VALIDATOR_PATH,
    _audit_full_arrowhead_delta,
    _scale_ids_to_indices,
    build_gate_a2_fixtures,
    canonical_fixture_catalog_hash,
    fixture_identity,
    receipt_payload_hash,
    sha256_file,
    sha256_json,
)


VALIDATOR_VERSION = "pcqr_v16_v11_adapter_gate_a2_validator_v1"
_REL_TOL = 2e-6


def _load_receipt(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("receipt root must be a JSON object")
    return payload


def _check_receipt_hash(receipt: Mapping[str, Any]) -> None:
    if receipt.get(RECEIPT_HASH_FIELD) != receipt_payload_hash(receipt):
        raise ValueError("receipt self_hash mismatch")


def _check_source_hashes(receipt: Mapping[str, Any]) -> None:
    observed = receipt.get("source_hashes")
    if not isinstance(observed, Mapping):
        raise ValueError("source_hashes must be present")
    expected = {
        "core": sha256_file(CORE_PATH),
        "adapter": sha256_file(ADAPTER_PATH),
        "runner": sha256_file(RUNNER_PATH),
        "validator": sha256_file(VALIDATOR_PATH),
    }
    if dict(observed) != expected:
        raise ValueError("source hash mismatch")


def _check_fixture_catalog(receipt: Mapping[str, Any]) -> None:
    if receipt.get("fixture_catalog_hash") != canonical_fixture_catalog_hash():
        raise ValueError("fixture catalog hash mismatch")


def _expected_fixtures_by_name() -> dict[str, Mapping[str, Any]]:
    return {str(fixture["name"]): fixture for fixture in build_gate_a2_fixtures()}


def _expected_fixture_hashes() -> dict[str, str]:
    return {name: sha256_json(fixture_identity(fixture)) for name, fixture in _expected_fixtures_by_name().items()}


def _expect_equal(observed: Any, expected: Any, message: str) -> None:
    json_observed = json.loads(json.dumps(observed, sort_keys=True, allow_nan=False))
    json_expected = json.loads(json.dumps(expected, sort_keys=True, allow_nan=False))
    if json_observed != json_expected:
        raise ValueError(message)


def _expect_close(observed: float, expected: float, message: str) -> None:
    tolerance = _REL_TOL * max(abs(observed), abs(expected), 1.0)
    if not math.isclose(observed, expected, rel_tol=_REL_TOL, abs_tol=tolerance):
        raise ValueError(message)


def _check_serialized_groups(result: Mapping[str, Any], rebuilt: Any) -> None:
    expected_groups = [
        {
            "group_id": group.group_id,
            "scale_activation_cost": group.scale_activation_cost,
            "off_events": [dataclasses.asdict(event) for event in group.off_events],
            "on_events": [dataclasses.asdict(event) for event in group.on_events],
        }
        for group in rebuilt.groups
    ]
    _expect_equal(result.get("groups"), expected_groups, f"group cost/event serialization mismatch: {result.get('name')}")


def _check_one_fixture(
    result: Mapping[str, Any],
    *,
    expected_fixtures: Mapping[str, Mapping[str, Any]],
    expected_hashes: Mapping[str, str],
) -> dict[str, Any]:
    name = str(result["name"])
    if name not in expected_fixtures:
        raise ValueError(f"unexpected fixture: {name}")
    if result.get("fixture_hash") != expected_hashes[name]:
        raise ValueError(f"fixture hash mismatch: {name}")
    expected_identity = fixture_identity(expected_fixtures[name])
    for key, value in expected_identity.items():
        _expect_equal(result.get(key), value, f"fixture identity mismatch for {name}: {key}")

    fixture = expected_fixtures[name]
    state = fixture["state"]
    metric = fixture["metric"]
    mgda = fixture["mgda"]
    limits = fixture["limits"]
    module_name = str(fixture["module_name"])
    rebuilt = solve_v11_with_v16_joint_projection(
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    route = route_bicardinality_supports(module_name=module_name, state=state, mgda=mgda, metric=metric, limits=limits)

    _check_serialized_groups(result, rebuilt)
    _expect_equal(result.get("group_problem_hash"), rebuilt.certificate.group_problem_hash, f"group hash mismatch: {name}")

    observed_adapter = result.get("adapter_certificate")
    if not isinstance(observed_adapter, Mapping):
        raise ValueError(f"adapter certificate missing: {name}")
    validate_v16_v11_adapter_certificate(
        observed_adapter,
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    _expect_equal(observed_adapter, dataclasses.asdict(rebuilt.certificate), f"adapter certificate rebuild mismatch: {name}")
    _expect_equal(result.get("v16_certificate"), dataclasses.asdict(rebuilt.v16_certificate), f"v16 certificate mismatch: {name}")
    _expect_equal(
        result.get("selected_sparse_metadata"),
        {
            "code": [dataclasses.asdict(item) for item in rebuilt.code_metadata],
            "scale": [dataclasses.asdict(item) for item in rebuilt.scale_metadata],
        },
        f"selected sparse metadata mismatch: {name}",
    )

    route_payload = result.get("v11_route_certificate")
    if not isinstance(route_payload, Mapping):
        raise ValueError(f"v11 route certificate missing: {name}")
    expected_route_payload = dataclasses.asdict(route)
    _expect_equal(route_payload, expected_route_payload, f"v11 route certificate mismatch: {name}")
    _expect_equal(route.certificate_hash, route_certificate_hash(route), f"v11 route certificate hash mismatch: {name}")

    incumbent = rebuilt.v16_certificate.incumbent
    joint = rebuilt.v16_certificate.dp_optimum
    _expect_close(float(route.surrogate_objective_delta), float(incumbent.objective), f"V16 incumbent objective != V11 route: {name}")
    _expect_equal(tuple(incumbent.code_indices), tuple(route.selected_code_indices), f"V16 incumbent code support != V11 route: {name}")
    _expect_equal(
        tuple(incumbent.code_directions),
        tuple(route.selected_code_directions),
        f"V16 incumbent code directions != V11 route: {name}",
    )
    _expect_equal(
        _scale_ids_to_indices(incumbent.scale_group_ids),
        tuple(route.selected_scale_group_indices),
        f"V16 incumbent scale support != V11 route: {name}",
    )
    if not float(joint.objective) <= float(incumbent.objective) + 1e-9:
        raise ValueError(f"V16 joint objective worse than sequential incumbent: {name}")

    audit = _audit_full_arrowhead_delta(
        state=state,
        metric=metric,
        mgda=mgda,
        limits=limits,
        certificate_payload=observed_adapter,
    )
    observed_audit = result.get("checks", {}).get("full_arrowhead_objective_recomputed_from_sparse_metadata")
    _expect_equal(observed_audit, audit, f"full arrowhead audit mismatch: {name}")
    if audit["matches_certificate"] is not True:
        raise ValueError(f"full arrowhead audit failed: {name}")

    observed_gap = float(result.get("checks", {}).get("strict_joint_improvement_gap"))
    expected_gap = float(incumbent.objective - joint.objective)
    _expect_close(observed_gap, expected_gap, f"strict joint improvement gap mismatch: {name}")
    _expect_equal(
        bool(result.get("checks", {}).get("strict_joint_improvement")),
        expected_gap > 1e-9,
        f"strict improvement flag mismatch: {name}",
    )
    return {
        "name": name,
        "tags": tuple(result["tags"]),
        "joint_gap": expected_gap,
        "adapter_certificate_hash": rebuilt.certificate.certificate_hash,
        "v11_route_hash": route.certificate_hash,
    }


def _check_summary(receipt: Mapping[str, Any], validated: Sequence[Mapping[str, Any]]) -> None:
    summary = receipt.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("summary missing")
    strict = [item for item in validated if float(item["joint_gap"]) > 1e-9]
    randomized_count = sum("deterministic_randomized_spd_arrowhead" in item["tags"] for item in validated)
    if randomized_count < 32:
        raise ValueError("expected at least 32 deterministic randomized SPD arrowhead cases")
    if len(strict) < 1:
        raise ValueError("expected at least one strict joint improvement witness")
    _expect_equal(summary.get("fixture_count"), len(validated), "summary fixture count mismatch")
    _expect_equal(
        summary.get("deterministic_randomized_spd_arrowhead_count"),
        randomized_count,
        "summary randomized case count mismatch",
    )
    _expect_equal(summary.get("strict_joint_improvement_count"), len(strict), "summary strict improvement count mismatch")
    if summary.get("all_v16_incumbents_match_v11_route") is not True:
        raise ValueError("summary incumbent/V11 route flag must be true")
    if summary.get("all_joint_objectives_le_sequential") is not True:
        raise ValueError("summary joint<=sequential flag must be true")
    if summary.get("all_full_arrowhead_audits_match") is not True:
        raise ValueError("summary full-arrowhead audit flag must be true")
    if summary.get("not_model_quality_iclr_or_sota_evidence") is not True:
        raise ValueError("summary must disclaim model-quality/ICLR/SOTA evidence")


def validate_receipt(path: Path) -> dict[str, Any]:
    receipt = _load_receipt(path)
    _check_receipt_hash(receipt)
    _check_source_hashes(receipt)
    _check_fixture_catalog(receipt)
    fixtures = receipt.get("fixtures")
    if not isinstance(fixtures, list):
        raise ValueError("fixtures must be a list")
    expected_fixtures = _expected_fixtures_by_name()
    expected_hashes = _expected_fixture_hashes()
    if len(fixtures) != len(expected_fixtures):
        raise ValueError("fixture count mismatch")
    validated = [
        _check_one_fixture(item, expected_fixtures=expected_fixtures, expected_hashes=expected_hashes)
        for item in fixtures
        if isinstance(item, Mapping)
    ]
    if len(validated) != len(fixtures):
        raise ValueError("fixture entry must be an object")
    _check_summary(receipt, validated)
    return {
        "validator": VALIDATOR_VERSION,
        "receipt": str(path),
        "fixture_count": len(validated),
        "deterministic_randomized_spd_arrowhead_count": sum(
            "deterministic_randomized_spd_arrowhead" in item["tags"] for item in validated
        ),
        "strict_joint_improvement_count": sum(float(item["joint_gap"]) > 1e-9 for item in validated),
        "claim_boundary": receipt.get("claim_boundary"),
        "validated_fixtures": list(validated),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate CPU-only V16↔V11 adapter Gate A2 receipt.")
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(validate_receipt(args.receipt), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
