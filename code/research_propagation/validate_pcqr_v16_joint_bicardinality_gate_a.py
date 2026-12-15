from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research_propagation.pcqr_v16_joint_bicardinality import (  # type: ignore[import-untyped]
    certificate_from_mapping,
    problem_hash,
    solve_joint_bicardinality,
    validate_joint_certificate,
)
from research_propagation.run_pcqr_v16_joint_bicardinality_gate_a import (  # type: ignore[import-untyped]
    CORE_PATH,
    RECEIPT_HASH_FIELD,
    RUNNER_PATH,
    VALIDATOR_PATH,
    build_gate_a_fixtures,
    canonical_fixture_catalog_hash,
    independent_bruteforce_oracle,
    parse_groups,
    receipt_payload_hash,
    sha256_file,
    sha256_json,
)


VALIDATOR_VERSION = "pcqr_v16_joint_bicardinality_gate_a_validator_v1"


def _load_receipt(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("receipt root must be a JSON object")
    return payload


def _expected_fixture_hash_by_name() -> dict[str, str]:
    return {
        str(fixture["name"]): sha256_json(
            {
                "name": fixture["name"],
                "oracle": fixture["oracle"],
                "screen_tol": fixture["screen_tol"],
                "code_budget": fixture["code_budget"],
                "scale_budget": fixture["scale_budget"],
                "groups": [
                    {
                        "group_id": group.group_id,
                        "scale_activation_cost": group.scale_activation_cost,
                        "off_events": [dataclasses.asdict(event) for event in group.off_events],
                        "on_events": [dataclasses.asdict(event) for event in group.on_events],
                    }
                    for group in fixture["groups"]
                ],
            }
        )
        for fixture in build_gate_a_fixtures()
    }


def _check_source_hashes(receipt: Mapping[str, Any]) -> None:
    observed = receipt.get("source_hashes")
    if not isinstance(observed, Mapping):
        raise ValueError("source_hashes must be present")
    expected = {
        "core": sha256_file(CORE_PATH),
        "runner": sha256_file(RUNNER_PATH),
        "validator": sha256_file(VALIDATOR_PATH),
    }
    if dict(observed) != expected:
        raise ValueError("source hash mismatch")


def _check_receipt_hash(receipt: Mapping[str, Any]) -> None:
    if receipt.get(RECEIPT_HASH_FIELD) != receipt_payload_hash(receipt):
        raise ValueError("receipt self_hash mismatch")


def _check_fixture_catalog(receipt: Mapping[str, Any]) -> None:
    if receipt.get("fixture_catalog_hash") != canonical_fixture_catalog_hash():
        raise ValueError("fixture catalog hash mismatch")


def _check_one_fixture(result: Mapping[str, Any], *, expected_fixture_hashes: Mapping[str, str]) -> dict[str, Any]:
    name = str(result["name"])
    if name not in expected_fixture_hashes:
        raise ValueError(f"unexpected fixture: {name}")
    if result.get("fixture_hash") != expected_fixture_hashes[name]:
        raise ValueError(f"fixture hash mismatch: {name}")
    groups = parse_groups(result["groups"])
    code_budget = int(result["code_budget"])
    scale_budget = int(result["scale_budget"])
    screen_tol = float(result["screen_tol"])
    expected_problem_hash = problem_hash(groups, code_budget=code_budget, scale_budget=scale_budget)
    if result.get("problem_hash") != expected_problem_hash:
        raise ValueError(f"problem hash mismatch: {name}")

    certificate_payload = result["certificate"]
    observed = certificate_from_mapping(certificate_payload)
    validate_joint_certificate(certificate_payload, groups)
    rebuilt = solve_joint_bicardinality(groups, code_budget=code_budget, scale_budget=scale_budget, screen_tol=screen_tol)
    if observed != rebuilt:
        raise ValueError(f"certificate rebuild mismatch: {name}")

    oracle = str(result["oracle"])
    checks = result.get("checks")
    if not isinstance(checks, Mapping):
        raise ValueError(f"checks missing: {name}")
    if oracle == "exhaustive":
        brute = independent_bruteforce_oracle(groups, code_budget=code_budget, scale_budget=scale_budget)
        if rebuilt.dp_optimum != brute:
            raise ValueError(f"independent brute-force oracle mismatch: {name}")
        if checks.get("matches_independent_oracle") is not True:
            raise ValueError(f"receipt oracle flag mismatch: {name}")
    elif oracle == "resource_smoke":
        runtime = result.get("runtime")
        if not isinstance(runtime, Mapping) or float(runtime["wall_seconds"]) < 0.0:
            raise ValueError(f"resource smoke runtime missing: {name}")
        if checks.get("resource_smoke_completed") is not True:
            raise ValueError(f"resource smoke flag mismatch: {name}")
    else:
        raise ValueError(f"unsupported oracle type: {oracle}")
    return {"name": name, "oracle": oracle, "certificate_hash": observed.certificate_hash}


def validate_receipt(path: Path) -> dict[str, Any]:
    receipt = _load_receipt(path)
    _check_receipt_hash(receipt)
    _check_source_hashes(receipt)
    _check_fixture_catalog(receipt)
    fixtures = receipt.get("fixtures")
    if not isinstance(fixtures, list):
        raise ValueError("fixtures must be a list")
    expected_fixture_hashes = _expected_fixture_hash_by_name()
    if len(fixtures) != len(expected_fixture_hashes):
        raise ValueError("fixture count mismatch")
    validated = [
        _check_one_fixture(result, expected_fixture_hashes=expected_fixture_hashes)
        for result in fixtures
        if isinstance(result, Mapping)
    ]
    if len(validated) != len(fixtures):
        raise ValueError("fixture entry must be an object")
    return {
        "validator": VALIDATOR_VERSION,
        "receipt": str(path),
        "fixture_count": len(validated),
        "exhaustive_oracle_count": sum(item["oracle"] == "exhaustive" for item in validated),
        "resource_smoke_count": sum(item["oracle"] == "resource_smoke" for item in validated),
        "claim_boundary": receipt.get("claim_boundary"),
        "validated_fixtures": validated,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a CPU-only V16 joint-bicardinality Gate A receipt.")
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(validate_receipt(args.receipt), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
