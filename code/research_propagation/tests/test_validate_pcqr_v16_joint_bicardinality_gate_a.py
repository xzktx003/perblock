from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from research_propagation.pcqr_v16_joint_bicardinality import solve_joint_bicardinality  # type: ignore[import-untyped]
from research_propagation.run_pcqr_v16_joint_bicardinality_gate_a import (  # type: ignore[import-untyped]
    build_receipt,
    parse_groups,
    receipt_payload_hash,
    sha256_json,
)
from research_propagation.validate_pcqr_v16_joint_bicardinality_gate_a import validate_receipt  # type: ignore[import-untyped]


def _write_receipt(tmp_path: Path, receipt: dict[str, Any]) -> Path:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return path


@pytest.fixture()
def gate_a_receipt() -> dict[str, Any]:
    return build_receipt()


def _resign(receipt: dict[str, Any]) -> dict[str, Any]:
    receipt["self_hash"] = receipt_payload_hash(receipt)
    return receipt


def test_accepts_fresh_gate_a_receipt(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    result = validate_receipt(_write_receipt(tmp_path, gate_a_receipt))

    assert result["fixture_count"] == len(gate_a_receipt["fixtures"])
    assert result["exhaustive_oracle_count"] > 0
    assert result["resource_smoke_count"] == 1


def test_rejects_problem_tamper_without_resigning(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a_receipt)
    tampered["fixtures"][0]["groups"][0]["off_events"][0]["cost"] = -99.0

    with pytest.raises(ValueError, match="self_hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_resigned_problem_tamper(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a_receipt)
    tampered["fixtures"][0]["groups"][0]["off_events"][0]["cost"] = -99.0
    _resign(tampered)

    with pytest.raises(ValueError, match="problem hash mismatch|fixture hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_certificate_tamper_without_resigning(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a_receipt)
    tampered["fixtures"][0]["certificate"]["dp_optimum"]["objective"] = -123.0

    with pytest.raises(ValueError, match="self_hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_resigned_certificate_tamper(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a_receipt)
    tampered["fixtures"][0]["certificate"]["dp_optimum"]["objective"] = -123.0
    _resign(tampered)

    with pytest.raises(ValueError, match="selection hash mismatch|certificate hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_resigned_problem_and_rebuilt_certificate_tamper(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a_receipt)
    fixture = tampered["fixtures"][0]
    fixture["groups"][0]["off_events"][0]["cost"] = -99.0
    groups = parse_groups(fixture["groups"])
    rebuilt = solve_joint_bicardinality(
        groups,
        code_budget=int(fixture["code_budget"]),
        scale_budget=int(fixture["scale_budget"]),
        screen_tol=float(fixture["screen_tol"]),
    )
    fixture["certificate"] = dataclasses.asdict(rebuilt)
    fixture["problem_hash"] = rebuilt.problem_hash
    fixture["fixture_hash"] = sha256_json(
        {
            "name": fixture["name"],
            "oracle": fixture["oracle"],
            "screen_tol": fixture["screen_tol"],
            "code_budget": fixture["code_budget"],
            "scale_budget": fixture["scale_budget"],
            "groups": fixture["groups"],
        }
    )
    _resign(tampered)

    with pytest.raises(ValueError, match="fixture hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_source_hash_tamper_even_when_resigned(tmp_path: Path, gate_a_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a_receipt)
    tampered["source_hashes"]["core"] = "0" * 64
    _resign(tampered)

    with pytest.raises(ValueError, match="source hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))
