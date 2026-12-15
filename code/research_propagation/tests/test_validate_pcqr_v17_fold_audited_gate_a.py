from __future__ import annotations

import copy
import json
import pathlib

import pytest

from research_propagation.run_pcqr_v17_fold_audited_gate_a import (  # type: ignore[import-untyped]
    build_receipt,
    canonical_hash,
    receipt_hash,
    write_receipt,
)
from research_propagation.validate_pcqr_v17_fold_audited_gate_a import validate_receipt  # type: ignore[import-untyped]


def _write(tmp_path: pathlib.Path, receipt: dict) -> pathlib.Path:
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
    return path


def _resign(receipt: dict) -> dict:
    updated = copy.deepcopy(receipt)
    updated["receipt_hash"] = receipt_hash(updated)
    return updated


@pytest.fixture(scope="module")
def receipt() -> dict:
    return build_receipt("20260916T000000.000000Z")


def test_runner_writes_timestamped_self_hashed_receipt(tmp_path: pathlib.Path) -> None:
    path = write_receipt(tmp_path)
    payload = json.loads(path.read_text())

    assert path.name.startswith("pcqr_v17_fold_audited_gate_a_")
    assert path.parent == tmp_path
    assert payload["receipt_hash"] == receipt_hash(payload)
    assert validate_receipt(path)["receipt_hash"] == payload["receipt_hash"]


def test_receipt_covers_required_gate_a_fixture_families(receipt: dict) -> None:
    names = {case["name"] for case in receipt["cases"]}
    statuses = {case["name"]: case["status"] for case in receipt["cases"]}

    assert "core_audit_harmful_reject" in names
    assert statuses["core_audit_harmful_reject"] == "incumbent_fallback"
    assert "core_robust_synergy_accept" in names
    assert statuses["core_robust_synergy_accept"] == "optimal"
    assert "core_negative_later_audit" in names
    assert statuses["core_negative_later_audit"] == "optimal"
    assert "core_epsilon_edge" in names
    assert statuses["core_epsilon_edge"] == "optimal"
    assert "core_frontier_cap_fallback" in names
    assert statuses["core_frontier_cap_fallback"] == "frontier_cap_fallback"
    assert "adapter_ties_above_nine" in names
    assert "adapter_signed_fp16" in names
    assert "adapter_w3_boundaries" in names
    assert statuses["adapter_disjoint_fold_identity_rejection"] == "expected_error"
    assert len([name for name in names if name.startswith("adapter_random_spd_twofold_")]) >= 32
    assert all(case.get("selected_audit_le_incumbent_plus_epsilon", True) for case in receipt["cases"])


def test_validator_accepts_canonical_receipt(receipt: dict, tmp_path: pathlib.Path) -> None:
    path = _write(tmp_path, receipt)

    assert validate_receipt(path)["receipt_hash"] == receipt["receipt_hash"]


def test_validator_rejects_ordinary_selection_tamper(receipt: dict, tmp_path: pathlib.Path) -> None:
    tampered = copy.deepcopy(receipt)
    tampered["cases"][0]["selected"]["dev_cost"] = -123.0
    path = _write(tmp_path, tampered)

    with pytest.raises(ValueError, match="receipt hash mismatch"):
        validate_receipt(path)


def test_validator_rejects_resigned_problem_cost_tamper(receipt: dict, tmp_path: pathlib.Path) -> None:
    tampered = copy.deepcopy(receipt)
    tampered["cases"][1]["spec_hash"] = canonical_hash({"fake": "problem-cost-change"})
    path = _write(tmp_path, _resign(tampered))

    with pytest.raises(ValueError, match="spec hash mismatch|replay mismatch"):
        validate_receipt(path)


def test_validator_rejects_resigned_fold_identity_tamper(receipt: dict, tmp_path: pathlib.Path) -> None:
    tampered = copy.deepcopy(receipt)
    tampered["cases"] = [case for case in tampered["cases"] if case["name"] != "adapter_disjoint_fold_identity_rejection"]
    path = _write(tmp_path, _resign(tampered))

    with pytest.raises(ValueError, match="case count mismatch|case name set mismatch"):
        validate_receipt(path)


def test_validator_rejects_resigned_source_hash_tamper(receipt: dict, tmp_path: pathlib.Path) -> None:
    tampered = copy.deepcopy(receipt)
    tampered["source_hashes"]["v17_core"] = "0" * 64
    path = _write(tmp_path, _resign(tampered))

    with pytest.raises(ValueError, match="source hash mismatch"):
        validate_receipt(path)


def test_validator_rejects_resigned_summary_tamper(receipt: dict, tmp_path: pathlib.Path) -> None:
    tampered = copy.deepcopy(receipt)
    tampered["summary"]["strict_improvement_count"] += 1
    path = _write(tmp_path, _resign(tampered))

    with pytest.raises(ValueError, match="summary replay mismatch"):
        validate_receipt(path)
