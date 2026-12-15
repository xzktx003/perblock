from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from research_propagation.pcqr_v16_v11_adapter import (  # type: ignore[import-untyped]
    _certificate_from_mapping,
    adapter_certificate_hash,
)
from research_propagation.run_pcqr_v16_v11_adapter_gate_a2 import (  # type: ignore[import-untyped]
    build_receipt,
    receipt_payload_hash,
)
from research_propagation.validate_pcqr_v16_v11_adapter_gate_a2 import validate_receipt  # type: ignore[import-untyped]


def _write_receipt(tmp_path: Path, receipt: dict[str, Any]) -> Path:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return path


def _resign(receipt: dict[str, Any]) -> dict[str, Any]:
    receipt["self_hash"] = receipt_payload_hash(receipt)
    return receipt


def _fixture(receipt: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in receipt["fixtures"] if item["name"] == name)


@pytest.fixture()
def gate_a2_receipt() -> dict[str, Any]:
    return build_receipt()


def test_accepts_fresh_gate_a2_receipt(tmp_path: Path, gate_a2_receipt: dict[str, Any]) -> None:
    result = validate_receipt(_write_receipt(tmp_path, gate_a2_receipt))

    assert result["fixture_count"] == len(gate_a2_receipt["fixtures"])
    assert result["deterministic_randomized_spd_arrowhead_count"] >= 32
    assert result["strict_joint_improvement_count"] >= 1


def test_rejects_cost_tamper_without_resigning(tmp_path: Path, gate_a2_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a2_receipt)
    fixture = _fixture(tampered, "real_v11_style_synergy_witness")
    fixture["groups"][1]["on_events"][0]["cost"] = -123.0

    with pytest.raises(ValueError, match="self_hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_resigned_cost_tamper(tmp_path: Path, gate_a2_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a2_receipt)
    fixture = _fixture(tampered, "real_v11_style_synergy_witness")
    fixture["groups"][1]["on_events"][0]["cost"] = -123.0
    _resign(tampered)

    with pytest.raises(ValueError, match="group cost/event serialization mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_selection_tamper_without_resigning(tmp_path: Path, gate_a2_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a2_receipt)
    fixture = _fixture(tampered, "real_v11_style_synergy_witness")
    fixture["adapter_certificate"]["selected_code_indices"] = [99]

    with pytest.raises(ValueError, match="self_hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_resigned_selection_tamper_even_when_adapter_certificate_is_resigned(
    tmp_path: Path, gate_a2_receipt: dict[str, Any]
) -> None:
    tampered = copy.deepcopy(gate_a2_receipt)
    fixture = _fixture(tampered, "real_v11_style_synergy_witness")
    observed = _certificate_from_mapping(fixture["adapter_certificate"])
    attacked = dataclasses.replace(observed, selected_code_indices=(99,), certificate_hash="")
    attacked = dataclasses.replace(attacked, certificate_hash=adapter_certificate_hash(attacked))
    fixture["adapter_certificate"] = dataclasses.asdict(attacked)
    _resign(tampered)

    with pytest.raises(ValueError, match="differs from independent rebuild|adapter certificate rebuild mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_source_hash_tamper_without_resigning(tmp_path: Path, gate_a2_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a2_receipt)
    tampered["source_hashes"]["adapter"] = "0" * 64

    with pytest.raises(ValueError, match="self_hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))


def test_rejects_resigned_source_hash_tamper(tmp_path: Path, gate_a2_receipt: dict[str, Any]) -> None:
    tampered = copy.deepcopy(gate_a2_receipt)
    tampered["source_hashes"]["adapter"] = "0" * 64
    _resign(tampered)

    with pytest.raises(ValueError, match="source hash mismatch"):
        validate_receipt(_write_receipt(tmp_path, tampered))
