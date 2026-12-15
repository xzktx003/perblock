from __future__ import annotations

import copy
import dataclasses
from collections.abc import MutableMapping
from typing import Any

import pytest

from research_propagation.pcqr_sparse_deployment_delta import (
    sparse_delta_certificate_hash,
    sparse_group_hash,
)
from research_propagation.run_pcqr_sparse_delta_gate_a import _build_result
from research_propagation.validate_pcqr_sparse_delta_gate_a_result import (
    canonical_hash,
    sparse_certificate_from_dict,
    validate_sparse_delta_gate_a_result,
)


@pytest.fixture(scope="module")
def gate_a_result() -> dict[str, Any]:
    return _build_result()


def _resign_top(result: MutableMapping[str, Any]) -> None:
    result["self_hash"] = ""
    result["self_hash"] = canonical_hash(result)


def _first_record(result: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    return result["result"]["records"][0]


def test_valid_sparse_delta_gate_a_result_is_rebuilt_and_accepted(gate_a_result: dict[str, Any]) -> None:
    validate_sparse_delta_gate_a_result(gate_a_result)


def test_cost_attack_fails_even_when_top_level_is_resigned(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    attacked["result"]["costs"]["method_full_candidate_weight_tensors"] = 1
    _resign_top(attacked)

    with pytest.raises(ValueError, match="cost envelope"):
        validate_sparse_delta_gate_a_result(attacked)


def test_source_hash_attack_fails_even_when_top_level_is_resigned(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    attacked["source_hashes"]["sparse_delta"] = "0" * 64
    _resign_top(attacked)

    with pytest.raises(ValueError, match="source hashes"):
        validate_sparse_delta_gate_a_result(attacked)


def test_resigned_delta_value_attack_fails_rebuild(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    first = _first_record(attacked)
    certificate = sparse_certificate_from_dict(first["certificate"])
    first_group = certificate.group_records[0]
    changed_values = list(first_group.delta_values_hex)
    changed_values[0] = float(123.0).hex()
    changed_group = dataclasses.replace(first_group, delta_values_hex=tuple(changed_values), record_hash="")
    changed_group = dataclasses.replace(changed_group, record_hash=sparse_group_hash(changed_group))
    changed_certificate = dataclasses.replace(
        certificate,
        group_records=(changed_group, *certificate.group_records[1:]),
        certificate_hash="",
    )
    changed_certificate = dataclasses.replace(
        changed_certificate,
        certificate_hash=sparse_delta_certificate_hash(changed_certificate),
    )
    first["certificate"] = dataclasses.asdict(changed_certificate)
    _resign_top(attacked)

    with pytest.raises(ValueError, match="differs"):
        validate_sparse_delta_gate_a_result(attacked)


def test_max_abs_error_attack_fails_even_when_top_level_is_resigned(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    _first_record(attacked)["max_abs_tangent_error"] = 1e-9
    _resign_top(attacked)

    with pytest.raises(ValueError, match="max_abs_tangent_error"):
        validate_sparse_delta_gate_a_result(attacked)


def test_dense_oracle_flag_attack_fails_even_when_top_level_is_resigned(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    _first_record(attacked)["dense_oracle_used"] = False
    _resign_top(attacked)

    with pytest.raises(ValueError, match="dense oracle"):
        validate_sparse_delta_gate_a_result(attacked)


def test_route_hash_attack_fails_even_when_top_level_is_resigned(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    _first_record(attacked)["route_certificate_hash"] = "f" * 64
    _resign_top(attacked)

    with pytest.raises(ValueError, match="route hash"):
        validate_sparse_delta_gate_a_result(attacked)


def test_top_level_resign_attack_fails_runner_identity(gate_a_result: dict[str, Any]) -> None:
    attacked = copy.deepcopy(gate_a_result)
    attacked["runner"] = "pcqr_exact_sparse_w3_deployment_delta_gate_a_v1_evil"
    _resign_top(attacked)

    with pytest.raises(ValueError, match="runner identity"):
        validate_sparse_delta_gate_a_result(attacked)
