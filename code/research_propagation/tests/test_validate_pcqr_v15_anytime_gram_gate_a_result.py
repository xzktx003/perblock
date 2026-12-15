from __future__ import annotations

import copy
from functools import lru_cache

import pytest

from research_propagation.run_pcqr_v15_anytime_gram_gate_a import _build_result
from research_propagation.validate_pcqr_v15_anytime_gram_gate_a_result import (
    canonical_hash,
    validate_v15_anytime_gram_gate_a_result,
)


def _valid_result() -> dict:
    return copy.deepcopy(_cached_valid_result())


@lru_cache(maxsize=1)
def _cached_valid_result() -> dict:
    return _build_result()


def _resign_top(payload: dict) -> dict:
    out = copy.deepcopy(payload)
    out["self_hash"] = ""
    out["self_hash"] = canonical_hash(out)
    return out


def test_valid_v15_anytime_gram_gate_a_receipt_passes() -> None:
    result = _valid_result()
    validate_v15_anytime_gram_gate_a_result(result)
    assert result["feasible_set_count"] == 84
    assert result["confidence_family_audit"]["dimension_bound"] == 9
    assert 84 not in result["confidence_family_audit"]["checkpoint_dimension_bounds"]


def test_self_hash_is_hash_with_self_hash_empty() -> None:
    result = _valid_result()
    unsigned = copy.deepcopy(result)
    observed = unsigned["self_hash"]
    unsigned["self_hash"] = ""
    assert observed == canonical_hash(unsigned)


def test_source_cost_and_top_level_resign_tamper_rejected() -> None:
    source_tamper = _valid_result()
    source_tamper["source_hashes"]["runner"] = "0" * 64
    with pytest.raises(ValueError, match="source hashes"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(source_tamper))

    cost_tamper = _valid_result()
    cost_tamper["costs"]["gpu_calls"] = 1
    with pytest.raises(ValueError, match="costs"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(cost_tamper))

    top_tamper = _valid_result()
    top_tamper["delta"] = 0.2
    with pytest.raises(ValueError, match="delta"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(top_tamper))

    confidence_tamper = _valid_result()
    confidence_tamper["confidence_family_audit"]["checkpoint_dimension_bounds"] = (84,)
    with pytest.raises(ValueError, match="confidence family audit"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(confidence_tamper))


def test_certificate_status_selected_set_and_delta_tamper_rejected() -> None:
    status_tamper = _valid_result()
    status_tamper["cases"][2]["certificate"]["status"] = "inconclusive"
    status_tamper["cases"][2]["summary"]["status"] = "inconclusive"
    with pytest.raises(ValueError, match="certificate hash|differs|status|summary"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(status_tamper))

    selected_tamper = _valid_result()
    selected_tamper["cases"][1]["certificate"]["selected_set_id"] = "set_m0_m2_m3"
    selected_tamper["cases"][1]["summary"]["selected_set_id"] = "set_m0_m2_m3"
    with pytest.raises(ValueError, match="certificate hash|differs|selected|summary"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(selected_tamper))

    case_delta_tamper = _valid_result()
    case_delta_tamper["cases"][0]["delta"] = 0.2
    with pytest.raises(ValueError, match="delta"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(case_delta_tamper))


def test_generated_count_consumed_hash_and_checkpoint_tamper_rejected() -> None:
    generated_tamper = _valid_result()
    generated_tamper["cases"][2]["summary"]["generated_probe_tensors"] += 3
    with pytest.raises(ValueError, match="costs|summary|generated"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(generated_tamper))

    consumed_hash_tamper = _valid_result()
    consumed_hash_tamper["cases"][3]["certificate"]["consumed_probe_bytes_hash"] = "0" * 64
    consumed_hash_tamper["cases"][3]["summary"]["consumed_probe_bytes_hash"] = "0" * 64
    with pytest.raises(ValueError, match="certificate hash|differs|consumed|summary"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(consumed_hash_tamper))

    checkpoint_tamper = _valid_result()
    checkpoint_tamper["cases"][4]["checkpoints"] = (128, 256)
    with pytest.raises(ValueError, match="checkpoints"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(checkpoint_tamper))

    checkpoint_hash_tamper = _valid_result()
    checkpoint_hash_tamper["cases"][0]["certificate"]["checkpoint_certificates"][0]["checkpoint_hash"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint hash|certificate hash|differs"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(checkpoint_hash_tamper))


def test_additive_control_exact_audit_and_case_order_are_strict() -> None:
    additive_tamper = _valid_result()
    additive_tamper["cases"][1]["additive_control"]["selected_set_id"] = "set_m0_m1_m2"
    with pytest.raises(ValueError, match="additive control"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(additive_tamper))

    audit_tamper = _valid_result()
    audit_tamper["cases"][0]["exact_coverage_audit"]["all_exact_values_inside_simultaneous_ci"] = False
    with pytest.raises(ValueError, match="exact coverage audit"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(audit_tamper))

    order_tamper = _valid_result()
    order_tamper["cases"][0], order_tamper["cases"][1] = order_tamper["cases"][1], order_tamper["cases"][0]
    with pytest.raises(ValueError, match="case order"):
        validate_v15_anytime_gram_gate_a_result(_resign_top(order_tamper))
