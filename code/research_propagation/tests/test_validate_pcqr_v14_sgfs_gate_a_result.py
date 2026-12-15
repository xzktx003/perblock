from __future__ import annotations

import copy

import pytest

from research_propagation.run_pcqr_v14_sgfs_gate_a import _build_result
from research_propagation.validate_pcqr_v14_sgfs_gate_a_result import canonical_hash, validate_v14_sgfs_gate_a_result


def _valid_result() -> dict:
    return _build_result()


def _resign_top(payload: dict) -> dict:
    out = copy.deepcopy(payload)
    out["self_hash"] = ""
    out["self_hash"] = canonical_hash(out)
    return out


def test_valid_v14_sgfs_receipt_passes() -> None:
    validate_v14_sgfs_gate_a_result(_valid_result())


def test_self_hash_is_hash_with_self_hash_empty() -> None:
    result = _valid_result()
    unsigned = copy.deepcopy(result)
    observed = unsigned["self_hash"]
    unsigned["self_hash"] = ""
    assert observed == canonical_hash(unsigned)


def test_cost_source_case_status_and_selected_pair_tamper_rejected() -> None:
    cost_tamper = _valid_result()
    cost_tamper["costs"]["gpu_calls"] = 1
    with pytest.raises(ValueError, match="costs"):
        validate_v14_sgfs_gate_a_result(_resign_top(cost_tamper))

    source_tamper = _valid_result()
    source_tamper["source_hashes"]["runner"] = "0" * 64
    with pytest.raises(ValueError, match="source hashes"):
        validate_v14_sgfs_gate_a_result(_resign_top(source_tamper))

    status_tamper = _valid_result()
    status_tamper["cases"][1]["certificate"]["status"] = "inconclusive"
    with pytest.raises(ValueError, match="certificate hash|differs|status"):
        validate_v14_sgfs_gate_a_result(_resign_top(status_tamper))

    selected_tamper = _valid_result()
    selected_tamper["cases"][1]["certificate"]["selected_pair"] = None
    selected_tamper["cases"][1]["certificate"]["selected_pair_hash"] = None
    with pytest.raises(ValueError, match="self_hash|certificate hash|differs|selected"):
        validate_v14_sgfs_gate_a_result(_resign_top(selected_tamper))


def test_ci_probe_count_alpha_and_covariance_audit_tamper_rejected() -> None:
    ci_tamper = _valid_result()
    score = ci_tamper["cases"][0]["certificate"]["pair_universe"][0]["fold_scores"][0]
    score["q_ci_upper"] = score["q_ci_upper"] + 1.0
    pair = ci_tamper["cases"][0]["certificate"]["pair_universe"][0]
    pair["pair_hash"] = "0" * 64
    with pytest.raises(ValueError, match="certificate hash|pair hash|differs|covariance"):
        validate_v14_sgfs_gate_a_result(_resign_top(ci_tamper))

    probe_count_tamper = _valid_result()
    probe_count_tamper["cases"][1]["certificate"]["probe_count"] = 64
    probe_count_tamper["cases"][1]["certificate"]["certificate_hash"] = "0" * 64
    with pytest.raises(ValueError, match="certificate hash|differs|probe"):
        validate_v14_sgfs_gate_a_result(_resign_top(probe_count_tamper))

    alpha_tamper = _valid_result()
    alpha_tamper["alpha"] = 0.2
    with pytest.raises(ValueError, match="alpha"):
        validate_v14_sgfs_gate_a_result(_resign_top(alpha_tamper))

    audit_tamper = _valid_result()
    audit_tamper["cases"][0]["covariance_audit"]["all_exact_values_inside_simultaneous_ci"] = False
    with pytest.raises(ValueError, match="covariance audit"):
        validate_v14_sgfs_gate_a_result(_resign_top(audit_tamper))


def test_case_order_and_large_r_audit_fields_are_strict() -> None:
    order_tamper = _valid_result()
    order_tamper["cases"][0], order_tamper["cases"][1] = order_tamper["cases"][1], order_tamper["cases"][0]
    with pytest.raises(ValueError, match="case order"):
        validate_v14_sgfs_gate_a_result(_resign_top(order_tamper))

    count_tamper = _valid_result()
    count_tamper["cases"][0]["covariance_audit"]["nonzero_pair_fold_count"] = 0
    with pytest.raises(ValueError, match="covariance audit"):
        validate_v14_sgfs_gate_a_result(_resign_top(count_tamper))
