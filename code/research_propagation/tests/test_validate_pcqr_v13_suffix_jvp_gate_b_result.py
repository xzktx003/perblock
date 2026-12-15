from __future__ import annotations

import copy
import dataclasses

import pytest

from research_propagation.pcqr_v13_suffix_jvp import SuffixJVPCertificate, certificate_hash
from research_propagation.run_pcqr_v13_suffix_jvp_gate_b import _build_result
from research_propagation.validate_pcqr_v13_suffix_jvp_gate_b_result import canonical_hash, validate_gate_b_result


def _valid_result() -> dict:
    return _build_result()


def _resign_top(payload: dict) -> dict:
    out = copy.deepcopy(payload)
    out["self_hash"] = ""
    out["self_hash"] = canonical_hash(out)
    return out


def test_valid_gate_b_receipt_passes_independent_rebuild() -> None:
    validate_gate_b_result(_valid_result())


def test_result_self_hash_is_hash_with_self_hash_empty() -> None:
    result = _valid_result()
    unsigned = copy.deepcopy(result)
    observed = unsigned["self_hash"]
    unsigned["self_hash"] = ""
    assert observed == canonical_hash(unsigned)


def test_local_suffix_certificate_resign_and_top_resign_is_rejected() -> None:
    result = _valid_result()
    tampered = copy.deepcopy(result)
    cert_payload = tampered["result"]["certificates"]["suffix_jvp_a"]
    cert = SuffixJVPCertificate(**cert_payload)
    altered = dataclasses.replace(cert, source_hash="0" * 64, certificate_hash="")
    altered = dataclasses.replace(altered, certificate_hash=certificate_hash(altered))
    tampered["result"]["certificates"]["suffix_jvp_a"] = dataclasses.asdict(altered)
    tampered = _resign_top(tampered)

    with pytest.raises(ValueError, match="source hash mismatch"):
        validate_gate_b_result(tampered)


def test_resigned_suffix_metric_and_memory_accounting_tampering_is_rejected() -> None:
    metric_tamper = copy.deepcopy(_valid_result())
    cert_payload = metric_tamper["result"]["certificates"]["suffix_jvp_a"]
    cert = SuffixJVPCertificate(**cert_payload)
    altered = dataclasses.replace(cert, abs_error=0.0, certificate_hash="")
    altered = dataclasses.replace(altered, certificate_hash=certificate_hash(altered))
    metric_tamper["result"]["certificates"]["suffix_jvp_a"] = dataclasses.asdict(altered)
    metric_tamper = _resign_top(metric_tamper)
    with pytest.raises(ValueError, match="deterministic field mismatch"):
        validate_gate_b_result(metric_tamper)

    memory_tamper = copy.deepcopy(_valid_result())
    memory_tamper["result"]["costs"]["memory_bytes_approx"] += 8
    memory_tamper = _resign_top(memory_tamper)
    with pytest.raises(ValueError, match="memory byte accounting"):
        validate_gate_b_result(memory_tamper)


def test_cost_source_and_selection_tamper_attacks_are_rejected() -> None:
    cost_tamper = _resign_top(_valid_result())
    cost_tamper["result"]["costs"]["gpu_calls"] = 1
    cost_tamper = _resign_top(cost_tamper)
    with pytest.raises(ValueError, match="cost gpu_calls"):
        validate_gate_b_result(cost_tamper)

    source_tamper = copy.deepcopy(_valid_result())
    source_tamper["source_hashes"]["runner"] = "1" * 64
    source_tamper["source_manifest_hash"] = canonical_hash(source_tamper["source_hashes"])
    source_tamper["result"]["hashes"]["source_manifest_hash"] = source_tamper["source_manifest_hash"]
    source_tamper = _resign_top(source_tamper)
    with pytest.raises(ValueError, match="source hashes mismatch"):
        validate_gate_b_result(source_tamper)

    selection_tamper = copy.deepcopy(_valid_result())
    selection_tamper["result"]["gnpir_selected_pair"] = ["m2", "m3"]
    selection_tamper["result"]["selection_changed_by_cross_term"] = False
    selection_tamper = _resign_top(selection_tamper)
    with pytest.raises(ValueError, match="GNPIR selection|selection-change"):
        validate_gate_b_result(selection_tamper)


def test_gn_selection_certificate_tamper_with_top_resign_is_rejected() -> None:
    result = _valid_result()
    tampered = copy.deepcopy(result)
    gn = tampered["result"]["certificates"]["gn_pair_selection"]
    gn["selected_pair_hash"] = gn["pair_universe"][-1]["pair_hash"]
    gn["selected_pair"] = copy.deepcopy(gn["pair_universe"][-1])
    tampered = _resign_top(tampered)

    with pytest.raises(ValueError, match="selection certificate hash|disagrees|differs"):
        validate_gate_b_result(tampered)
