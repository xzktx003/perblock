from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path

from research_propagation.validate_pcqr_v102_cuda_receipt import (
    FROZEN_SOURCE_PATHS,
    canonical_json_hash,
    raw_tensor_sha256,
    sha256_file,
    validate_receipt,
)


def _protocol() -> dict:
    return {
        "runner_version": "pcqr_v102_single_module_runner_v3",
        "physical_gpu": "2",
        "target_module": "model.layers.28.self_attn.o_proj",
        "anchor_model_dir": "anchor",
        "fp_model_dir": "fp",
        "construction_manifest": "manifest.json",
        "configuration": {
            "bits": 3,
            "group_size": 128,
            "max_code_flips": 512,
            "max_code_flip_fraction": 5e-5,
            "max_scale_groups": 32,
            "max_scale_fraction": 4e-4,
            "scale_alpha": 1.0,
            "initial_trust_radius": 1.0,
            "max_abs_log_scale_step": 1e-3,
            "damping": 1e-6,
            "abs_norm_eps": 1e-12,
            "rel_norm_eps": 0.0,
            "step_response_ratio": 0.01,
            "anchor_response_ratio": 0.01,
            "terminal_nll_tolerance": 1e-4,
            "rho_accept": 0.25,
            "rho_high": 0.75,
            "min_pred_magnitude": 1e-7,
            "bias_atol": 1e-6,
            "bias_rtol": 1e-6,
            "kernel_audit_atol": 0.02,
            "kernel_audit_rtol": 0.02,
        },
        "counts_contract": {
            "baseline_forward": 3,
            "backward": 3,
            "proposal_attempt": 1,
            "proposal_returned_max": 1,
            "trial_materialization_max": 1,
            "true_terminal_calls_max": 1,
            "replay_forward_if_called": 3,
            "candidate_checkpoint_bytes": 0,
        },
        "source_sha256": {
            "runner": "1" * 64,
            "core": "2" * 64,
            "runner_test": "3" * 64,
        },
        "allowed_statuses": ["nonzero_commit", "rollback", "zero", "reject", "hard_fail"],
    }


def _runner_config() -> dict:
    return {
        "anchor_model_dir": "anchor",
        "fp_model_dir": "fp",
        "manifest_path": "manifest.json",
        "target_module": "model.layers.28.self_attn.o_proj",
        "physical_gpu": "2",
        "max_code_flips": 512,
        "max_flip_fraction": 5e-5,
        "max_scale_groups": 32,
        "max_scale_fraction": 4e-4,
        "scale_alpha": 1.0,
        "initial_trust_radius": 1.0,
        "max_abs_log_scale_step": 1e-3,
        "damping": 1e-6,
        "abs_norm_eps": 1e-12,
        "rel_norm_eps": 0.0,
        "step_response_ratio": 0.01,
        "anchor_response_ratio": 0.01,
        "step_code_flip_ratio": 5e-5,
        "anchor_code_flip_ratio": 5e-5,
        "nll_tolerance": 1e-4,
        "rho_accept": 0.25,
        "rho_high": 0.75,
        "min_pred_magnitude": 1e-7,
        "bias_atol": 1e-6,
        "bias_rtol": 1e-6,
        "kernel_audit_atol": 0.02,
        "kernel_audit_rtol": 0.02,
    }


def _finalize(receipt: dict) -> dict:
    receipt["selfhash"] = canonical_json_hash(receipt)
    return receipt


def _validate(protocol: dict, receipt: dict) -> dict:
    return validate_receipt(
        protocol,
        receipt,
        verify_current_sources=False,
        frozen_tracked_hashes={"anchor": "7" * 64},
    )


def _nonzero_receipt() -> dict:
    raw = b"\x01\x00\x02\x00\x03\x00\x04\x00"
    payload = {
        "source_current_hash": "a" * 64,
        "trial_hash": "b" * 64,
        "certificate_hash": "c" * 64,
        "selected_code_flat_indices": [10, 20],
        "selected_code_directions": [1, -1],
        "selected_scale_group_indices": [4],
        "trial_scales_shape": [2, 2],
        "trial_scales_dtype": "torch.bfloat16",
        "trial_scales_tensor_sha256": raw_tensor_sha256(shape=[2, 2], dtype="torch.bfloat16", raw=raw),
        "trial_scales_raw_encoding": "bf16_uint16_little_endian_base64",
        "trial_scales_raw_base64": base64.b64encode(raw).decode("ascii"),
    }
    trust = {
        "accepted": True,
        "step_code_flip_count": 2,
        "anchor_code_flip_count": 2,
        "step_code_flip": 2e-5,
        "anchor_code_flip": 2e-5,
        "step_changed_scale_count": 1,
        "anchor_changed_scale_count": 1,
        "step_changed_scale_fraction": 1e-5,
        "anchor_changed_scale_fraction": 1e-5,
        "step_max_abs_log_scale_drift": 5e-4,
        "anchor_max_abs_log_scale_drift": 5e-4,
    }
    tx = {
        "kind": "nonzero",
        "success": True,
        "reason": "nonzero_trial_committed",
        "reconstruction_delta": -1.0,
        "hard_terminal_linear_delta": -1e-5,
        "trust": trust,
        "anchor_hash_before": "d" * 64,
        "anchor_hash_after": "d" * 64,
        "current_hash_before": "a" * 64,
        "current_hash_after": "b" * 64,
        "trial_hash": "b" * 64,
        "certificate_hash": "c" * 64,
        "changed_scale_groups": 1,
        "true_terminal_start": 1.0,
        "true_terminal_end": 0.99999,
        "rho": 1.0,
        "decision": "commit_keep_radius",
        "true_terminal_calls": 1,
        "rollback": False,
    }
    return _finalize(
        {
            "runner": "pcqr_v102_single_module_runner_v3",
            "status": "nonzero_commit",
            "failure": None,
            "target_module": "model.layers.28.self_attn.o_proj",
            "protocol": _runner_config(),
            "counts": {
                "baseline_forward": 3,
                "replay_forward": 3,
                "full_forward": 6,
                "backward": 3,
                "replay_attempt": 1,
                "true_terminal_calls": 1,
                "proposal_attempt": 1,
                "proposal_returned": 1,
                "materialization": 1,
                "local_kernel_forward": 2,
                "certificate_copy_cpu_bytes": 32,
            },
            "receipt": tx,
            "exact_transaction_payload": payload,
            "pre_restore_hashes": {"qweight": "e" * 64, "scales": "f" * 64, "qzeros": "0" * 64},
            "post_restore_hashes": {"qweight": "e" * 64, "scales": "f" * 64, "qzeros": "0" * 64},
            "restored": True,
            "disk_hashes_pre": {"anchor": "7" * 64},
            "disk_hashes_post": {"anchor": "7" * 64},
            "disk_hashes_equal": True,
            "artifact_bytes": {"receipt_json": 1234, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
            "source_hashes": {"runner": "1" * 64, "core": "2" * 64, "test": "3" * 64},
        }
    )


def test_valid_nonzero_receipt_authorizes_only_heldout_protocol() -> None:
    result = _validate(_protocol(), _nonzero_receipt())
    assert result["receipt_integrity_and_execution_contract_passed"] is True
    assert result["method_outcome"] == "construction_nonzero_commit"
    assert result["heldout_evaluation_authorized"] is True
    assert result["heldout_quality_claim_allowed"] is False
    assert result["errors"] == []


def test_tampered_selfhash_and_scale_payload_are_rejected() -> None:
    receipt = _nonzero_receipt()
    receipt["exact_transaction_payload"]["trial_scales_raw_base64"] = base64.b64encode(b"badbytes").decode("ascii")
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["checks"]["receipt_selfhash"] is False
    assert result["checks"]["payload_scale_bytes_valid"] is False


def test_restore_or_disk_mutation_invalidates_any_commit() -> None:
    receipt = _nonzero_receipt()
    receipt["restored"] = False
    receipt["disk_hashes_post"] = {"anchor": "8" * 64}
    _finalize(receipt)
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["heldout_evaluation_authorized"] is False
    assert result["checks"]["module_restored"] is False
    assert result["checks"]["disk_hashes_unchanged"] is False


def test_zero_is_valid_but_informative_negative() -> None:
    receipt = _nonzero_receipt()
    receipt.update(
        {
            "status": "zero",
            "failure": "ValueError('MGDA has no common descent')",
            "receipt": None,
            "exact_transaction_payload": None,
        }
    )
    receipt["counts"].update(
        {
            "replay_forward": 0,
            "full_forward": 3,
            "replay_attempt": 0,
            "true_terminal_calls": 0,
            "proposal_returned": 0,
            "materialization": 0,
            "local_kernel_forward": 1,
            "certificate_copy_cpu_bytes": 0,
        }
    )
    _finalize(receipt)
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is True
    assert result["method_outcome"] == "informative_negative_result"
    assert result["heldout_evaluation_authorized"] is False


def test_hard_fail_never_passes_execution_contract() -> None:
    receipt = _nonzero_receipt()
    receipt["status"] = "hard_fail"
    receipt["failure"] = "RuntimeError('packed callback failed')"
    _finalize(receipt)
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["method_outcome"] == "invalid_or_incomplete_execution"
    assert result["checks"]["hard_fail_never_passes_execution_contract"] is False


def test_payload_hash_formula_matches_runner_header_contract() -> None:
    raw = b"\x00\x01\x02\x03"
    expected = hashlib.sha256(b"(1, 2)|torch.bfloat16|" + raw).hexdigest()
    assert raw_tensor_sha256(shape=[1, 2], dtype="torch.bfloat16", raw=raw) == expected


def test_frozen_config_or_source_mismatch_is_rejected() -> None:
    receipt = copy.deepcopy(_nonzero_receipt())
    receipt["protocol"]["max_code_flips"] = 511
    receipt["source_hashes"]["core"] = "9" * 64
    _finalize(receipt)
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["checks"]["frozen_config_matches"] is False
    assert result["checks"]["receipt_sources_match_frozen"] is False


def test_disk_hash_universe_must_equal_frozen_preflight() -> None:
    receipt = _nonzero_receipt()
    receipt["disk_hashes_pre"] = {"dummy-only": "7" * 64}
    receipt["disk_hashes_post"] = {"dummy-only": "7" * 64}
    _finalize(receipt)
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["checks"]["disk_hashes_unchanged"] is True
    assert result["checks"]["disk_hashes_match_frozen_preflight"] is False


def test_nonzero_failure_or_internal_terminal_count_mismatch_is_rejected() -> None:
    receipt = _nonzero_receipt()
    receipt["failure"] = "restore_failed=forged"
    receipt["receipt"]["true_terminal_calls"] = 0
    _finalize(receipt)
    result = _validate(_protocol(), receipt)
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["checks"]["nonzero_identity"] is False
    assert result["checks"]["transaction_terminal_count_link"] is False


def test_repository_sources_still_match_frozen_protocol() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    protocol_path = (
        repo_root
        / "code/research_propagation/results/pcqr_v102_single_module_cuda_protocol_20260916-052935/protocol.json"
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol["source_sha256"]
    for key, relative in FROZEN_SOURCE_PATHS.items():
        assert sha256_file(repo_root / relative) == expected[key]

    preflight_path = repo_root / FROZEN_SOURCE_PATHS["v3_preflight_file"]
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    assert preflight["selfhash"] == expected["v3_preflight_selfhash"]
    assert canonical_json_hash(preflight) == preflight["selfhash"]
