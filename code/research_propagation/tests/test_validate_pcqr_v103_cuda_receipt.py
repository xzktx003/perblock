from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

from research_propagation.tests.test_validate_pcqr_v102_cuda_receipt import (
    _finalize,
    _nonzero_receipt,
)
from research_propagation.validate_pcqr_v102_cuda_receipt import raw_tensor_sha256
from research_propagation.validate_pcqr_v103_cuda_receipt import validate_v103_receipt


REPO_ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = (
    REPO_ROOT
    / "code/research_propagation/results/pcqr_v103_single_module_cuda_protocol_20260916-101417/protocol.json"
)


def _case() -> tuple[dict, dict, dict]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    preflight_path = REPO_ROOT / protocol["preflight"]["path"]
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    receipt = _nonzero_receipt()
    receipt["runner"] = protocol["runner_version"]
    receipt["target_module"] = protocol["target_module"]
    receipt["protocol"].update(
        {
            "anchor_model_dir": protocol["anchor_model_dir"],
            "fp_model_dir": protocol["fp_model_dir"],
            "manifest_path": protocol["construction_manifest"],
            "target_module": protocol["target_module"],
            "physical_gpu": protocol["physical_gpu"],
        }
    )
    runtime_mapping = {
        "runner": "runner",
        "base_runner": "base_runner",
        "core": "core",
        "canonicalizer": "canonicalizer",
        "runner_test": "test",
        "base_test": "base_test",
        "canonicalizer_test": "canonicalizer_test",
        "git_head": "git_head",
    }
    receipt["source_hashes"] = {
        receipt_key: protocol["source_sha256"][protocol_key]
        for protocol_key, receipt_key in runtime_mapping.items()
    }
    receipt["disk_hashes_pre"] = copy.deepcopy(preflight["hashes"]["pre"])
    receipt["disk_hashes_post"] = copy.deepcopy(preflight["hashes"]["pre"])
    receipt["disk_hashes_equal"] = True

    scale_shape = preflight["anchor"]["pcqr_scales_shape"]
    scale_numel = scale_shape[0] * scale_shape[1]
    raw = b"\x00\x3c" * scale_numel
    payload = receipt["exact_transaction_payload"]
    payload.update(
        {
            "selected_code_flat_indices": [10, 20],
            "selected_code_directions": [1, -1],
            "selected_scale_group_indices": [4],
            "trial_scales_shape": scale_shape,
            "trial_scales_dtype": "torch.float16",
            "trial_scales_tensor_sha256": raw_tensor_sha256(
                shape=scale_shape,
                dtype="torch.float16",
                raw=raw,
            ),
            "trial_scales_raw_encoding": "fp16_uint16_little_endian_base64",
            "trial_scales_raw_base64": base64.b64encode(raw).decode("ascii"),
        }
    )
    code_shape = preflight["anchor"]["pcqr_codes_shape"]
    code_count = code_shape[0] * code_shape[1]
    trust = receipt["receipt"]["trust"]
    trust.update(
        {
            "step_code_flip_count": 2,
            "anchor_code_flip_count": 2,
            "code_count": code_count,
            "step_code_flip": 2 / code_count,
            "anchor_code_flip": 2 / code_count,
            "step_changed_scale_count": 1,
            "anchor_changed_scale_count": 1,
            "scale_group_count": scale_numel,
            "step_changed_scale_fraction": 1 / scale_numel,
            "anchor_changed_scale_fraction": 1 / scale_numel,
        }
    )
    _finalize(receipt)
    return protocol, receipt, preflight


def test_real_frozen_v103_contract_accepts_valid_runner_shaped_receipt() -> None:
    protocol, receipt, nested = _case()
    result = validate_v103_receipt(
        protocol,
        receipt,
        repo_root=REPO_ROOT,
        verify_current_sources=True,
        nested_preflight=nested,
    )
    assert result["receipt_integrity_and_execution_contract_passed"] is True
    assert result["heldout_evaluation_authorized"] is True
    assert result["heldout_quality_claim_allowed"] is False
    assert result["errors"] == []


def test_unsorted_support_or_missing_canonicalizer_source_is_rejected() -> None:
    protocol, receipt, nested = _case()
    receipt["exact_transaction_payload"]["selected_code_flat_indices"] = [20, 10]
    receipt["source_hashes"].pop("canonicalizer")
    _finalize(receipt)
    result = validate_v103_receipt(
        protocol,
        receipt,
        repo_root=REPO_ROOT,
        verify_current_sources=False,
        nested_preflight=nested,
    )
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["checks"]["canonical_payload"] is False
    assert result["checks"]["runtime_source_manifest_exact"] is False


def test_wrong_full_scale_geometry_is_rejected_even_with_valid_raw_hash() -> None:
    protocol, receipt, nested = _case()
    raw = b"\x00\x3c" * 4
    payload = receipt["exact_transaction_payload"]
    payload["trial_scales_shape"] = [2, 2]
    payload["trial_scales_tensor_sha256"] = raw_tensor_sha256(
        shape=[2, 2],
        dtype="torch.float16",
        raw=raw,
    )
    payload["trial_scales_raw_base64"] = base64.b64encode(raw).decode("ascii")
    _finalize(receipt)
    result = validate_v103_receipt(
        protocol,
        receipt,
        repo_root=REPO_ROOT,
        verify_current_sources=False,
        nested_preflight=nested,
    )
    assert result["receipt_integrity_and_execution_contract_passed"] is False
    assert result["checks"]["payload_scale_geometry"] is False


def test_missing_or_drifted_nested_preflight_is_rejected() -> None:
    protocol, receipt, nested = _case()
    missing = validate_v103_receipt(
        protocol,
        receipt,
        repo_root=REPO_ROOT,
        verify_current_sources=False,
        nested_preflight=None,
    )
    assert missing["receipt_integrity_and_execution_contract_passed"] is False
    assert missing["checks"]["nested_preflight"] is False

    nested["anchor"]["anchor_spec_hash"] = "0" * 64
    _finalize(nested)
    drifted = validate_v103_receipt(
        protocol,
        receipt,
        repo_root=REPO_ROOT,
        verify_current_sources=False,
        nested_preflight=nested,
    )
    assert drifted["receipt_integrity_and_execution_contract_passed"] is False
    assert drifted["checks"]["nested_preflight"] is False
