from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.run_pcqr_real_packed_sparse_delta_gate_b import (
    ROUTE_KINDS,
    canonical_hash,
    build_result,
)
from research_propagation.validate_pcqr_real_packed_sparse_delta_gate_b_result import validate_gate_b_result


MODULES = (
    "model.layers.0.self_attn.q_proj",
    "model.layers.27.self_attn.o_proj",
    "model.layers.35.mlp.down_proj",
)


def _write_tiny_checkpoint(root: Path) -> None:
    root.mkdir()
    tensors = {}
    weight_map = {}
    out_features = 2
    in_features = 128
    groups = 1
    for module_index, module in enumerate(MODULES):
        codes = torch.full((out_features, in_features), 3 + module_index % 2, dtype=torch.int64)
        codes[0, 0] = 2
        qweight = pack_weight_codes(codes)
        stored_zeros = torch.full((groups, out_features), 2, dtype=torch.int64)
        qzeros = _pack_zero_codes(stored_zeros, bits=3, packed_words=1)
        scales = torch.tensor([[0.25 + module_index * 0.125, -0.5 - module_index * 0.125]], dtype=torch.float16)
        for suffix, tensor in {"qweight": qweight, "qzeros": qzeros, "scales": scales}.items():
            name = f"{module}.{suffix}"
            tensors[name] = tensor
            weight_map[name] = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / "model-00001-of-00001.safetensors"))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )


def _resign(result: dict) -> dict:
    attacked = copy.deepcopy(result)
    attacked["self_hash"] = ""
    attacked["self_hash"] = canonical_hash(attacked)
    return attacked


def test_gate_b_builds_and_validates_tiny_real_packed_checkpoint(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_tiny_checkpoint(model_dir)
    result = build_result(model_dir, MODULES)
    assert result["cpu_only"] is True
    assert result["cuda_used"] is False
    assert result["checkpoint_modified"] is False
    assert result["pre_post_shard_hashes_equal"] is True
    assert [record["route_kind"] for record in result["records"]] == list(ROUTE_KINDS)
    assert result["costs"]["full_candidate_weight_tensors"] == 0
    assert result["costs"]["full_dense_delta_tensors"] == 0
    assert result["costs"]["candidate_checkpoint_bytes"] == 0
    assert result["costs"]["touched_group_dense_delta_bytes"] > 0
    assert result["costs"]["avoided_dense_candidate_weight_bytes"] > result["costs"]["touched_group_dense_delta_bytes"]
    assert result["costs"]["slice_state_accounted_tensor_bytes"] > result["costs"]["unpacked_quant_state_bytes"]
    assert all(record["certificate"]["nonzero_delta_values"] > 0 for record in result["records"])
    assert all(record["max_abs_tangent_error"] <= 1e-12 for record in result["records"])
    validate_gate_b_result(result, expected_model_dir=model_dir)


def test_gate_b_validator_rejects_resigned_route_origin_attack(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_tiny_checkpoint(model_dir)
    result = build_result(model_dir, MODULES)
    attacked = copy.deepcopy(result)
    attacked["records"][0]["route_origin"] = "synthetic_cuda_router"
    attacked = _resign(attacked)
    with pytest.raises(ValueError, match="route_origin"):
        validate_gate_b_result(attacked, expected_model_dir=model_dir)


def test_gate_b_validator_rejects_resigned_nested_delta_attack(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_tiny_checkpoint(model_dir)
    result = build_result(model_dir, MODULES)
    attacked = copy.deepcopy(result)
    first_record = attacked["records"][0]["certificate"]["group_records"][0]
    first_values = list(first_record["delta_values_hex"])
    first_values[0] = float(123.0).hex()
    first_record["delta_values_hex"] = first_values
    # Simulate a top-level resigning attacker; the independent validator must
    # still rebuild and reject the nested sparse/tangent payload.
    attacked = _resign(attacked)
    with pytest.raises(ValueError):
        validate_gate_b_result(attacked, expected_model_dir=model_dir)


def test_gate_b_validator_rejects_resigned_route_selection_attack(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_tiny_checkpoint(model_dir)
    result = build_result(model_dir, MODULES)
    attacked = copy.deepcopy(result)
    attacked["records"][2]["route"]["selected_code_directions"] = [-1]
    attacked = _resign(attacked)
    with pytest.raises(ValueError):
        validate_gate_b_result(attacked, expected_model_dir=model_dir)


def test_gate_b_validator_rejects_resigned_cost_attack(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_tiny_checkpoint(model_dir)
    result = build_result(model_dir, MODULES)
    attacked = copy.deepcopy(result)
    attacked["records"][0]["costs"]["slice_state_accounted_tensor_bytes"] = 0
    attacked = _resign(attacked)
    with pytest.raises(ValueError, match="cost envelope"):
        validate_gate_b_result(attacked, expected_model_dir=model_dir)


def test_gate_b_validator_binds_expected_model_directory(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    other_dir = tmp_path / "other-model"
    _write_tiny_checkpoint(model_dir)
    _write_tiny_checkpoint(other_dir)
    result = build_result(model_dir, MODULES)
    with pytest.raises(ValueError, match="frozen expected checkpoint"):
        validate_gate_b_result(result, expected_model_dir=other_dir)


def test_gate_b_validator_rejects_attestation_boundary_or_invalid_time(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_tiny_checkpoint(model_dir)
    result = build_result(model_dir, MODULES)

    boundary_attack = copy.deepcopy(result)
    boundary_attack["attestation_boundary"] = "all metadata is trusted"
    boundary_attack = _resign(boundary_attack)
    with pytest.raises(ValueError, match="attestation boundary"):
        validate_gate_b_result(boundary_attack, expected_model_dir=model_dir)

    invalid_time = copy.deepcopy(result)
    invalid_time["created_utc"] = "not-a-time"
    invalid_time = _resign(invalid_time)
    with pytest.raises(ValueError, match="created_utc"):
        validate_gate_b_result(invalid_time, expected_model_dir=model_dir)
