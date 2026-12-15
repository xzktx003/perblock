from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.pareto_code_proximal_refinement import tensor_sha256
from research_propagation.pcqr_sparse_deployment_delta import build_sparse_deployment_delta, sparse_output_tangent
from research_propagation.pcqr_v11_module_router import (
    DIRECT_STATISTICS_CONTRACT,
    ROUTER_VERSION,
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_certificate_hash,
)
from research_propagation.run_pcqr_packed_direct_delta_gate_c import build_result, canonical_hash
from research_propagation.run_pcqr_real_packed_sparse_delta_gate_b import (
    ROUTE_ORIGIN,
    ROUTE_SOURCE,
    TANGENT_BATCH,
    TANGENT_SEED,
    build_state_from_packed_tensors,
)
from research_propagation.validate_pcqr_packed_direct_delta_gate_c_result import validate_gate_c_result
from research_propagation.validate_pcqr_real_packed_identity import sha256_file


MODULE = "model.layers.0.self_attn.v_proj"
GROUP_SIZE = 128
BITS = 3


def _tiny_checkpoint(tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    out_features = 32
    groups = 2
    in_features = groups * GROUP_SIZE
    codes = torch.arange(out_features * in_features, dtype=torch.int64).reshape(out_features, in_features) % 8
    qzeros = (torch.arange(out_features * groups, dtype=torch.int64).reshape(out_features, groups) % 8) + 1
    scales = ((torch.arange(out_features * groups, dtype=torch.float32).reshape(out_features, groups) + 17.0) / 64.0).to(
        torch.float16
    )
    tensors = {
        f"{MODULE}.qweight": pack_weight_codes(codes),
        f"{MODULE}.qzeros": _pack_zero_codes((qzeros.t().contiguous() - 1), bits=BITS, packed_words=math.ceil(out_features * BITS / 32)),
        f"{MODULE}.scales": scales.t().contiguous(),
    }
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, model_dir / shard)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {name: shard for name in tensors}}, sort_keys=True),
        encoding="utf-8",
    )
    return model_dir, {"qweight": tensors[f"{MODULE}.qweight"], "qzeros": tensors[f"{MODULE}.qzeros"], "scales": tensors[f"{MODULE}.scales"]}


def _next_scale(current: torch.Tensor) -> tuple[float, float]:
    value = current.detach().cpu()
    for requested_step in (2.0**-8, 2.0**-7, 2.0**-6):
        trial = (value.float() * math.exp(requested_step)).to(dtype=value.dtype)
        if float(trial.item()) == float(value.item()):
            continue
        realized = math.log(float(trial.float().item()) / float(value.float().item()))
        if float((value.float() * math.exp(realized)).to(dtype=value.dtype).item()) == float(trial.item()):
            return float(realized), float(trial.item())
    raise AssertionError("scale fixture did not admit a representable next value")


def _route(state: Any, *, code: bool, scale: bool) -> BicardinalityRouteCertificate:
    row = 10
    group = 1
    in_features = int(state.current.codes.shape[1])
    groups = int(state.current.scales.shape[1])
    code_indices: tuple[int, ...] = ()
    code_directions: tuple[int, ...] = ()
    if code:
        offset = 11
        index = row * in_features + group * GROUP_SIZE + offset
        direction = 1 if int(state.current.codes.reshape(-1)[index].item()) < 7 else -1
        code_indices = (index,)
        code_directions = (direction,)
    scale_indices: tuple[int, ...] = ()
    scale_steps: tuple[float, ...] = ()
    scale_values: tuple[float, ...] = ()
    if scale:
        scale_index = row * groups + group
        step, storage = _next_scale(state.current.scales.reshape(-1)[scale_index])
        scale_indices = (scale_index,)
        scale_steps = (step,)
        scale_values = (storage,)
    limits = RoutingLimits(
        max_code_flips=max(1, len(code_indices)),
        max_flip_fraction=1.0,
        max_scale_groups=max(1, len(scale_indices)),
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1e-2,
        scale_alpha=1.0,
    )
    code_step = torch.zeros_like(state.current.codes, dtype=torch.float32)
    scale_step = torch.zeros_like(state.current.scales, dtype=torch.float32)
    for index, direction in zip(code_indices, code_directions, strict=True):
        code_step.reshape(-1)[index] = float(direction)
    for index, step in zip(scale_indices, scale_steps, strict=True):
        scale_step.reshape(-1)[index] = float(step)
    projected = torch.cat([code_step.reshape(-1), scale_step.reshape(-1)])
    zeros = torch.zeros_like(projected)
    unsigned = BicardinalityRouteCertificate(
        router_version=ROUTER_VERSION,
        module_name=MODULE,
        source_current_hash=state.current_hash(),
        anchor_spec_hash=state.anchor_spec.spec_hash(),
        limits=limits,
        code_budget=limits.max_code_flips,
        scale_budget=limits.max_scale_groups,
        selected_code_indices=code_indices,
        selected_code_directions=code_directions,
        selected_scale_group_indices=scale_indices,
        selected_scale_log_steps=scale_steps,
        selected_scale_storage_values=scale_values,
        selected_scale_storage_dtype=str(state.current.scales.dtype),
        touched_code_budget_boundary=bool(code_indices),
        touched_scale_budget_boundary=bool(scale_indices),
        target_step_hash=tensor_sha256(projected),
        projected_qparam_step_hash=tensor_sha256(projected),
        realized_scale_step_hash=tensor_sha256(scale_step),
        scale_costs_hash=tensor_sha256(torch.zeros_like(state.current.scales, dtype=torch.float32)),
        zero_objective=0.0,
        surrogate_trial_objective=-1.0,
        surrogate_objective_delta=-1.0,
        selected_increment_delta=-1.0,
        continuous_reconstruction_linear_delta=None,
        continuous_terminal_linear_delta=None,
        projected_reconstruction_linear_delta=None,
        projected_terminal_linear_delta=None,
        mgda_reason=ROUTE_ORIGIN,
        mgda_lambda=0.5,
        mgda_direction_hash=tensor_sha256(zeros),
        mgda_combined_gradient_hash=tensor_sha256(zeros),
        code_coordinate_count=int(state.current.codes.numel()),
        scale_coordinate_count=int(state.current.scales.numel()),
        statistics_reduction_contract=DIRECT_STATISTICS_CONTRACT,
        routing_statistics_hash=None,
        routable=True,
        reject_reason=None,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=route_certificate_hash(unsigned))


def _gate_b_fixture(tmp_path: Path) -> tuple[Path, Path]:
    model_dir, tensors = _tiny_checkpoint(tmp_path)
    state, metadata = build_state_from_packed_tensors(tensors)
    shard = "model-00001-of-00001.safetensors"
    generator = torch.Generator(device="cpu")
    generator.manual_seed(TANGENT_SEED)
    records = []
    for route_kind, route in (
        ("code_only", _route(state, code=True, scale=False)),
        ("scale_only", _route(state, code=False, scale=True)),
        ("code_and_scale_same_group", _route(state, code=True, scale=True)),
    ):
        cert = build_sparse_deployment_delta(state, route)
        x = torch.randn((TANGENT_BATCH, cert.in_features), generator=generator, dtype=torch.float64)
        tangent = sparse_output_tangent(x, cert)
        records.append(
            {
                "module_name": MODULE,
                "route_kind": route_kind,
                "route_origin": ROUTE_ORIGIN,
                "route_source": ROUTE_SOURCE,
                "shard": shard,
                "shard_sha256": sha256_file(model_dir / shard),
                "tensor_metadata": metadata,
                "state_hashes": {"source_current_hash": state.current_hash(), "anchor_spec_hash": state.anchor_spec.spec_hash()},
                "route": json.loads(json.dumps(dataclasses.asdict(route), default=str)),
                "route_certificate_hash": route.certificate_hash,
                "certificate": json.loads(json.dumps(dataclasses.asdict(cert), default=str)),
                "tangent_hash": tensor_sha256(tangent.float()),
                "costs": {
                    "slice_state_accounted_tensor_bytes": 123456,
                    "unpacked_quant_state_bytes": 23456,
                    "packed_tensor_bytes_loaded": 3456,
                },
            }
        )
    index_path = model_dir / "model.safetensors.index.json"
    gate_b = {
        "runner": "unit_gate_b",
        "model_dir": str(model_dir),
        "index_path": str(index_path),
        "route_origin": ROUTE_ORIGIN,
        "route_source": ROUTE_SOURCE,
        "records": records,
        "self_hash": "",
    }
    gate_b["self_hash"] = canonical_hash(gate_b)
    path = tmp_path / "gate_b_result.json"
    path.write_text(json.dumps(gate_b, sort_keys=True), encoding="utf-8")
    return model_dir, path


def _resign(payload: dict[str, Any]) -> dict[str, Any]:
    payload["self_hash"] = ""
    payload["self_hash"] = canonical_hash(payload)
    return payload


def test_gate_c_validator_accepts_independent_rebuild(tmp_path: Path) -> None:
    model_dir, gate_b_path = _gate_b_fixture(tmp_path)
    result = build_result(gate_b_receipt_path=gate_b_path, expected_model_dir=model_dir)
    validate_gate_c_result(result, expected_model_dir=model_dir, expected_gate_b_receipt=gate_b_path)
    assert result["costs"]["logical_packed_tensor_payload_bytes_materialized"] == 174
    assert result["costs"]["max_accounted_derived_tensor_bytes_per_group"] == result["records"][0]["costs"][
        "max_accounted_derived_tensor_bytes_per_group"
    ]
    assert result["costs"]["upstream_route_generation_cost_removed"] is False


@pytest.mark.parametrize(
    "mutation",
    ["route", "cost", "delta", "source", "receipt_hash"],
)
def test_gate_c_validator_rejects_resigned_tampering(tmp_path: Path, mutation: str) -> None:
    model_dir, gate_b_path = _gate_b_fixture(tmp_path)
    result = build_result(gate_b_receipt_path=gate_b_path, expected_model_dir=model_dir)
    tampered = json.loads(json.dumps(result))
    if mutation == "route":
        tampered["records"][0]["route_certificate_hash"] = "0" * 64
    elif mutation == "cost":
        tampered["records"][0]["costs"]["logical_packed_tensor_payload_bytes_materialized"] += 4
    elif mutation == "delta":
        tampered["records"][0]["certificate"]["group_records"][0]["delta_values_hex"][0] = "0x0.0p+0"
        cert = tampered["records"][0]["certificate"]
        cert["certificate_hash"] = "0" * 64
    elif mutation == "source":
        tampered["source_hashes"]["packed_direct_core"] = "f" * 64
    elif mutation == "receipt_hash":
        tampered["gate_b_receipt_sha256"] = "e" * 64
    _resign(tampered)
    with pytest.raises(ValueError):
        validate_gate_c_result(tampered, expected_model_dir=model_dir, expected_gate_b_receipt=gate_b_path)
