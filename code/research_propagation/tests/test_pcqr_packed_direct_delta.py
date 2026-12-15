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
from research_propagation.pcqr_packed_direct_delta import (
    _float32_step_hash,
    build_packed_direct_sparse_delta,
    packed_direct_certificate_hash,
    packed_direct_output_tangent,
    validate_packed_direct_delta,
)
from research_propagation.pcqr_sparse_deployment_delta import (
    build_sparse_deployment_delta,
    sparse_output_tangent,
)
from research_propagation.pcqr_v11_module_router import (
    DIRECT_STATISTICS_CONTRACT,
    ROUTER_VERSION,
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_certificate_hash,
)
from research_propagation.run_pcqr_real_packed_sparse_delta_gate_b import build_state_from_packed_tensors


MODULE = "model.layers.0.self_attn.v_proj"
GROUP_SIZE = 128
BITS = 3


def _tiny_checkpoint(
    tmp_path: Path,
    *,
    groups: int = 2,
    out_features: int = 32,
    scale_dtype: torch.dtype = torch.float16,
) -> tuple[Path, dict[str, str], dict[str, torch.Tensor]]:
    in_features = groups * GROUP_SIZE
    codes = torch.arange(out_features * in_features, dtype=torch.int64).reshape(out_features, in_features) % 8
    qzeros = (torch.arange(out_features * groups, dtype=torch.int64).reshape(out_features, groups) % 8) + 1
    scales = (torch.arange(out_features * groups, dtype=torch.float32).reshape(out_features, groups) + 17.0) / 64.0
    scales = scales.to(scale_dtype)

    qweight = pack_weight_codes(codes)
    qzeros_packed = _pack_zero_codes((qzeros.t().contiguous() - 1), bits=BITS, packed_words=math.ceil(out_features * BITS / 32))
    scales_packed = scales.t().contiguous()
    tensors = {
        f"{MODULE}.qweight": qweight,
        f"{MODULE}.qzeros": qzeros_packed,
        f"{MODULE}.scales": scales_packed,
    }
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, model_dir / shard)
    weight_map = {name: shard for name in tensors}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )
    return model_dir, weight_map, {"qweight": qweight, "qzeros": qzeros_packed, "scales": scales_packed}


def _next_scale(current: torch.Tensor) -> tuple[float, float]:
    value = current.detach().cpu()
    for requested_step in (2.0**-8, 2.0**-7, 2.0**-6, 2.0**-5):
        trial = (value.float() * math.exp(requested_step)).to(dtype=value.dtype)
        if float(trial.item()) != float(value.item()):
            realized = math.log(float(trial.float().item()) / float(value.float().item()))
            reproduced = (value.float() * math.exp(realized)).to(dtype=value.dtype)
            if float(reproduced.item()) == float(trial.item()):
                return float(realized), float(trial.item())
    raise AssertionError("test scale did not admit a representable next value")


def _route(
    state: Any,
    *,
    row: int,
    group: int,
    code_offsets: tuple[int, ...] = (),
    scale: bool = False,
) -> BicardinalityRouteCertificate:
    in_features = int(state.current.codes.shape[1])
    groups = int(state.current.scales.shape[1])
    code_indices = tuple(row * in_features + group * GROUP_SIZE + offset for offset in code_offsets)
    code_directions = tuple(1 if int(state.current.codes[row, group * GROUP_SIZE + offset].item()) < 7 else -1 for offset in code_offsets)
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
        max_code_flips=len(code_indices),
        max_flip_fraction=1.0,
        max_scale_groups=len(scale_indices),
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
    zeros_joined = torch.zeros_like(projected)
    unsigned = BicardinalityRouteCertificate(
        router_version=ROUTER_VERSION,
        module_name=MODULE,
        source_current_hash=state.current_hash(),
        anchor_spec_hash=state.anchor_spec.spec_hash(),
        limits=limits,
        code_budget=len(code_indices),
        scale_budget=len(scale_indices),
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
        mgda_reason="unit_test_packed_direct",
        mgda_lambda=0.5,
        mgda_direction_hash=tensor_sha256(zeros_joined),
        mgda_combined_gradient_hash=tensor_sha256(zeros_joined),
        code_coordinate_count=int(state.current.codes.numel()),
        scale_coordinate_count=int(state.current.scales.numel()),
        statistics_reduction_contract=DIRECT_STATISTICS_CONTRACT,
        routing_statistics_hash=None,
        routable=True,
        reject_reason=None,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=route_certificate_hash(unsigned))


@pytest.mark.parametrize(
    ("row", "group", "code_offsets", "scale"),
    [
        (10, 0, (10,), False),
        (21, 1, (), True),
        (10, 0, (10,), True),
    ],
)
def test_packed_direct_matches_full_sparse_oracle(
    tmp_path: Path,
    row: int,
    group: int,
    code_offsets: tuple[int, ...],
    scale: bool,
) -> None:
    model_dir, weight_map, tensors = _tiny_checkpoint(tmp_path)
    state, _ = build_state_from_packed_tensors(tensors)
    route = _route(state, row=row, group=group, code_offsets=code_offsets, scale=scale)

    packed = build_packed_direct_sparse_delta(model_dir=model_dir, weight_map=weight_map, module_name=MODULE, route=route)
    full = build_sparse_deployment_delta(state, route)
    validate_packed_direct_delta(packed)

    assert packed.full_module_unpack_count == 0
    assert packed.full_candidate_weight_tensors == 0
    assert packed.materialization_calls == 0
    assert packed.candidate_checkpoint_bytes == 0
    assert packed.affected_groups == full.affected_groups
    assert packed.group_records[0].delta_values_hex == full.group_records[0].delta_values_hex
    assert packed.group_records[0].current_group_hash == full.group_records[0].current_group_hash
    assert packed.group_records[0].trial_group_hash == full.group_records[0].trial_group_hash
    assert packed.group_records[0].delta_group_hash == full.group_records[0].delta_group_hash

    x = torch.randn((3, packed.in_features), generator=torch.Generator().manual_seed(1234), dtype=torch.float64)
    assert torch.equal(packed_direct_output_tangent(x, packed), sparse_output_tangent(x, full))


def test_cross_word_qweight_and_qzero_extraction_are_exact(tmp_path: Path) -> None:
    model_dir, weight_map, tensors = _tiny_checkpoint(tmp_path)
    state, _ = build_state_from_packed_tensors(tensors)
    route = _route(state, row=10, group=0, code_offsets=(10,), scale=False)

    packed = build_packed_direct_sparse_delta(model_dir=model_dir, weight_map=weight_map, module_name=MODULE, route=route)

    record = packed.group_records[0]
    assert record.qweight_word_start == 0
    assert record.qweight_word_end == 12
    assert record.qzero_word_indices == (0, 1)
    assert record.zero_point == int(state.current.qzeros[10, 0].item())
    assert record.delta_values_hex == build_sparse_deployment_delta(state, route).group_records[0].delta_values_hex


def test_rejects_tampered_route_delta_source_shard_and_cost(tmp_path: Path) -> None:
    model_dir, weight_map, tensors = _tiny_checkpoint(tmp_path)
    state, _ = build_state_from_packed_tensors(tensors)
    route = _route(state, row=10, group=0, code_offsets=(10,), scale=True)
    shard_hash = build_packed_direct_sparse_delta(
        model_dir=model_dir,
        weight_map=weight_map,
        module_name=MODULE,
        route=route,
    ).shard_sha256

    tampered_route = dataclasses.replace(route, selected_code_directions=(-route.selected_code_directions[0],))
    with pytest.raises(ValueError, match="route certificate hash mismatch"):
        build_packed_direct_sparse_delta(model_dir=model_dir, weight_map=weight_map, module_name=MODULE, route=tampered_route)

    source_tampered = dataclasses.replace(route, source_current_hash="0" * 64)
    with pytest.raises(ValueError, match="route certificate hash mismatch"):
        build_packed_direct_sparse_delta(model_dir=model_dir, weight_map=weight_map, module_name=MODULE, route=source_tampered)

    cert = build_packed_direct_sparse_delta(model_dir=model_dir, weight_map=weight_map, module_name=MODULE, route=route)
    bad_record = dataclasses.replace(cert.group_records[0], delta_values_hex=("0x0.0p+0",) * GROUP_SIZE)
    bad_cert = dataclasses.replace(cert, group_records=(bad_record,))
    with pytest.raises(ValueError, match="certificate hash mismatch"):
        validate_packed_direct_delta(bad_cert)

    bad_cost = dataclasses.replace(
        cert,
        read_receipt=dataclasses.replace(
            cert.read_receipt,
            logical_tensor_payload_bytes_materialized=cert.read_receipt.logical_tensor_payload_bytes_materialized + 4,
        ),
        certificate_hash="",
    )
    bad_cost = dataclasses.replace(bad_cost, certificate_hash=packed_direct_certificate_hash(bad_cost))
    with pytest.raises(ValueError, match="logical payload byte accounting mismatch"):
        validate_packed_direct_delta(bad_cost)

    save_file({f"{MODULE}.qweight": tensors["qweight"] + 1, f"{MODULE}.qzeros": tensors["qzeros"], f"{MODULE}.scales": tensors["scales"]}, model_dir / weight_map[f"{MODULE}.qweight"])
    with pytest.raises(ValueError, match="checkpoint shard hash mismatch"):
        build_packed_direct_sparse_delta(
            model_dir=model_dir,
            weight_map=weight_map,
            module_name=MODULE,
            route=route,
            shard_sha256=shard_hash,
        )


def test_read_bytes_scale_with_affected_groups_not_module_size(tmp_path: Path) -> None:
    small_dir, small_map, small_tensors = _tiny_checkpoint(tmp_path / "small", groups=2, out_features=32)
    large_dir, large_map, large_tensors = _tiny_checkpoint(tmp_path / "large", groups=8, out_features=32)
    small_state, _ = build_state_from_packed_tensors(small_tensors)
    large_state, _ = build_state_from_packed_tensors(large_tensors)
    small_route = _route(small_state, row=10, group=0, code_offsets=(10,), scale=True)
    large_route = _route(large_state, row=10, group=0, code_offsets=(10,), scale=True)

    small = build_packed_direct_sparse_delta(model_dir=small_dir, weight_map=small_map, module_name=MODULE, route=small_route)
    large = build_packed_direct_sparse_delta(model_dir=large_dir, weight_map=large_map, module_name=MODULE, route=large_route)

    assert small.in_features == 256
    assert large.in_features == 1024
    assert (
        small.read_receipt.logical_tensor_payload_bytes_materialized
        == large.read_receipt.logical_tensor_payload_bytes_materialized
    )
    assert small.read_receipt.logical_tensor_payload_bytes_materialized == 12 * 4 + 2 * 4 + 2
    assert small.max_accounted_derived_tensor_bytes_per_group == 2 * GROUP_SIZE * 8 + 3 * GROUP_SIZE * 4 + 2


def test_streamed_sparse_hash_matches_dense_tensor_across_chunk_boundary() -> None:
    shape = (400_003,)
    entries = {0: 1.0, 262_144: -0.25, 400_002: 0.125}
    dense = torch.zeros(shape, dtype=torch.float32)
    for index, value in entries.items():
        dense[index] = value

    assert _float32_step_hash(shape=shape, entries=entries) == tensor_sha256(dense)


@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float32])
def test_non_fp16_scale_storage_matches_full_sparse_oracle(tmp_path: Path, scale_dtype: torch.dtype) -> None:
    model_dir, weight_map, tensors = _tiny_checkpoint(tmp_path, scale_dtype=scale_dtype)
    state, _ = build_state_from_packed_tensors(tensors)
    route = _route(state, row=10, group=0, code_offsets=(10,), scale=True)

    packed = build_packed_direct_sparse_delta(model_dir=model_dir, weight_map=weight_map, module_name=MODULE, route=route)
    full = build_sparse_deployment_delta(state, route)

    assert packed.group_records[0].delta_values_hex == full.group_records[0].delta_values_hex
    assert packed.read_receipt.logical_tensor_payload_bytes_materialized == 12 * 4 + 2 * 4 + scale_dtype.itemsize


def test_rejects_shard_path_that_escapes_model_directory(tmp_path: Path) -> None:
    model_dir, weight_map, tensors = _tiny_checkpoint(tmp_path / "checkpoint")
    state, _ = build_state_from_packed_tensors(tensors)
    route = _route(state, row=10, group=0, code_offsets=(10,), scale=False)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes((model_dir / next(iter(weight_map.values()))).read_bytes())
    escaped_map = {name: "../outside.safetensors" for name in weight_map}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": escaped_map}, sort_keys=True),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="escapes model_dir"):
        build_packed_direct_sparse_delta(
            model_dir=model_dir,
            weight_map=escaped_map,
            module_name=MODULE,
            route=route,
        )
