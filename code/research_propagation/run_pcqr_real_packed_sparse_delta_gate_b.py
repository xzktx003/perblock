#!/usr/bin/env python3
"""Gate B: real packed W3 checkpoint sparse-delta interface validation.

This CPU-only gate reads a frozen AutoRound/GPTQ packed W3 checkpoint through
``safe_open`` and validates the sparse deployment-delta interface on three real
packed modules.  The route is intentionally synthetic but legal: it is a formal
``BicardinalityRouteCertificate`` whose origin is recorded as interface
validation, not as a CUDA/router/model-quality result.

The method path constructs only touched-group deployment deltas.  It does not
materialize a full candidate weight, a full dense delta, or a checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors import safe_open

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    MaterializedSlice,
    SliceState,
    tensor_sha256,
)
from research_propagation.pcqr_sparse_deployment_delta import (
    SparseDeploymentDeltaCertificate,
    build_sparse_deployment_delta,
    sparse_output_tangent,
    validate_sparse_deployment_delta,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    ROUTER_VERSION,
    RoutingLimits,
    route_certificate_hash,
    validate_route_certificate,
)
from research_propagation.validate_pcqr_real_packed_identity import (
    DEFAULT_MODEL_DIR,
    DEFAULT_MODULES,
    GROUP_SIZE,
    load_index,
    sha256_file,
)


RUNNER = "pcqr_real_packed_sparse_delta_gate_b_v1"
CLAIM_BOUNDARY = (
    "real packed W3 interface sparse-delta equivalence only; no model selection, "
    "held-out quality, CUDA-router, full-candidate, dense-delta, or checkpoint-write claim"
)
ROUTE_ORIGIN = "synthetic_legal_interface_validation_not_cuda_router"
ROUTE_SOURCE = "deterministic_real_checkpoint_gate_b_rule_v1"
ATTESTATION_BOUNDARY = (
    "deterministic scientific payload is independently reconstructed; created_utc and wall_seconds "
    "are informational host metadata without a trusted-clock attestation"
)
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/results/pcqr_real_packed_sparse_delta_gate_b")
ROUTE_KINDS = ("code_only", "scale_only", "code_and_scale_same_group")
TANGENT_BATCH = 3
TANGENT_SEED = 20260916


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _clone_materialized(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _ensure_code_output_root(path: Path) -> Path:
    resolved = path.resolve()
    code_root = Path("code").resolve()
    if resolved != code_root and code_root not in resolved.parents:
        raise ValueError(f"--output-dir must resolve under {code_root}")
    return resolved


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    paths = {
        "runner": root / "run_pcqr_real_packed_sparse_delta_gate_b.py",
        "validator": root / "validate_pcqr_real_packed_sparse_delta_gate_b_result.py",
        "identity": root / "validate_pcqr_real_packed_identity.py",
        "packing": root / "anchor_code_repair.py",
        "gptq_unpack": root / "compose_gptq_blocks.py",
        "sparse_delta": root / "pcqr_sparse_deployment_delta.py",
        "router": root / "pcqr_v11_module_router.py",
        "pcqr_core": root / "pareto_code_proximal_refinement.py",
    }
    return {name: sha256_file(path) for name, path in paths.items()}


def _module_tensor_names(module: str) -> dict[str, str]:
    return {suffix: f"{module}.{suffix}" for suffix in ("qweight", "qzeros", "scales")}


def _weight_map(index: Mapping[str, Any]) -> dict[str, str]:
    raw = index.get("weight_map")
    if not isinstance(raw, Mapping):
        raise ValueError("invalid safetensors index: missing weight_map")
    return {str(key): str(value) for key, value in raw.items()}


def module_shard(weight_map: Mapping[str, str], module: str) -> str:
    names = _module_tensor_names(module)
    missing = [name for name in names.values() if name not in weight_map]
    if missing:
        raise KeyError(f"missing required tensors for {module}: {missing}")
    shard = weight_map[names["qweight"]]
    for name in names.values():
        if weight_map[name] != shard:
            raise ValueError(f"module tensors for {module} are split across shards")
    return shard


def read_module_tensors_safe(model_dir: Path, weight_map: Mapping[str, str], module: str) -> tuple[dict[str, torch.Tensor], str]:
    """Read only qweight/qzeros/scales for one module from one shard."""

    names = _module_tensor_names(module)
    shard = module_shard(weight_map, module)
    shard_path = model_dir / shard
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
        for suffix, tensor_name in names.items():
            tensors[suffix] = handle.get_tensor(tensor_name)
    return tensors, shard


def build_state_from_packed_tensors(tensors: Mapping[str, torch.Tensor]) -> tuple[SliceState, dict[str, Any]]:
    qweight = tensors["qweight"].detach().cpu().contiguous()
    qzeros_packed = tensors["qzeros"].detach().cpu().contiguous()
    scales_packed = tensors["scales"].detach().cpu().contiguous()
    codes = unpack_weight_codes(qweight).contiguous()
    repacked = pack_weight_codes(codes)
    qzeros = _unpack_zero_codes(qzeros_packed, bits=3, out_features=scales_packed.shape[1]).long() + 1
    anchor_spec = AnchorW3(
        codes=codes,
        scales=scales_packed.t().contiguous(),
        qzeros=qzeros.t().contiguous(),
        group_size=GROUP_SIZE,
        qmin=0,
        qmax=7,
        deployment_dtype=torch.bfloat16,
    )
    anchor = anchor_spec.materialize_anchor()
    state = SliceState(anchor_spec, anchor, _clone_materialized(anchor))
    metadata = {
        "qweight_shape": list(qweight.shape),
        "qzeros_shape": list(qzeros_packed.shape),
        "scales_shape": list(scales_packed.shape),
        "qweight_dtype": str(qweight.dtype),
        "qzeros_dtype": str(qzeros_packed.dtype),
        "scales_dtype": str(scales_packed.dtype),
        "codes_shape": list(codes.shape),
        "qzeros_unpacked_shape": list(anchor_spec.qzeros.shape),
        "scales_pcqr_shape": list(anchor_spec.scales.shape),
        "unpack_repack_qweight_byte_exact": torch.equal(repacked, qweight),
        "zero_point_rule": "unpack qzeros raw codes then +1",
        "scale_layout": "checkpoint [groups,out] -> pcqr [out,groups]",
    }
    if not metadata["unpack_repack_qweight_byte_exact"]:
        raise ValueError("qweight unpack/repack did not preserve packed bytes")
    return state, metadata


def _first_legal_code_index(state: SliceState, *, row: int, group: int) -> tuple[int, int]:
    start = group * state.anchor_spec.group_size
    end = start + state.anchor_spec.group_size
    flat_codes = state.current.codes[row, start:end].long()
    for local, value in enumerate(flat_codes.tolist()):
        if int(value) < state.anchor_spec.qmax:
            return row * state.current.codes.shape[1] + start + local, 1
        if int(value) > state.anchor_spec.qmin:
            return row * state.current.codes.shape[1] + start + local, -1
    raise ValueError("no legal adjacent code move found")


def _next_scale_value(
    current: torch.Tensor,
    *,
    codes: torch.Tensor,
    qzero: torch.Tensor,
    deployment_dtype: torch.dtype,
) -> tuple[float, float]:
    value = current.detach().cpu()
    if not torch.isfinite(value.float()) or float(value.item()) == 0.0:
        raise ValueError("current scale must be finite and nonzero")
    native_codes = codes.detach().cpu().to(dtype=value.dtype)
    native_zero = qzero.detach().cpu().to(dtype=value.dtype)
    current_group = (value * (native_codes - native_zero)).to(deployment_dtype).float()
    # A single FP16 nextafter can vanish after the deployed BF16 cast. Search a
    # frozen small-step schedule and require an observable deployed change.
    for requested_step in (2.0**-10, 2.0**-9, 2.0**-8, 2.0**-7):
        trial = (value.float() * math.exp(requested_step)).to(dtype=value.dtype)
        if not torch.isfinite(trial.float()) or float(trial.item()) == 0.0:
            continue
        if math.copysign(1.0, float(trial.item())) != math.copysign(1.0, float(value.item())):
            continue
        trial_group = (trial * (native_codes - native_zero)).to(deployment_dtype).float()
        if torch.equal(trial_group, current_group):
            continue
        realized = math.log(float(trial.float().item()) / float(value.float().item()))
        if not math.isfinite(realized) or abs(realized) > 1e-2:
            continue
        reproduced = (value.float() * math.exp(realized)).to(dtype=value.dtype)
        if float(reproduced.item()) == float(trial.item()):
            return float(realized), float(trial.item())
    raise ValueError("no frozen small scale step changes the deployed group")


def route_step_hash(
    state: SliceState,
    selected_code_indices: tuple[int, ...],
    selected_code_directions: tuple[int, ...],
    selected_scale_indices: tuple[int, ...],
    selected_scale_log_steps: tuple[float, ...],
) -> str:
    code = torch.zeros_like(state.current.codes, dtype=torch.float32)
    scale = torch.zeros_like(state.current.scales, dtype=torch.float32)
    for index, direction in zip(selected_code_indices, selected_code_directions, strict=True):
        code.reshape(-1)[index] = float(direction)
    for index, step in zip(selected_scale_indices, selected_scale_log_steps, strict=True):
        scale.reshape(-1)[index] = float(step)
    return tensor_sha256(torch.cat([code.reshape(-1), scale.reshape(-1)]))


def build_gate_b_route(state: SliceState, module_name: str, route_kind: str) -> BicardinalityRouteCertificate:
    """Create a formal, legal, deterministic synthetic route for interface validation."""

    if route_kind not in ROUTE_KINDS:
        raise ValueError(f"unsupported route kind: {route_kind}")
    row = 0
    group = 0
    code_indices: tuple[int, ...] = ()
    code_directions: tuple[int, ...] = ()
    scale_indices: tuple[int, ...] = ()
    scale_steps: tuple[float, ...] = ()
    scale_values: tuple[float, ...] = ()

    if route_kind in ("code_only", "code_and_scale_same_group"):
        code_index, direction = _first_legal_code_index(state, row=row, group=group)
        code_indices = (code_index,)
        code_directions = (direction,)
    if route_kind in ("scale_only", "code_and_scale_same_group"):
        scale_index = row * state.current.scales.shape[1] + group
        start = group * state.anchor_spec.group_size
        end = start + state.anchor_spec.group_size
        realized, storage = _next_scale_value(
            state.current.scales.reshape(-1)[scale_index],
            codes=state.current.codes[row, start:end],
            qzero=state.current.qzeros[row, group],
            deployment_dtype=state.anchor_spec.deployment_dtype,
        )
        scale_indices = (scale_index,)
        scale_steps = (realized,)
        scale_values = (storage,)

    limits = RoutingLimits(
        max_code_flips=max(1, len(code_indices)),
        max_flip_fraction=1.0,
        max_scale_groups=max(1, len(scale_indices)),
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1e-2,
        scale_alpha=1.0,
    )
    projected_hash = route_step_hash(state, code_indices, code_directions, scale_indices, scale_steps)
    zero_codes = torch.zeros_like(state.current.codes, dtype=torch.float32)
    zero_scales = torch.zeros_like(state.current.scales, dtype=torch.float32)
    zeros_joined = torch.cat([zero_codes.reshape(-1), zero_scales.reshape(-1)])
    sparse_scale_step = zero_scales.clone()
    for index, step in zip(scale_indices, scale_steps, strict=True):
        sparse_scale_step.reshape(-1)[index] = float(step)
    unsigned = BicardinalityRouteCertificate(
        router_version=ROUTER_VERSION,
        module_name=module_name,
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
        target_step_hash=projected_hash,
        projected_qparam_step_hash=projected_hash,
        realized_scale_step_hash=tensor_sha256(sparse_scale_step),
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
        mgda_direction_hash=tensor_sha256(zeros_joined),
        mgda_combined_gradient_hash=tensor_sha256(zeros_joined),
        code_coordinate_count=int(state.current.codes.numel()),
        scale_coordinate_count=int(state.current.scales.numel()),
        statistics_reduction_contract=ROUTE_SOURCE,
        routing_statistics_hash=canonical_hash(
            {
                "route_origin": ROUTE_ORIGIN,
                "route_source": ROUTE_SOURCE,
                "route_kind": route_kind,
                "module": module_name,
                "selected_code_indices": code_indices,
                "selected_scale_group_indices": scale_indices,
            }
        ),
        routable=True,
        reject_reason=None,
        certificate_hash="",
    )
    route = dataclasses.replace(unsigned, certificate_hash=route_certificate_hash(unsigned))
    validate_route_certificate(state, route)
    for index, step, storage in zip(
        route.selected_scale_group_indices,
        route.selected_scale_log_steps,
        route.selected_scale_storage_values,
        strict=True,
    ):
        current = state.current.scales.reshape(-1)[index].detach().cpu()
        reproduced = (current.float() * math.exp(step)).to(dtype=current.dtype)
        if float(reproduced.item()) != storage:
            raise ValueError("route scale log step does not reproduce its storage value")
    return route


def touched_group_output_tangent(
    state: SliceState,
    route: BicardinalityRouteCertificate,
    inputs: torch.Tensor,
) -> torch.Tensor:
    """Independent route/state oracle for x @ delta-W.T over touched groups."""

    in_features = state.current.codes.shape[1]
    groups = state.current.scales.shape[1]
    group_size = state.anchor_spec.group_size
    code_updates: dict[tuple[int, int], dict[int, int]] = {}
    for flat_index, direction in zip(route.selected_code_indices, route.selected_code_directions, strict=True):
        row = flat_index // in_features
        column = flat_index % in_features
        group = column // group_size
        code_updates.setdefault((row, group), {})[column % group_size] = direction
    scale_updates = {
        (flat_index // groups, flat_index % groups): storage
        for flat_index, storage in zip(
            route.selected_scale_group_indices,
            route.selected_scale_storage_values,
            strict=True,
        )
    }
    affected = sorted(set(code_updates) | set(scale_updates))
    x = inputs.detach().cpu().double()
    output = torch.zeros((*x.shape[:-1], state.current.codes.shape[0]), dtype=torch.float64)
    for row, group in affected:
        start = group * group_size
        end = start + group_size
        current_codes = state.current.codes[row, start:end].detach().cpu().clone()
        trial_codes = current_codes.clone()
        for offset, direction in code_updates.get((row, group), {}).items():
            trial_codes[offset] += int(direction)
        current_scale = state.current.scales[row, group].detach().cpu()
        trial_scale = torch.tensor(
            scale_updates.get((row, group), float(current_scale.item())),
            dtype=current_scale.dtype,
        )
        qzero = state.current.qzeros[row, group].detach().cpu()
        current_group = (
            current_scale * (current_codes.to(current_scale.dtype) - qzero.to(current_scale.dtype))
        ).to(state.anchor_spec.deployment_dtype).float()
        trial_group = (
            trial_scale * (trial_codes.to(trial_scale.dtype) - qzero.to(trial_scale.dtype))
        ).to(state.anchor_spec.deployment_dtype).float()
        output[..., row] += (x[..., start:end] * (trial_group - current_group).double()).sum(dim=-1)
    return output


def _materialized_slice_nbytes(materialized: MaterializedSlice) -> int:
    return sum(
        _tensor_nbytes(tensor)
        for tensor in (
            materialized.codes,
            materialized.scales,
            materialized.qzeros,
            materialized.hard_weight,
            materialized.surrogate_weight,
        )
    )


def touched_group_oracle(state: SliceState, certificate: SparseDeploymentDeltaCertificate) -> list[dict[str, Any]]:
    """Independent touched-group oracle; never builds a full dense delta."""

    rows: list[dict[str, Any]] = []
    for record in certificate.group_records:
        current_codes = state.current.codes[record.row_index, record.input_start : record.input_end].detach().cpu().clone()
        trial_codes = current_codes.clone()
        for offset, direction in record.code_updates:
            trial_codes[offset] += int(direction)
        current_scale = state.current.scales[record.row_index, record.group_index].detach().cpu()
        trial_scale = (
            torch.tensor(
                float.fromhex(record.trial_scale_storage_hex),
                dtype=state.current.scales.dtype,
            )
            if record.scale_updated
            else current_scale.clone()
        )
        qzero = state.current.qzeros[record.row_index, record.group_index].detach().cpu()
        current_group = (
            current_scale * (current_codes.to(current_scale.dtype) - qzero.to(current_scale.dtype))
        ).to(state.anchor_spec.deployment_dtype).float()
        trial_group = (
            trial_scale * (trial_codes.to(trial_scale.dtype) - qzero.to(trial_scale.dtype))
        ).to(state.anchor_spec.deployment_dtype).float()
        delta = (trial_group - current_group).contiguous()
        observed = torch.tensor([float.fromhex(value) for value in record.delta_values_hex], dtype=torch.float32)
        if not torch.equal(delta, observed):
            raise ValueError("touched-group dense delta bytes differ from independent oracle")
        rows.append(
            {
                "row_index": record.row_index,
                "group_index": record.group_index,
                "delta_group_hash": tensor_sha256(delta),
                "nonzero_values": int(torch.count_nonzero(delta).item()),
                "oracle_scope": "touched_group_only",
            }
        )
    return rows


def module_record(
    *,
    model_dir: Path,
    weight_map: Mapping[str, str],
    module: str,
    route_kind: str,
    generator: torch.Generator,
) -> dict[str, Any]:
    tensors, shard = read_module_tensors_safe(model_dir, weight_map, module)
    state, tensor_metadata = build_state_from_packed_tensors(tensors)
    route = build_gate_b_route(state, module, route_kind)
    certificate = build_sparse_deployment_delta(state, route)
    validate_sparse_deployment_delta(certificate, state=state, route=route)
    oracle_records = touched_group_oracle(state, certificate)
    x = torch.randn((TANGENT_BATCH, certificate.in_features), generator=generator, dtype=torch.float64)
    tangent = sparse_output_tangent(x, certificate)
    oracle_tangent = touched_group_output_tangent(state, route, x)
    max_abs_tangent_error = float((tangent - oracle_tangent).abs().max().item())
    if max_abs_tangent_error > 1e-12:
        raise ValueError("sparse output tangent differs from touched-group route oracle")

    packed_bytes = sum(_tensor_nbytes(tensor) for tensor in tensors.values())
    unpacked_bytes = (
        _tensor_nbytes(state.current.codes)
        + _tensor_nbytes(state.current.scales)
        + _tensor_nbytes(state.current.qzeros)
    )
    anchor_quant_state_bytes = (
        _tensor_nbytes(state.anchor_spec.codes)
        + _tensor_nbytes(state.anchor_spec.scales)
        + _tensor_nbytes(state.anchor_spec.qzeros)
    )
    current_materialized_slice_bytes = _materialized_slice_nbytes(state.current)
    anchor_materialized_slice_bytes = _materialized_slice_nbytes(state.anchor)
    slice_state_accounted_tensor_bytes = (
        anchor_quant_state_bytes
        + current_materialized_slice_bytes
        + anchor_materialized_slice_bytes
    )
    touched_group_dense_delta_bytes = certificate.sparse_delta_value_bytes
    return {
        "module_name": module,
        "route_kind": route_kind,
        "route_origin": ROUTE_ORIGIN,
        "route_source": ROUTE_SOURCE,
        "shard": shard,
        "shard_sha256": sha256_file(model_dir / shard),
        "tensor_metadata": tensor_metadata,
        "state_hashes": {
            "source_current_hash": state.current_hash(),
            "anchor_spec_hash": state.anchor_spec.spec_hash(),
        },
        "route": dataclasses.asdict(route),
        "route_certificate_hash": route.certificate_hash,
        "certificate": dataclasses.asdict(certificate),
        "touched_group_oracle": oracle_records,
        "tangent_hash": tensor_sha256(tangent.float()),
        "tangent_oracle_hash": tensor_sha256(oracle_tangent.float()),
        "max_abs_tangent_error": max_abs_tangent_error,
        "costs": {
            "packed_checkpoint_tensor_bytes_read": packed_bytes,
            "packed_tensor_bytes_loaded": packed_bytes,
            "unpacked_quant_state_bytes": unpacked_bytes,
            "anchor_quant_state_bytes": anchor_quant_state_bytes,
            "current_materialized_slice_bytes": current_materialized_slice_bytes,
            "anchor_materialized_slice_bytes": anchor_materialized_slice_bytes,
            "slice_state_accounted_tensor_bytes": slice_state_accounted_tensor_bytes,
            "tangent_input_bytes": _tensor_nbytes(x),
            "tangent_output_bytes": _tensor_nbytes(tangent),
            "touched_group_dense_delta_bytes": touched_group_dense_delta_bytes,
            "avoided_dense_candidate_weight_bytes": certificate.dense_candidate_weight_bytes_avoided,
            "full_candidate_weight_tensors": certificate.full_candidate_weight_tensors,
            "full_dense_delta_tensors": 0,
            "candidate_checkpoint_bytes": certificate.candidate_checkpoint_bytes,
            "gpu_calls": 0,
        },
    }


def build_result(model_dir: Path, modules: tuple[str, ...] = DEFAULT_MODULES) -> dict[str, Any]:
    if len(modules) != len(ROUTE_KINDS):
        raise ValueError("Gate B requires exactly three modules for the three route kinds")
    started = time.perf_counter()
    index = load_index(model_dir)
    weight_map = _weight_map(index)
    index_path = model_dir / "model.safetensors.index.json"
    shards = sorted({module_shard(weight_map, module) for module in modules})
    tracked_paths = [index_path, *[model_dir / shard for shard in shards]]
    pre_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    generator = torch.Generator(device="cpu")
    generator.manual_seed(TANGENT_SEED)
    records = [
        module_record(
            model_dir=model_dir,
            weight_map=weight_map,
            module=module,
            route_kind=route_kind,
            generator=generator,
        )
        for module, route_kind in zip(modules, ROUTE_KINDS, strict=True)
    ]
    post_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    if pre_hashes != post_hashes:
        raise RuntimeError("checkpoint hashes changed during read-only Gate B")
    costs: dict[str, int] = {}
    for key in (
        "packed_checkpoint_tensor_bytes_read",
        "packed_tensor_bytes_loaded",
        "unpacked_quant_state_bytes",
        "anchor_quant_state_bytes",
        "current_materialized_slice_bytes",
        "anchor_materialized_slice_bytes",
        "slice_state_accounted_tensor_bytes",
        "tangent_input_bytes",
        "tangent_output_bytes",
        "touched_group_dense_delta_bytes",
        "avoided_dense_candidate_weight_bytes",
        "full_candidate_weight_tensors",
        "full_dense_delta_tensors",
        "candidate_checkpoint_bytes",
        "gpu_calls",
    ):
        costs[key] = sum(int(record["costs"][key]) for record in records)
    result = {
        "runner": RUNNER,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "attestation_boundary": ATTESTATION_BOUNDARY,
        "claim_boundary": CLAIM_BOUNDARY,
        "model_dir": str(model_dir),
        "modules": list(modules),
        "route_kinds": list(ROUTE_KINDS),
        "route_origin": ROUTE_ORIGIN,
        "route_source": ROUTE_SOURCE,
        "cpu_only": True,
        "cuda_used": False,
        "model_loaded": False,
        "module_quant_tensors_loaded": True,
        "full_transformers_model_loaded": False,
        "checkpoint_modified": False,
        "checkpoint_write_bytes": 0,
        "safe_open_read_only": True,
        "index_path": str(index_path),
        "source_hashes": _source_hashes(),
        "pre_hashes": pre_hashes,
        "post_hashes": post_hashes,
        "pre_post_shard_hashes_equal": pre_hashes == post_hashes,
        "records": records,
        "costs": costs,
        "wall_seconds": time.perf_counter() - started,
        "self_hash": "",
    }
    result["self_hash"] = canonical_hash(result)
    return result


def write_result(result: Mapping[str, Any], output_dir: Path) -> Path:
    target = _ensure_code_output_root(output_dir) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    target.mkdir(parents=True, exist_ok=False)
    path = target / "result.json"
    path.write_bytes(_canonical_json_bytes(result) + b"\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real packed W3 sparse-delta Gate B on CPU.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    result = build_result(args.model_dir)
    path = write_result(result, args.output_dir)
    print(json.dumps({"result_path": str(path), "self_hash": result["self_hash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
