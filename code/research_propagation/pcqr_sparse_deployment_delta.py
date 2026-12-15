#!/usr/bin/env python3
"""Exact sparse deployment deltas for frozen AIR-PCQR W3 routes.

The builder expands only quantization groups touched by a route certificate.
It never constructs a full candidate weight matrix and never mutates packed
module parameters.  A dense materialization is used only by tests as an
independent equivalence oracle.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence

import torch

from research_propagation.pareto_code_proximal_refinement import SliceState, tensor_sha256
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    validate_route_certificate,
)


SPARSE_DELTA_VERSION = "pcqr_exact_sparse_w3_deployment_delta_v1"
CLAIM_BOUNDARY = "exact touched-group deployment delta; no full candidate weight, apply, checkpoint, or quality claim"


@dataclasses.dataclass(frozen=True)
class SparseGroupDelta:
    row_index: int
    group_index: int
    input_start: int
    input_end: int
    code_updates: tuple[tuple[int, int], ...]
    scale_updated: bool
    trial_scale_storage_hex: str
    trial_scale_storage_dtype: str
    current_group_hash: str
    trial_group_hash: str
    delta_group_hash: str
    delta_values_hex: tuple[str, ...]
    nonzero_values: int
    record_hash: str


@dataclasses.dataclass(frozen=True)
class SparseDeploymentDeltaCertificate:
    sparse_delta_version: str
    claim_boundary: str
    module_name: str
    route_certificate_hash: str
    source_current_hash: str
    anchor_spec_hash: str
    projected_qparam_step_hash: str
    deployment_dtype: str
    out_features: int
    in_features: int
    group_size: int
    affected_group_count: int
    affected_groups: tuple[tuple[int, int], ...]
    group_records: tuple[SparseGroupDelta, ...]
    nonzero_delta_values: int
    sparse_delta_value_bytes: int
    dense_candidate_weight_bytes_avoided: int
    full_candidate_weight_tensors: int
    materialization_calls: int
    candidate_checkpoint_bytes: int
    certificate_hash: str


def canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sparse_group_hash(record: SparseGroupDelta) -> str:
    payload = dataclasses.asdict(record)
    payload.pop("record_hash")
    return canonical_hash(payload)


def sparse_delta_certificate_hash(certificate: SparseDeploymentDeltaCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return canonical_hash(payload)


def _deployment_group(
    *,
    codes: torch.Tensor,
    scale: torch.Tensor,
    qzero: torch.Tensor,
    deployment_dtype: torch.dtype,
) -> torch.Tensor:
    native_codes = codes.to(dtype=scale.dtype)
    native_zero = qzero.to(dtype=scale.dtype)
    return (scale * (native_codes - native_zero)).to(dtype=deployment_dtype).float()


def _route_updates(
    state: SliceState,
    route: BicardinalityRouteCertificate,
) -> tuple[
    dict[tuple[int, int], dict[int, int]],
    dict[tuple[int, int], float],
]:
    _, in_features = state.current.codes.shape
    groups = state.current.scales.shape[1]
    group_size = state.anchor_spec.group_size
    code_updates: dict[tuple[int, int], dict[int, int]] = {}
    for flat_index, direction in zip(
        route.selected_code_indices,
        route.selected_code_directions,
        strict=True,
    ):
        row = flat_index // in_features
        column = flat_index % in_features
        group = column // group_size
        offset = column % group_size
        code_updates.setdefault((row, group), {})[offset] = direction
    scale_updates: dict[tuple[int, int], float] = {}
    for flat_index, storage_value in zip(
        route.selected_scale_group_indices,
        route.selected_scale_storage_values,
        strict=True,
    ):
        row = flat_index // groups
        group = flat_index % groups
        scale_updates[(row, group)] = storage_value
    return code_updates, scale_updates


def build_sparse_deployment_delta(
    state: SliceState,
    route: BicardinalityRouteCertificate,
) -> SparseDeploymentDeltaCertificate:
    """Build an exact touched-group delta without a dense candidate weight."""

    validate_route_certificate(state, route)
    if not route.routable:
        raise ValueError("only a routable certificate can define a deployment delta")
    state.assert_anchor_unchanged()
    out_features, in_features = state.current.codes.shape
    group_size = state.anchor_spec.group_size
    code_updates, scale_updates = _route_updates(state, route)
    affected = tuple(sorted(set(code_updates) | set(scale_updates)))
    if not affected:
        raise ValueError("routable route must touch at least one quantizer group")

    records: list[SparseGroupDelta] = []
    for row, group in affected:
        start = group * group_size
        end = start + group_size
        current_codes = state.current.codes[row, start:end].detach().cpu().clone()
        trial_codes = current_codes.clone()
        updates = tuple(sorted(code_updates.get((row, group), {}).items()))
        for offset, direction in updates:
            trial_value = int(trial_codes[offset].item()) + direction
            if not (state.anchor_spec.qmin <= trial_value <= state.anchor_spec.qmax):
                raise ValueError("route code update leaves the legal W3 code range")
            trial_codes[offset] = trial_value

        current_scale = state.current.scales[row, group].detach().cpu().clone()
        scale_updated = (row, group) in scale_updates
        trial_scale = (
            torch.tensor(
                scale_updates[(row, group)],
                dtype=state.current.scales.dtype,
                device="cpu",
            )
            if scale_updated
            else current_scale.clone()
        )
        if not torch.isfinite(trial_scale) or float(trial_scale.item()) == 0.0:
            raise ValueError("trial scale storage value must be finite and nonzero")
        if math.copysign(1.0, float(trial_scale.item())) != math.copysign(
            1.0,
            float(current_scale.item()),
        ):
            raise ValueError("trial scale storage value must preserve scale sign")

        qzero = state.current.qzeros[row, group].detach().cpu()
        current_group = _deployment_group(
            codes=current_codes,
            scale=current_scale,
            qzero=qzero,
            deployment_dtype=state.anchor_spec.deployment_dtype,
        )
        stored_current = state.current.hard_weight[row, start:end].detach().cpu().float()
        if not torch.equal(current_group, stored_current):
            raise ValueError("current touched group disagrees with deployment dequantization")
        trial_group = _deployment_group(
            codes=trial_codes,
            scale=trial_scale,
            qzero=qzero,
            deployment_dtype=state.anchor_spec.deployment_dtype,
        )
        delta = (trial_group - current_group).contiguous()
        unsigned = SparseGroupDelta(
            row_index=row,
            group_index=group,
            input_start=start,
            input_end=end,
            code_updates=updates,
            scale_updated=scale_updated,
            trial_scale_storage_hex=float(trial_scale.item()).hex(),
            trial_scale_storage_dtype=str(trial_scale.dtype),
            current_group_hash=tensor_sha256(current_group),
            trial_group_hash=tensor_sha256(trial_group),
            delta_group_hash=tensor_sha256(delta),
            delta_values_hex=tuple(float(value).hex() for value in delta.tolist()),
            nonzero_values=int(torch.count_nonzero(delta).item()),
            record_hash="",
        )
        records.append(dataclasses.replace(unsigned, record_hash=sparse_group_hash(unsigned)))

    nonzero_values = sum(record.nonzero_values for record in records)
    sparse_value_bytes = len(records) * group_size * torch.tensor([], dtype=torch.float32).element_size()
    unsigned_certificate = SparseDeploymentDeltaCertificate(
        sparse_delta_version=SPARSE_DELTA_VERSION,
        claim_boundary=CLAIM_BOUNDARY,
        module_name=route.module_name,
        route_certificate_hash=route.certificate_hash,
        source_current_hash=route.source_current_hash,
        anchor_spec_hash=route.anchor_spec_hash,
        projected_qparam_step_hash=route.projected_qparam_step_hash,
        deployment_dtype=str(state.anchor_spec.deployment_dtype),
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        affected_group_count=len(affected),
        affected_groups=affected,
        group_records=tuple(records),
        nonzero_delta_values=nonzero_values,
        sparse_delta_value_bytes=sparse_value_bytes,
        dense_candidate_weight_bytes_avoided=out_features
        * in_features
        * torch.tensor([], dtype=torch.float32).element_size(),
        full_candidate_weight_tensors=0,
        materialization_calls=0,
        candidate_checkpoint_bytes=0,
        certificate_hash="",
    )
    return dataclasses.replace(
        unsigned_certificate,
        certificate_hash=sparse_delta_certificate_hash(unsigned_certificate),
    )


def validate_sparse_deployment_delta(
    certificate: SparseDeploymentDeltaCertificate,
    *,
    state: SliceState,
    route: BicardinalityRouteCertificate,
) -> None:
    if certificate.certificate_hash != sparse_delta_certificate_hash(certificate):
        raise ValueError("sparse deployment delta certificate hash mismatch")
    if (
        certificate.full_candidate_weight_tensors != 0
        or certificate.materialization_calls != 0
        or certificate.candidate_checkpoint_bytes != 0
    ):
        raise ValueError("sparse deployment delta illegally records candidate materialization")
    for record in certificate.group_records:
        if record.record_hash != sparse_group_hash(record):
            raise ValueError("sparse group delta record hash mismatch")
    rebuilt = build_sparse_deployment_delta(state, route)
    if certificate != rebuilt:
        raise ValueError("sparse deployment delta differs from frozen state and route")


def sparse_output_tangent(
    inputs: torch.Tensor,
    certificate: SparseDeploymentDeltaCertificate,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Apply the sparse delta to module inputs without a dense delta matrix."""

    if inputs.shape[-1] != certificate.in_features:
        raise ValueError("input feature dimension does not match sparse deployment delta")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("compute_dtype must be float32 or float64")
    x = inputs.detach().to(device="cpu", dtype=compute_dtype)
    output = torch.zeros(
        (*x.shape[:-1], certificate.out_features),
        dtype=compute_dtype,
        device="cpu",
    )
    for record in certificate.group_records:
        if record.record_hash != sparse_group_hash(record):
            raise ValueError("sparse group delta record hash mismatch")
        values = torch.tensor(
            [float.fromhex(value) for value in record.delta_values_hex],
            dtype=torch.float32,
        ).to(dtype=compute_dtype)
        output[..., record.row_index] += (
            x[..., record.input_start : record.input_end] * values
        ).sum(dim=-1)
    return output


def affected_group_keys(
    selected_code_indices: Sequence[int],
    selected_scale_group_indices: Sequence[int],
    *,
    in_features: int,
    groups: int,
    group_size: int,
) -> tuple[tuple[int, int], ...]:
    """Pure geometry helper used by external validators and tests."""

    if in_features <= 0 or groups <= 0 or group_size <= 0 or in_features != groups * group_size:
        raise ValueError("invalid grouped-weight geometry")
    keys = {
        (index // in_features, (index % in_features) // group_size)
        for index in selected_code_indices
    }
    keys.update((index // groups, index % groups) for index in selected_scale_group_indices)
    return tuple(sorted(keys))

