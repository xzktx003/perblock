#!/usr/bin/env python3
"""Packed-direct sparse deployment deltas for AIR-PCQR W3 routes.

This module is deliberately narrower than ``pcqr_sparse_deployment_delta``:
it materializes only the packed safetensors cells needed for each touched
``(output row, input group)`` and reconstructs the deployed BF16 group delta
without constructing ``AnchorW3``, ``SliceState``, full unpacked qweights,
full qzeros, a dense candidate, a dense delta, or a checkpoint.  File-integrity
hashing is accounted separately because it scans the checkpoint byte stream
without materializing its tensors.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from research_propagation.pareto_code_proximal_refinement import tensor_sha256
from research_propagation.pcqr_sparse_deployment_delta import affected_group_keys
from research_propagation.pcqr_v11_module_router import (
    ROUTER_VERSION,
    BicardinalityRouteCertificate,
    route_certificate_hash,
    validate_route_selection_contract,
)


PACKED_DIRECT_DELTA_VERSION = "pcqr_packed_direct_sparse_delta_v1"
CLAIM_BOUNDARY = (
    "packed-direct touched-group deployment delta; only touched tensor payload is materialized; "
    "checkpoint integrity hashing is a separately counted byte-stream scan; no AnchorW3, SliceState, "
    "full unpack, full candidate, dense delta, checkpoint, or local recomputation of source/anchor hashes"
)
ZERO_HASH_CHUNK_BYTES = 1024 * 1024


@dataclasses.dataclass(frozen=True)
class PackedDirectReadReceipt:
    qweight_words: int
    qzero_words: int
    scale_scalars: int
    logical_tensor_payload_bytes_materialized: int
    integrity_file_bytes_scanned: int
    read_scope: str


@dataclasses.dataclass(frozen=True)
class PackedDirectGroupDelta:
    row_index: int
    group_index: int
    input_start: int
    input_end: int
    qweight_word_start: int
    qweight_word_end: int
    qweight_packed_word_hash: str
    qzero_word_indices: tuple[int, ...]
    qzero_packed_word_hash: str
    scale_storage_hash: str
    zero_point: int
    code_updates: tuple[tuple[int, int], ...]
    scale_updated: bool
    current_scale_storage_hex: str
    trial_scale_storage_hex: str
    trial_scale_storage_dtype: str
    current_group_hash: str
    trial_group_hash: str
    delta_group_hash: str
    delta_values_hex: tuple[str, ...]
    nonzero_values: int
    logical_tensor_payload_bytes_materialized: int
    accounted_derived_tensor_bytes: int
    touched_group_delta_bytes: int
    record_hash: str


@dataclasses.dataclass(frozen=True)
class PackedDirectDeltaCertificate:
    packed_direct_version: str
    claim_boundary: str
    module_name: str
    route_certificate_hash: str
    source_current_hash: str
    anchor_spec_hash: str
    projected_qparam_step_hash: str
    checkpoint_index_hash: str
    checkpoint_weight_map_hash: str
    shard_name: str
    shard_sha256: str
    deployment_dtype: str
    out_features: int
    in_features: int
    group_size: int
    bits: int
    affected_group_count: int
    affected_groups: tuple[tuple[int, int], ...]
    group_records: tuple[PackedDirectGroupDelta, ...]
    read_receipt: PackedDirectReadReceipt
    nonzero_delta_values: int
    touched_group_delta_bytes: int
    max_accounted_derived_tensor_bytes_per_group: int
    dense_hard_and_surrogate_weight_bytes_avoided: int
    dense_candidate_weight_bytes_avoided: int
    full_module_unpack_count: int
    full_candidate_weight_tensors: int
    materialization_calls: int
    candidate_checkpoint_bytes: int
    source_anchor_binding_note: str
    working_set_accounting_note: str
    certificate_hash: str


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dtype_from_string(value: str) -> torch.dtype:
    mapping = {
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
        "torch.float64": torch.float64,
    }
    try:
        return mapping[value]
    except KeyError as error:
        raise ValueError(f"unsupported scale storage dtype: {value}") from error


def packed_direct_group_hash(record: PackedDirectGroupDelta) -> str:
    payload = dataclasses.asdict(record)
    payload.pop("record_hash")
    return canonical_hash(payload)


def packed_direct_certificate_hash(certificate: PackedDirectDeltaCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return canonical_hash(payload)


def _module_tensor_names(module: str) -> dict[str, str]:
    return {suffix: f"{module}.{suffix}" for suffix in ("qweight", "qzeros", "scales")}


def _module_shard(weight_map: Mapping[str, str], module: str) -> str:
    names = _module_tensor_names(module)
    missing = [name for name in names.values() if name not in weight_map]
    if missing:
        raise KeyError(f"missing required tensors for {module}: {missing}")
    shard = weight_map[names["qweight"]]
    for name in names.values():
        if weight_map[name] != shard:
            raise ValueError(f"module tensors for {module} are split across shards")
    return shard


def _update_zero_float32_bytes(digest: Any, count: int) -> None:
    """Hash ``count`` float32 zeros with bounded temporary memory."""

    if count < 0:
        raise ValueError("zero count must be non-negative")
    remaining_bytes = count * 4
    zero_chunk = bytes(ZERO_HASH_CHUNK_BYTES)
    while remaining_bytes:
        chunk_bytes = min(remaining_bytes, ZERO_HASH_CHUNK_BYTES)
        digest.update(zero_chunk[:chunk_bytes])
        remaining_bytes -= chunk_bytes


def _float32_step_hash(
    *,
    shape: tuple[int, ...],
    entries: Mapping[int, float],
) -> str:
    """Match ``tensor_sha256(torch.zeros(shape, float32).reshape(-1) with entries)`` without allocating it."""

    total = math.prod(shape)
    digest = hashlib.sha256()
    digest.update(f"{shape}|torch.float32|".encode("utf-8"))
    cursor = 0
    for index in sorted(entries):
        if index < 0 or index >= total:
            raise ValueError("sparse step index is out of range")
        if index < cursor:
            raise ValueError("duplicate sparse step index")
        gap = index - cursor
        if gap:
            _update_zero_float32_bytes(digest, gap)
        digest.update(struct.pack("<f", float(entries[index])))
        cursor = index + 1
    if cursor < total:
        _update_zero_float32_bytes(digest, total - cursor)
    return digest.hexdigest()


def _joined_projected_step_hash(
    *,
    code_count: int,
    scale_count: int,
    code_entries: Mapping[int, float],
    scale_entries: Mapping[int, float],
) -> str:
    total = code_count + scale_count
    joined = {int(index): float(value) for index, value in code_entries.items()}
    for index, value in scale_entries.items():
        joined[code_count + int(index)] = float(value)
    return _float32_step_hash(shape=(total,), entries=joined)


def _scale_step_hash(*, out_features: int, groups: int, scale_entries: Mapping[int, float]) -> str:
    return _float32_step_hash(shape=(out_features, groups), entries=scale_entries)


def _extract_packed_code(words: Sequence[int], offset: int, *, bits: int) -> int:
    bit_position = offset * bits
    word_index = bit_position // 32
    shift = bit_position % 32
    if word_index >= len(words):
        raise ValueError("packed code offset exceeds qweight group words")
    value = (int(words[word_index]) & 0xFFFFFFFF) >> shift
    if shift + bits > 32:
        if word_index + 1 >= len(words):
            raise ValueError("packed code crosses beyond qweight group words")
        value |= (int(words[word_index + 1]) & 0xFFFFFFFF) << (32 - shift)
    return value & ((1 << bits) - 1)


def _extract_checkpoint_zero(words: Sequence[int], row: int, *, bits: int, word_base: int = 0) -> int:
    bit_position = row * bits - word_base * 32
    word_index = bit_position // 32
    shift = bit_position % 32
    if word_index < 0 or word_index >= len(words):
        raise ValueError("packed zero-point row exceeds qzero words")
    value = (int(words[word_index]) & 0xFFFFFFFF) >> shift
    if shift + bits > 32:
        if word_index + 1 >= len(words):
            raise ValueError("packed zero-point crosses beyond qzero words")
        value |= (int(words[word_index + 1]) & 0xFFFFFFFF) << (32 - shift)
    return (value & ((1 << bits) - 1)) + 1


def _qzero_word_indices(row: int, *, bits: int) -> tuple[int, ...]:
    bit_position = row * bits
    word_index = bit_position // 32
    shift = bit_position % 32
    if shift + bits > 32:
        return (word_index, word_index + 1)
    return (word_index,)


def _tensor_slice_1d(handle: Any, name: str, row: int, col_start: int, col_end: int) -> torch.Tensor:
    return handle.get_slice(name)[row, col_start:col_end].detach().cpu().contiguous()


def _tensor_slice_col(handle: Any, name: str, row_start: int, row_end: int, col: int) -> torch.Tensor:
    return handle.get_slice(name)[row_start:row_end, col].detach().cpu().contiguous()


def _tensor_scalar(handle: Any, name: str, row: int, col: int) -> torch.Tensor:
    return handle.get_slice(name)[row, col].detach().cpu().contiguous()


def _deployment_group(
    *,
    codes: torch.Tensor,
    scale: torch.Tensor,
    qzero: int,
    deployment_dtype: torch.dtype,
) -> torch.Tensor:
    native_codes = codes.to(dtype=scale.dtype)
    native_zero = torch.tensor(qzero, dtype=scale.dtype)
    return (scale * (native_codes - native_zero)).to(dtype=deployment_dtype).float()


def _route_updates(
    route: BicardinalityRouteCertificate,
    *,
    in_features: int,
    groups: int,
    group_size: int,
) -> tuple[dict[tuple[int, int], dict[int, int]], dict[tuple[int, int], tuple[float, float]]]:
    code_updates: dict[tuple[int, int], dict[int, int]] = {}
    for flat_index, direction in zip(route.selected_code_indices, route.selected_code_directions, strict=True):
        row = int(flat_index) // in_features
        column = int(flat_index) % in_features
        group = column // group_size
        offset = column % group_size
        code_updates.setdefault((row, group), {})[offset] = int(direction)
    scale_updates: dict[tuple[int, int], tuple[float, float]] = {}
    for flat_index, step, storage_value in zip(
        route.selected_scale_group_indices,
        route.selected_scale_log_steps,
        route.selected_scale_storage_values,
        strict=True,
    ):
        row = int(flat_index) // groups
        group = int(flat_index) % groups
        scale_updates[(row, group)] = (float(step), float(storage_value))
    return code_updates, scale_updates


def _validate_packed_route(
    route: BicardinalityRouteCertificate,
    *,
    module_name: str,
    out_features: int,
    in_features: int,
    groups: int,
    group_size: int,
    scale_dtype: torch.dtype,
) -> None:
    if route.router_version != ROUTER_VERSION:
        raise ValueError("route certificate version mismatch")
    if route.module_name != module_name:
        raise ValueError("route certificate module name mismatch")
    if route.certificate_hash != route_certificate_hash(route):
        raise ValueError("route certificate hash mismatch")
    validate_route_selection_contract(route)
    if not route.routable:
        raise ValueError("only a routable certificate can define a deployment delta")
    if in_features != groups * group_size:
        raise ValueError("packed module geometry is not group-aligned")
    if route.code_coordinate_count != out_features * in_features:
        raise ValueError("route certificate code geometry disagrees with packed module")
    if route.scale_coordinate_count != out_features * groups:
        raise ValueError("route certificate scale geometry disagrees with packed module")
    if route.selected_scale_storage_dtype != str(scale_dtype):
        raise ValueError("route certificate scale storage dtype disagrees with checkpoint")
    code_entries = {
        int(index): float(direction)
        for index, direction in zip(route.selected_code_indices, route.selected_code_directions, strict=True)
    }
    scale_entries = {
        int(index): float(step)
        for index, step in zip(route.selected_scale_group_indices, route.selected_scale_log_steps, strict=True)
    }
    projected = _joined_projected_step_hash(
        code_count=route.code_coordinate_count,
        scale_count=route.scale_coordinate_count,
        code_entries=code_entries,
        scale_entries=scale_entries,
    )
    if projected != route.projected_qparam_step_hash:
        raise ValueError("route certificate projected step hash mismatch")
    realized = _scale_step_hash(out_features=out_features, groups=groups, scale_entries=scale_entries)
    if realized != route.realized_scale_step_hash:
        raise ValueError("route certificate realized scale step hash mismatch")


def build_packed_direct_sparse_delta(
    *,
    model_dir: Path,
    weight_map: Mapping[str, str],
    module_name: str,
    route: BicardinalityRouteCertificate,
    group_size: int = 128,
    bits: int = 3,
    deployment_dtype: torch.dtype = torch.bfloat16,
    checkpoint_index_hash: str | None = None,
    shard_sha256: str | None = None,
) -> PackedDirectDeltaCertificate:
    """Build a sparse delta with touched-cell materialization and explicit integrity-scan accounting."""

    if bits != 3:
        raise ValueError("packed-direct AIR-PCQR currently supports W3 only")
    if deployment_dtype is not torch.bfloat16:
        raise ValueError("packed-direct AIR-PCQR currently emits BF16 deployment deltas")
    model_dir = Path(model_dir).resolve()
    names = _module_tensor_names(module_name)
    shard_name = _module_shard(weight_map, module_name)
    shard_path = (model_dir / shard_name).resolve()
    if shard_path != model_dir and model_dir not in shard_path.parents:
        raise ValueError("checkpoint shard path escapes model_dir")
    if not shard_path.is_file():
        raise FileNotFoundError(f"checkpoint shard is missing: {shard_path}")
    observed_shard_hash = sha256_file(shard_path)
    if shard_sha256 is not None and observed_shard_hash != shard_sha256:
        raise ValueError("checkpoint shard hash mismatch")
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index_bytes = index_path.read_bytes()
    observed_index_hash = hashlib.sha256(index_bytes).hexdigest()
    if checkpoint_index_hash is not None and observed_index_hash != checkpoint_index_hash:
        raise ValueError("checkpoint index hash mismatch")
    index_payload = json.loads(index_bytes)
    if not isinstance(index_payload, Mapping):
        raise ValueError("checkpoint index must be a JSON object")
    index_weight_map = index_payload.get("weight_map")
    if not isinstance(index_weight_map, Mapping):
        raise ValueError("checkpoint index is missing its weight_map")
    normalized_weight_map = {str(key): str(value) for key, value in weight_map.items()}
    if normalized_weight_map != {str(key): str(value) for key, value in index_weight_map.items()}:
        raise ValueError("supplied weight_map differs from checkpoint index")

    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
        qweight_shape = tuple(handle.get_slice(names["qweight"]).get_shape())
        qzeros_shape = tuple(handle.get_slice(names["qzeros"]).get_shape())
        scales_shape = tuple(handle.get_slice(names["scales"]).get_shape())
        if len(qweight_shape) != 2 or len(qzeros_shape) != 2 or len(scales_shape) != 2:
            raise ValueError("packed qweight/qzeros/scales must be rank-2 tensors")
        qweight_dtype = handle.get_slice(names["qweight"]).get_dtype()
        qzero_dtype = handle.get_slice(names["qzeros"]).get_dtype()
        scale_dtype_name = handle.get_slice(names["scales"]).get_dtype()
        if qweight_dtype != "I32" or qzero_dtype != "I32":
            raise ValueError("packed qweight and qzeros must be int32")
        scale_dtype = {
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F64": torch.float64,
        }.get(scale_dtype_name)
        if scale_dtype is None:
            raise ValueError(f"unsupported scale tensor dtype: {scale_dtype_name}")

        groups, out_features = int(scales_shape[0]), int(scales_shape[1])
        packed_in_words, qweight_out = int(qweight_shape[0]), int(qweight_shape[1])
        qzero_groups, qzero_words = int(qzeros_shape[0]), int(qzeros_shape[1])
        in_features = packed_in_words * 32 // bits
        if qweight_out != out_features or qzero_groups != groups:
            raise ValueError("packed tensor shapes disagree on module geometry")
        if packed_in_words * 32 % bits != 0:
            raise ValueError("qweight packed words do not encode an integral W3 input width")
        if group_size * bits % 32 != 0:
            raise ValueError("group_size must map to whole qweight int32 words")
        words_per_group = group_size * bits // 32
        if packed_in_words != groups * words_per_group:
            raise ValueError("qweight packed words disagree with scales groups and group_size")
        if qzero_words * 32 < out_features * bits:
            raise ValueError("qzeros tensor is too short for output features")

        _validate_packed_route(
            route,
            module_name=module_name,
            out_features=out_features,
            in_features=in_features,
            groups=groups,
            group_size=group_size,
            scale_dtype=scale_dtype,
        )

        code_updates, scale_updates = _route_updates(route, in_features=in_features, groups=groups, group_size=group_size)
        affected = affected_group_keys(
            route.selected_code_indices,
            route.selected_scale_group_indices,
            in_features=in_features,
            groups=groups,
            group_size=group_size,
        )
        if not affected:
            raise ValueError("routable route must touch at least one quantizer group")

        records: list[PackedDirectGroupDelta] = []
        total_qweight_words = 0
        total_qzero_words = 0
        total_scale_scalars = 0
        logical_payload_bytes = 0
        for row, group in affected:
            if not (0 <= row < out_features and 0 <= group < groups):
                raise ValueError("affected group is outside packed module geometry")
            qweight_start = group * words_per_group
            qweight_end = qweight_start + words_per_group
            qweight_words = _tensor_slice_col(handle, names["qweight"], qweight_start, qweight_end, row).to(torch.int32)
            qzero_indices = _qzero_word_indices(row, bits=bits)
            if qzero_indices[-1] >= qzero_words:
                raise ValueError("qzero word index exceeds packed qzeros shape")
            qzero_words_tensor = _tensor_slice_1d(handle, names["qzeros"], group, qzero_indices[0], qzero_indices[-1] + 1).to(
                torch.int32
            )
            scale = _tensor_scalar(handle, names["scales"], group, row).to(dtype=scale_dtype)

            qweight_word_values = [int(value) for value in qweight_words.tolist()]
            current_codes = torch.tensor(
                [_extract_packed_code(qweight_word_values, offset, bits=bits) for offset in range(group_size)],
                dtype=torch.int64,
            )
            trial_codes = current_codes.clone()
            updates = tuple(sorted(code_updates.get((row, group), {}).items()))
            for offset, direction in updates:
                trial_value = int(trial_codes[offset].item()) + int(direction)
                if not (0 <= trial_value <= (1 << bits) - 1):
                    raise ValueError("route code update leaves the legal W3 code range")
                trial_codes[offset] = trial_value

            zero_point = _extract_checkpoint_zero(
                [int(value) for value in qzero_words_tensor.tolist()],
                row,
                bits=bits,
                word_base=qzero_indices[0],
            )
            if not (1 <= zero_point <= 1 << bits):
                raise ValueError("checkpoint zero point is outside the W3 +1 range")
            current_scale = scale.detach().cpu().contiguous()
            scale_updated = (row, group) in scale_updates
            if scale_updated:
                step, storage = scale_updates[(row, group)]
                trial_scale = torch.tensor(storage, dtype=scale_dtype)
                reproduced = (current_scale.float() * math.exp(step)).to(dtype=scale_dtype)
                if float(reproduced.item()) != float(trial_scale.item()):
                    raise ValueError("route scale log step does not reproduce its storage value")
                if math.copysign(1.0, float(trial_scale.item())) != math.copysign(1.0, float(current_scale.item())):
                    raise ValueError("trial scale storage value must preserve scale sign")
            else:
                trial_scale = current_scale.clone()
            if not torch.isfinite(trial_scale.float()) or float(trial_scale.item()) == 0.0:
                raise ValueError("trial scale storage value must be finite and nonzero")

            current_group = _deployment_group(
                codes=current_codes,
                scale=current_scale,
                qzero=zero_point,
                deployment_dtype=deployment_dtype,
            )
            trial_group = _deployment_group(
                codes=trial_codes,
                scale=trial_scale,
                qzero=zero_point,
                deployment_dtype=deployment_dtype,
            )
            delta = (trial_group - current_group).contiguous()
            accounted_derived_tensor_bytes = sum(
                int(tensor.numel() * tensor.element_size())
                for tensor in (current_codes, trial_codes, trial_scale, current_group, trial_group, delta)
            )
            group_bytes = (
                qweight_words.numel() * qweight_words.element_size()
                + qzero_words_tensor.numel() * qzero_words_tensor.element_size()
                + scale.numel() * scale.element_size()
            )
            total_qweight_words += int(qweight_words.numel())
            total_qzero_words += int(qzero_words_tensor.numel())
            total_scale_scalars += 1
            logical_payload_bytes += int(group_bytes)
            unsigned = PackedDirectGroupDelta(
                row_index=row,
                group_index=group,
                input_start=group * group_size,
                input_end=(group + 1) * group_size,
                qweight_word_start=qweight_start,
                qweight_word_end=qweight_end,
                qweight_packed_word_hash=tensor_sha256(qweight_words),
                qzero_word_indices=qzero_indices,
                qzero_packed_word_hash=tensor_sha256(qzero_words_tensor),
                scale_storage_hash=tensor_sha256(current_scale),
                zero_point=zero_point,
                code_updates=updates,
                scale_updated=scale_updated,
                current_scale_storage_hex=float(current_scale.item()).hex(),
                trial_scale_storage_hex=float(trial_scale.item()).hex(),
                trial_scale_storage_dtype=str(scale_dtype),
                current_group_hash=tensor_sha256(current_group),
                trial_group_hash=tensor_sha256(trial_group),
                delta_group_hash=tensor_sha256(delta),
                delta_values_hex=tuple(float(value).hex() for value in delta.tolist()),
                nonzero_values=int(torch.count_nonzero(delta).item()),
                logical_tensor_payload_bytes_materialized=int(group_bytes),
                accounted_derived_tensor_bytes=accounted_derived_tensor_bytes,
                touched_group_delta_bytes=int(delta.numel() * delta.element_size()),
                record_hash="",
            )
            records.append(dataclasses.replace(unsigned, record_hash=packed_direct_group_hash(unsigned)))

    read_receipt = PackedDirectReadReceipt(
        qweight_words=total_qweight_words,
        qzero_words=total_qzero_words,
        scale_scalars=total_scale_scalars,
        logical_tensor_payload_bytes_materialized=logical_payload_bytes,
        integrity_file_bytes_scanned=int(shard_path.stat().st_size) + len(index_bytes),
        read_scope=(
            "logical tensor payload materialized by safe_open.get_slice for affected groups only; "
            "whole-file SHA-256 byte-stream scans counted separately and do not imply tensor materialization"
        ),
    )
    touched_delta_bytes = sum(record.touched_group_delta_bytes for record in records)
    dense_candidate_bytes = out_features * in_features * torch.tensor([], dtype=torch.float32).element_size()
    unsigned_cert = PackedDirectDeltaCertificate(
        packed_direct_version=PACKED_DIRECT_DELTA_VERSION,
        claim_boundary=CLAIM_BOUNDARY,
        module_name=module_name,
        route_certificate_hash=route.certificate_hash,
        source_current_hash=route.source_current_hash,
        anchor_spec_hash=route.anchor_spec_hash,
        projected_qparam_step_hash=route.projected_qparam_step_hash,
        checkpoint_index_hash=observed_index_hash,
        checkpoint_weight_map_hash=canonical_hash(dict(sorted(normalized_weight_map.items()))),
        shard_name=shard_name,
        shard_sha256=observed_shard_hash,
        deployment_dtype=str(deployment_dtype),
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        bits=bits,
        affected_group_count=len(affected),
        affected_groups=affected,
        group_records=tuple(records),
        read_receipt=read_receipt,
        nonzero_delta_values=sum(record.nonzero_values for record in records),
        touched_group_delta_bytes=touched_delta_bytes,
        max_accounted_derived_tensor_bytes_per_group=max(record.accounted_derived_tensor_bytes for record in records),
        dense_hard_and_surrogate_weight_bytes_avoided=dense_candidate_bytes * 2,
        dense_candidate_weight_bytes_avoided=dense_candidate_bytes,
        full_module_unpack_count=0,
        full_candidate_weight_tensors=0,
        materialization_calls=0,
        candidate_checkpoint_bytes=0,
        source_anchor_binding_note=(
            "source_current_hash and anchor_spec_hash are upstream route bindings only; "
            "packed-direct sparse delta cannot locally recompute them without full unpack/materialization"
        ),
        working_set_accounting_note=(
            "max_accounted_derived_tensor_bytes_per_group sums explicit derived torch tensor payloads for one "
            "sequentially processed group; it is not allocator/RSS peak and excludes Python objects and library buffers"
        ),
        certificate_hash="",
    )
    return dataclasses.replace(unsigned_cert, certificate_hash=packed_direct_certificate_hash(unsigned_cert))


def validate_packed_direct_delta(certificate: PackedDirectDeltaCertificate) -> None:
    if certificate.certificate_hash != packed_direct_certificate_hash(certificate):
        raise ValueError("packed-direct delta certificate hash mismatch")
    if certificate.packed_direct_version != PACKED_DIRECT_DELTA_VERSION:
        raise ValueError("packed-direct delta certificate version mismatch")
    if (
        certificate.full_module_unpack_count != 0
        or certificate.full_candidate_weight_tensors != 0
        or certificate.materialization_calls != 0
        or certificate.candidate_checkpoint_bytes != 0
    ):
        raise ValueError("packed-direct certificate illegally records full materialization")
    if certificate.affected_group_count != len(certificate.group_records):
        raise ValueError("packed-direct affected group count mismatch")
    if certificate.affected_group_count <= 0:
        raise ValueError("packed-direct certificate must contain an affected group")
    if certificate.affected_groups != tuple((record.row_index, record.group_index) for record in certificate.group_records):
        raise ValueError("packed-direct affected group order mismatch")
    if certificate.affected_groups != tuple(sorted(set(certificate.affected_groups))):
        raise ValueError("packed-direct affected groups must be unique and sorted")
    if certificate.read_receipt.qweight_words != sum(
        record.qweight_word_end - record.qweight_word_start for record in certificate.group_records
    ):
        raise ValueError("packed-direct qweight word accounting mismatch")
    if certificate.read_receipt.qzero_words != sum(
        len(record.qzero_word_indices) for record in certificate.group_records
    ):
        raise ValueError("packed-direct qzero word accounting mismatch")
    if certificate.read_receipt.scale_scalars != certificate.affected_group_count:
        raise ValueError("packed-direct scale scalar accounting mismatch")
    if certificate.read_receipt.integrity_file_bytes_scanned <= 0:
        raise ValueError("packed-direct integrity scan byte accounting must be positive")
    if certificate.read_receipt.logical_tensor_payload_bytes_materialized != sum(
        record.logical_tensor_payload_bytes_materialized for record in certificate.group_records
    ):
        raise ValueError("packed-direct logical payload byte accounting mismatch")
    if certificate.touched_group_delta_bytes != sum(record.touched_group_delta_bytes for record in certificate.group_records):
        raise ValueError("packed-direct touched-group delta byte accounting mismatch")
    if certificate.nonzero_delta_values != sum(record.nonzero_values for record in certificate.group_records):
        raise ValueError("packed-direct nonzero delta accounting mismatch")
    if certificate.max_accounted_derived_tensor_bytes_per_group != max(
        record.accounted_derived_tensor_bytes for record in certificate.group_records
    ):
        raise ValueError("packed-direct derived tensor byte accounting mismatch")
    dense_bytes = certificate.out_features * certificate.in_features * torch.float32.itemsize
    if certificate.dense_candidate_weight_bytes_avoided != dense_bytes:
        raise ValueError("packed-direct dense candidate byte accounting mismatch")
    if certificate.dense_hard_and_surrogate_weight_bytes_avoided != 2 * dense_bytes:
        raise ValueError("packed-direct dense hard/surrogate byte accounting mismatch")
    expected_words_per_group = certificate.group_size * certificate.bits // 32
    for record in certificate.group_records:
        if record.record_hash != packed_direct_group_hash(record):
            raise ValueError("packed-direct group delta record hash mismatch")
        if record.input_end - record.input_start != certificate.group_size:
            raise ValueError("packed-direct group input width mismatch")
        if record.qweight_word_end - record.qweight_word_start != expected_words_per_group:
            raise ValueError("packed-direct group qweight span mismatch")
        if len(record.delta_values_hex) != certificate.group_size:
            raise ValueError("packed-direct group delta length mismatch")
        delta = torch.tensor([float.fromhex(value) for value in record.delta_values_hex], dtype=torch.float32)
        if record.delta_group_hash != tensor_sha256(delta):
            raise ValueError("packed-direct group delta payload hash mismatch")
        if record.nonzero_values != int(torch.count_nonzero(delta).item()):
            raise ValueError("packed-direct group nonzero count mismatch")
        scale_dtype = _dtype_from_string(record.trial_scale_storage_dtype)
        expected_payload_bytes = (
            (record.qweight_word_end - record.qweight_word_start) * torch.int32.itemsize
            + len(record.qzero_word_indices) * torch.int32.itemsize
            + scale_dtype.itemsize
        )
        if record.logical_tensor_payload_bytes_materialized != expected_payload_bytes:
            raise ValueError("packed-direct group logical payload byte accounting mismatch")
        expected_derived_bytes = (
            2 * certificate.group_size * torch.int64.itemsize
            + 3 * certificate.group_size * torch.float32.itemsize
            + scale_dtype.itemsize
        )
        if record.accounted_derived_tensor_bytes != expected_derived_bytes:
            raise ValueError("packed-direct group derived tensor byte accounting mismatch")
        if record.touched_group_delta_bytes != certificate.group_size * torch.float32.itemsize:
            raise ValueError("packed-direct group delta byte accounting mismatch")


def packed_direct_output_tangent(
    inputs: torch.Tensor,
    certificate: PackedDirectDeltaCertificate,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Apply packed-direct sparse delta records to module inputs."""

    validate_packed_direct_delta(certificate)
    if inputs.shape[-1] != certificate.in_features:
        raise ValueError("input feature dimension does not match packed-direct delta")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("compute_dtype must be float32 or float64")
    x = inputs.detach().to(device="cpu", dtype=compute_dtype)
    output = torch.zeros((*x.shape[:-1], certificate.out_features), dtype=compute_dtype, device="cpu")
    for record in certificate.group_records:
        values = torch.tensor([float.fromhex(value) for value in record.delta_values_hex], dtype=torch.float32).to(
            dtype=compute_dtype
        )
        output[..., record.row_index] += (x[..., record.input_start : record.input_end] * values).sum(dim=-1)
    return output
