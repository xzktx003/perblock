from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt


Decision = Literal["certified_skip", "certified_reduce", "no_claim_fallback"]
VERSION = "pcqr_v20_factorized_anytime_screening_v4"
_EPS = 1e-12
_WARM_START_COUNT = 8
_DEFAULT_MAX_DUAL_EVALUATIONS = 16
_MAX_DUAL_EVALUATIONS = 136
_DEFAULT_SUBGRADIENT_STEPS = (_DEFAULT_MAX_DUAL_EVALUATIONS // _WARM_START_COUNT) - 1
_DEFAULT_CHUNK_GROUP_SIZE = 64
_NO_OP_DIRECTION = -1
_DIRECTION_SIGNS = np.array([-1.0, 1.0], dtype=np.float64)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class _FactorizedProblem:
    scale_dev: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    scale_audit: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    dev_diag: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    dev_target: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    dev_cross: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    audit_diag: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    audit_target: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    audit_cross: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    dev_state_residual: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    audit_state_residual: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    legal_minus: npt.NDArray[np.bool_]
    legal_plus: npt.NDArray[np.bool_]
    input_copy_bytes: int


@dataclass(frozen=True)
class CompactMask:
    shape: tuple[int, ...]
    bit_count: int
    true_count: int
    packed_hex: str
    mask_hash: str


@dataclass(frozen=True)
class FactorizedDualPoint:
    lambda_code: float
    mu_scale: float
    nu_audit: float
    raw_lower_bound: float
    conservative_guard: float
    certified_lower_bound: float
    active_code_count: int
    active_scale_count: int
    active_audit_cost: float
    active_dev_cost: float
    active_state_hash: str
    active_direction_hash: str


@dataclass(frozen=True)
class ForcedBoundSummary:
    minimum_certified_lower_bound: float
    maximum_certified_lower_bound: float
    certified_lower_bound_hash: str
    common_guard: float


@dataclass(frozen=True)
class FactorizedAnytimeScreeningCertificate:
    version: str
    problem_hash: str
    tensor_profile_hash: str
    event_order_key_hash: str
    chunk_group_size: int
    code_budget: int
    scale_budget: int
    audit_threshold: float
    audit_tolerance: float
    improvement_epsilon: float
    decision: Decision
    reason: str
    incumbent_dev_cost: float
    incumbent_audit_cost: float
    incumbent_selection_hash: str
    incumbent_projected_step_hash: str
    multipliers: tuple[float, float, float]
    best_dual: FactorizedDualPoint
    max_dual_evaluations: int
    dual_evaluation_count: int
    dense_action_cell_count: int
    legal_forced_action_count: int
    source_reused_bytes: int
    source_tensor_bytes: int
    event_identity_payload_bytes: int
    auxiliary_mask_bytes: int
    auxiliary_persistent_bytes: int
    avoided_explicit_action_bytes: int
    net_tensor_bytes_saved: int
    net_new_bytes_saved: int
    dual_cell_visits: int
    forced_cell_visits: int
    hash_input_bytes_streamed: int
    input_copy_bytes: int
    mask_payload_bytes: int
    global_full_scan_count: int
    warm_start_span_pass_count: int
    dual_bound_pass_count: int
    forced_pass_count: int
    hash_input_pass_count: int
    prefix_closure_pass_count: int
    total_input_pass_count: int
    group_count: int
    coordinate_count: int
    direction_count: int
    strict_state_survivor_mask: CompactMask
    strict_action_survivor_mask: CompactMask
    incumbent_state_support_mask: CompactMask
    incumbent_action_support_mask: CompactMask
    adapter_state_keep_mask: CompactMask
    adapter_action_keep_mask: CompactMask
    prefix_event_survivor_mask: CompactMask
    prefix_event_keep_mask: CompactMask
    incumbent_state_support_count: int
    incumbent_action_support_count: int
    state_forced_bound_summary: ForcedBoundSummary
    action_forced_bound_summary: ForcedBoundSummary
    strict_screened_state_count: int
    strict_screened_action_count: int
    adapter_screened_state_count: int
    adapter_screened_action_count: int
    prefix_event_count: int
    prefix_event_keep_count: int
    prefix_screened_event_count: int
    prefix_closure_hash: str
    theorem_contract: Mapping[str, Any]
    decision_hash: str
    certificate_hash: str


@dataclass(frozen=True)
class _DualSummary:
    state_phi: npt.NDArray[np.float64]
    group_phi: npt.NDArray[np.float64]
    chosen_state: npt.NDArray[np.int64]
    raw_lower_bound: float
    guard: float
    active_code_count: int
    active_scale_count: int
    active_audit_cost: float
    active_dev_cost: float
    active_state_hash: str
    active_direction_hash: str
    magnitude: float


class _PackBitsStream:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.bit_count = math.prod(shape)
        self.true_count = 0
        self._bytes = bytearray()
        self._pending_value = 0
        self._pending_count = 0
        self._seen = 0

    def add(self, values: npt.NDArray[np.bool_]) -> None:
        flat = np.ravel(np.ascontiguousarray(values, dtype=np.bool_))
        self.true_count += int(np.count_nonzero(flat))
        offset = 0
        if self._pending_count:
            needed = min(8 - self._pending_count, int(flat.size))
            for item in flat[:needed]:
                if bool(item):
                    self._pending_value |= 1 << self._pending_count
                self._pending_count += 1
            offset = needed
            if self._pending_count == 8:
                self._bytes.append(self._pending_value)
                self._pending_value = 0
                self._pending_count = 0
        remaining = int(flat.size) - offset
        full_bit_count = (remaining // 8) * 8
        if full_bit_count:
            packed = np.packbits(flat[offset : offset + full_bit_count], bitorder="little")
            self._bytes.extend(_memory_bytes(packed))
            offset += full_bit_count
        for item in flat[offset:]:
            if bool(item):
                self._pending_value |= 1 << self._pending_count
            self._pending_count += 1
        self._seen += int(flat.size)

    def finish(self) -> CompactMask:
        if self._seen != self.bit_count:
            raise ValueError(f"mask stream expected {self.bit_count} bits but saw {self._seen}")
        if self._pending_count:
            self._bytes.append(self._pending_value)
            self._pending_value = 0
            self._pending_count = 0
        packed_hex = bytes(self._bytes).hex()
        payload = {"shape": self.shape, "bit_count": self.bit_count, "packed_hex": packed_hex}
        return CompactMask(
            shape=self.shape,
            bit_count=self.bit_count,
            true_count=self.true_count,
            packed_hex=packed_hex,
            mask_hash=_sha256_json(payload),
        )


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _sha256_bytes(chunks: Iterable[memoryview | bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def _memory_bytes(array: np.ndarray) -> memoryview:
    return memoryview(cast(Any, array)).cast("B")


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _validate_nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _validate_positive_int(value: int, name: str) -> int:
    observed = _validate_nonnegative_int(value, name)
    if observed < 1:
        raise ValueError(f"{name} must be positive")
    return observed


def _validate_nonnegative_float(value: float, name: str) -> float:
    observed = _require_finite(float(value), name)
    if observed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return observed


def _validate_hash_text(value: str, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a canonical lowercase SHA256 hex digest")
    return value


def _default_incumbent_identity_hash(label: str, *masks: np.ndarray) -> str:
    digest = hashlib.sha256(label.encode("utf-8"))
    for mask in masks:
        compact = pack_bool_mask(mask)
        digest.update(_normal_json(dataclasses.asdict(compact)).encode("utf-8"))
    return digest.hexdigest()


def _as_supported_float_array(values: Any, name: str, ndim: int) -> tuple[npt.NDArray[np.float32] | npt.NDArray[np.float64], int]:
    original = np.asarray(values)
    if original.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}")
    if original.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        array = np.ascontiguousarray(original, dtype=np.float64)
        copied = int(array.nbytes)
    elif not original.flags.c_contiguous:
        array = np.ascontiguousarray(original)
        copied = int(array.nbytes)
    else:
        array = original
        copied = 0
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return cast(npt.NDArray[np.float32] | npt.NDArray[np.float64], array), copied


def _as_bool_array(values: Any, name: str, ndim: int) -> tuple[npt.NDArray[np.bool_], int]:
    original = np.asarray(values)
    if original.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}")
    if original.dtype != np.dtype(np.bool_) or not original.flags.c_contiguous:
        array = np.ascontiguousarray(original, dtype=np.bool_)
        copied = int(array.nbytes)
    else:
        array = original
        copied = 0
    return cast(npt.NDArray[np.bool_], array), copied


def _validate_problem(
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    dev_diag: Any,
    dev_target: Any,
    dev_cross: Any,
    audit_diag: Any,
    audit_target: Any,
    audit_cross: Any,
    dev_state_residual: Any,
    audit_state_residual: Any,
    legal_minus: Any,
    legal_plus: Any,
) -> _FactorizedProblem:
    scale_dev, scale_dev_copy = _as_supported_float_array(scale_dev_costs, "scale_dev_costs", 2)
    scale_audit, scale_audit_copy = _as_supported_float_array(scale_audit_costs, "scale_audit_costs", 2)
    dev_d, dev_d_copy = _as_supported_float_array(dev_diag, "dev_diag", 2)
    dev_t, dev_t_copy = _as_supported_float_array(dev_target, "dev_target", 2)
    dev_c, dev_c_copy = _as_supported_float_array(dev_cross, "dev_cross", 2)
    audit_d, audit_d_copy = _as_supported_float_array(audit_diag, "audit_diag", 2)
    audit_t, audit_t_copy = _as_supported_float_array(audit_target, "audit_target", 2)
    audit_c, audit_c_copy = _as_supported_float_array(audit_cross, "audit_cross", 2)
    dev_residual, dev_residual_copy = _as_supported_float_array(dev_state_residual, "dev_state_residual", 2)
    audit_residual, audit_residual_copy = _as_supported_float_array(audit_state_residual, "audit_state_residual", 2)
    legal_m, legal_m_copy = _as_bool_array(legal_minus, "legal_minus", 2)
    legal_p, legal_p_copy = _as_bool_array(legal_plus, "legal_plus", 2)
    if scale_dev.shape != scale_audit.shape or scale_dev.shape != dev_residual.shape or scale_dev.shape != audit_residual.shape:
        raise ValueError("scale costs and residual arrays must have the same shape")
    if scale_dev.shape[1] != 2:
        raise ValueError("scale costs and residual arrays must have shape [G, 2]")
    matrix_shape = dev_d.shape
    if scale_dev.shape[0] == 0 or matrix_shape[1] == 0:
        raise ValueError("factorized problem must have non-empty G and C dimensions")
    for name, array in (
        ("dev_target", dev_t),
        ("dev_cross", dev_c),
        ("audit_diag", audit_d),
        ("audit_target", audit_t),
        ("audit_cross", audit_c),
        ("legal_minus", legal_m),
        ("legal_plus", legal_p),
    ):
        if array.shape != matrix_shape:
            raise ValueError(f"{name} must have shape {matrix_shape}")
    if matrix_shape[0] != scale_dev.shape[0]:
        raise ValueError("factorized code arrays must have leading group dimension G")
    return _FactorizedProblem(
        scale_dev=scale_dev,
        scale_audit=scale_audit,
        dev_diag=dev_d,
        dev_target=dev_t,
        dev_cross=dev_c,
        audit_diag=audit_d,
        audit_target=audit_t,
        audit_cross=audit_c,
        dev_state_residual=dev_residual,
        audit_state_residual=audit_residual,
        legal_minus=legal_m,
        legal_plus=legal_p,
        input_copy_bytes=(
            scale_dev_copy
            + scale_audit_copy
            + dev_d_copy
            + dev_t_copy
            + dev_c_copy
            + audit_d_copy
            + audit_t_copy
            + audit_c_copy
            + dev_residual_copy
            + audit_residual_copy
            + legal_m_copy
            + legal_p_copy
        ),
    )


def _array_digest(array: np.ndarray) -> Mapping[str, Any]:
    contiguous = np.ascontiguousarray(array)
    metadata = {"shape": tuple(int(x) for x in contiguous.shape), "dtype": str(contiguous.dtype)}
    digest = hashlib.sha256()
    digest.update(_normal_json(metadata).encode("utf-8"))
    digest.update(_memory_bytes(contiguous))
    return {**metadata, "sha256": digest.hexdigest(), "nbytes": int(contiguous.nbytes)}


def _problem_digest(problem: _FactorizedProblem) -> Mapping[str, Any]:
    return {
        "scale_dev": _array_digest(problem.scale_dev),
        "scale_audit": _array_digest(problem.scale_audit),
        "dev_diag": _array_digest(problem.dev_diag),
        "dev_target": _array_digest(problem.dev_target),
        "dev_cross": _array_digest(problem.dev_cross),
        "audit_diag": _array_digest(problem.audit_diag),
        "audit_target": _array_digest(problem.audit_target),
        "audit_cross": _array_digest(problem.audit_cross),
        "dev_state_residual": _array_digest(problem.dev_state_residual),
        "audit_state_residual": _array_digest(problem.audit_state_residual),
        "legal_minus": _array_digest(problem.legal_minus),
        "legal_plus": _array_digest(problem.legal_plus),
    }


def _hash_input_bytes_from_digest(digest: Mapping[str, Any]) -> int:
    return int(sum(int(cast(Mapping[str, Any], value)["nbytes"]) for value in digest.values()))


def _problem_hash_from_digest(
    digest: Mapping[str, Any],
    *,
    event_order_key_hash: str,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    chunk_group_size: int,
) -> str:
    return _sha256_json(
        {
            "version": VERSION,
            "chunk_group_size": chunk_group_size,
            "code_budget": code_budget,
            "scale_budget": scale_budget,
            "audit_threshold": audit_threshold,
            "event_order_key_hash": event_order_key_hash,
            "tensors": digest,
        }
    )


def _tensor_profile_hash_from_digest(digest: Mapping[str, Any], *, event_order_key_hash: str) -> str:
    return _sha256_json({"tensors": digest, "event_order_key_hash": event_order_key_hash})


def _problem_shape(problem: _FactorizedProblem) -> tuple[int, int, int]:
    return int(problem.dev_diag.shape[0]), int(problem.dev_diag.shape[1]), 2


def _group_slices(group_count: int, chunk_group_size: int) -> Iterable[slice]:
    for start in range(0, group_count, chunk_group_size):
        yield slice(start, min(group_count, start + chunk_group_size))


def _chunk_costs(
    problem: _FactorizedProblem,
    group_slice: slice,
    *,
    audit: bool,
) -> npt.NDArray[np.float64]:
    diag = (problem.audit_diag if audit else problem.dev_diag)[group_slice].astype(np.float64, copy=False)
    target = (problem.audit_target if audit else problem.dev_target)[group_slice].astype(np.float64, copy=False)
    cross = (problem.audit_cross if audit else problem.dev_cross)[group_slice].astype(np.float64, copy=False)
    residual_array = problem.audit_state_residual if audit else problem.dev_state_residual
    residual = residual_array[group_slice].astype(np.float64, copy=False)
    base = 0.5 * diag[:, None, :, None]
    linear = -diag[:, None, :, None] * target[:, None, :, None] + cross[:, None, :, None] * residual[:, :, None, None]
    return np.ascontiguousarray(base + linear * _DIRECTION_SIGNS[None, None, None, :])


def _chunk_legal(problem: _FactorizedProblem, group_slice: slice) -> npt.NDArray[np.bool_]:
    minus = problem.legal_minus[group_slice]
    plus = problem.legal_plus[group_slice]
    return np.ascontiguousarray(np.stack((minus, plus), axis=-1)[:, None, :, :].repeat(2, axis=1))


def explicit_action_costs(
    *,
    diag: Any,
    target: Any,
    cross: Any,
    state_residual: Any,
) -> npt.NDArray[np.float64]:
    diag_arr = np.asarray(diag, dtype=np.float64)
    target_arr = np.asarray(target, dtype=np.float64)
    cross_arr = np.asarray(cross, dtype=np.float64)
    residual_arr = np.asarray(state_residual, dtype=np.float64)
    if diag_arr.shape != target_arr.shape or diag_arr.shape != cross_arr.shape:
        raise ValueError("diag, target, and cross must share shape [G, C]")
    if residual_arr.shape != (diag_arr.shape[0], 2):
        raise ValueError("state_residual must have shape [G, 2]")
    return np.ascontiguousarray(
        0.5 * diag_arr[:, None, :, None]
        + (-diag_arr[:, None, :, None] * target_arr[:, None, :, None] + cross_arr[:, None, :, None] * residual_arr[:, :, None, None])
        * _DIRECTION_SIGNS[None, None, None, :]
    )


def explicit_legal_mask(*, legal_minus: Any, legal_plus: Any) -> npt.NDArray[np.bool_]:
    minus = np.asarray(legal_minus, dtype=np.bool_)
    plus = np.asarray(legal_plus, dtype=np.bool_)
    if minus.shape != plus.shape:
        raise ValueError("legal_minus and legal_plus must share shape [G, C]")
    return np.ascontiguousarray(np.stack((minus, plus), axis=-1)[:, None, :, :].repeat(2, axis=1))


def _compact_mask_from_mapping(payload: Mapping[str, Any]) -> CompactMask:
    return CompactMask(
        shape=tuple(int(x) for x in payload["shape"]),  # type: ignore[arg-type]
        bit_count=int(payload["bit_count"]),
        true_count=int(payload["true_count"]),
        packed_hex=str(payload["packed_hex"]),
        mask_hash=str(payload["mask_hash"]),
    )


def pack_bool_mask(mask: Any) -> CompactMask:
    packer = _PackBitsStream(tuple(int(x) for x in np.asarray(mask).shape))
    packer.add(np.asarray(mask, dtype=np.bool_))
    return packer.finish()


def unpack_bool_mask(mask: CompactMask | Mapping[str, Any]) -> npt.NDArray[np.bool_]:
    compact = _compact_mask_from_mapping(mask) if isinstance(mask, Mapping) else mask
    packed = np.frombuffer(bytes.fromhex(compact.packed_hex), dtype=np.uint8)
    flat: npt.NDArray[np.bool_] = np.unpackbits(packed, bitorder="little")[: compact.bit_count].astype(
        np.bool_, copy=False
    )
    observed = np.ascontiguousarray(flat.reshape(compact.shape))
    if int(np.count_nonzero(observed)) != compact.true_count:
        raise ValueError("compact mask true_count mismatch")
    if pack_bool_mask(observed).mask_hash != compact.mask_hash:
        raise ValueError("compact mask hash mismatch")
    return observed


def _value_span_streaming(problem: _FactorizedProblem, *, chunk_group_size: int) -> float:
    minimum = math.inf
    maximum = -math.inf
    for array in (problem.scale_dev, problem.scale_audit):
        values64 = array.astype(np.float64, copy=False)
        minimum = min(minimum, float(values64.min()))
        maximum = max(maximum, float(values64.max()))
    group_count, _, _ = _problem_shape(problem)
    for group_slice in _group_slices(group_count, chunk_group_size):
        legal = _chunk_legal(problem, group_slice)
        if np.any(legal):
            for costs in (_chunk_costs(problem, group_slice, audit=False), _chunk_costs(problem, group_slice, audit=True)):
                selected = costs[legal]
                minimum = min(minimum, float(selected.min()))
                maximum = max(maximum, float(selected.max()))
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        return 1.0
    return float(max(1.0, maximum - minimum))


def _warm_start_multipliers(problem: _FactorizedProblem, *, chunk_group_size: int) -> tuple[tuple[float, float, float], ...]:
    span = _value_span_streaming(problem, chunk_group_size=chunk_group_size)
    starts = (
        (0.0, 0.0, 0.0),
        (span, 0.0, 0.0),
        (0.0, span, 0.0),
        (0.0, 0.0, span),
        (span, span, 0.0),
        (span, 0.0, span),
        (0.0, span, span),
        (span, span, span),
    )
    if len(starts) != _WARM_START_COUNT:
        raise AssertionError("warm-start count must stay fixed for reproducible certificates")
    return starts


def _guard_from_magnitude(*, magnitude: float, evaluation_index: int, operation_count: int) -> float:
    return float((160.0 + evaluation_index + operation_count) * math.ulp(1.0) * max(1.0, magnitude))


def _digest_int64_array(array: npt.NDArray[np.int64]) -> str:
    contiguous = np.ascontiguousarray(array, dtype=np.int64)
    return _sha256_bytes((_memory_bytes(contiguous),))


def _evaluate_dual_streaming(
    problem: _FactorizedProblem,
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    lambda_code: float,
    mu_scale: float,
    nu_audit: float,
    evaluation_index: int,
    chunk_group_size: int,
) -> _DualSummary:
    lambda_code = max(0.0, _require_finite(float(lambda_code), "lambda_code"))
    mu_scale = max(0.0, _require_finite(float(mu_scale), "mu_scale"))
    nu_audit = max(0.0, _require_finite(float(nu_audit), "nu_audit"))
    group_count, coordinate_count, _ = _problem_shape(problem)
    state_phi: npt.NDArray[np.float64] = np.empty((group_count, 2), dtype=np.float64)
    group_phi: npt.NDArray[np.float64] = np.empty(group_count, dtype=np.float64)
    chosen_state: npt.NDArray[np.int64] = np.empty(group_count, dtype=np.int64)
    active_direction_digest = hashlib.sha256()
    raw_sum = 0.0
    magnitude = abs(lambda_code * code_budget) + abs(mu_scale * scale_budget) + abs(nu_audit * audit_threshold)
    active_code_count = 0
    active_dev = 0.0
    active_audit = 0.0
    state_scale = np.array([0.0, 1.0], dtype=np.float64)[None, :]

    for group_slice in _group_slices(group_count, chunk_group_size):
        scale_dev = problem.scale_dev[group_slice].astype(np.float64, copy=False)
        scale_audit = problem.scale_audit[group_slice].astype(np.float64, copy=False)
        code_dev = _chunk_costs(problem, group_slice, audit=False)
        code_audit = _chunk_costs(problem, group_slice, audit=True)
        legal = _chunk_legal(problem, group_slice)
        adjusted = code_dev + lambda_code + nu_audit * code_audit
        legal_adjusted = np.where(legal, adjusted, np.inf)
        direction_min = np.min(legal_adjusted, axis=3)
        direction_argmin = np.argmin(legal_adjusted, axis=3).astype(np.int64, copy=False)
        has_event = direction_min < 0.0
        coordinate_min = np.where(has_event, direction_min, 0.0)
        chosen_direction = np.where(has_event, direction_argmin, _NO_OP_DIRECTION).astype(np.int64, copy=False)
        local_state_phi = scale_dev + mu_scale * state_scale + nu_audit * scale_audit + np.sum(coordinate_min, axis=2)
        local_chosen_state = np.argmin(local_state_phi, axis=1).astype(np.int64, copy=False)
        local_group_phi = local_state_phi[np.arange(local_state_phi.shape[0]), local_chosen_state]

        state_phi[group_slice] = local_state_phi
        group_phi[group_slice] = local_group_phi
        chosen_state[group_slice] = local_chosen_state
        raw_sum += float(np.sum(local_group_phi))

        local_rows = np.arange(local_state_phi.shape[0])
        active_scale = local_chosen_state
        active_dev += float(np.sum(scale_dev[local_rows, active_scale]))
        active_audit += float(np.sum(scale_audit[local_rows, active_scale]))
        active_dirs = chosen_direction[local_rows[:, None], active_scale[:, None], np.arange(coordinate_count)]
        active_direction_digest.update(_memory_bytes(np.ascontiguousarray(active_dirs, dtype=np.int64)))
        selected = active_dirs >= 0
        active_code_count += int(np.count_nonzero(selected))
        if np.any(selected):
            coord_index = np.broadcast_to(np.arange(coordinate_count), active_dirs.shape)
            row_grid = np.broadcast_to(local_rows[:, None], active_dirs.shape)
            state_grid = np.broadcast_to(active_scale[:, None], active_dirs.shape)
            active_dev += float(
                np.sum(code_dev[row_grid[selected], state_grid[selected], coord_index[selected], active_dirs[selected]])
            )
            active_audit += float(
                np.sum(code_audit[row_grid[selected], state_grid[selected], coord_index[selected], active_dirs[selected]])
            )

        magnitude += float(np.sum(np.abs(scale_dev)))
        magnitude += float(np.sum(np.abs(mu_scale * state_scale)))
        magnitude += float(np.sum(np.abs(nu_audit * scale_audit)))
        magnitude += float(np.sum(np.abs(adjusted[legal])))

    raw = raw_sum - lambda_code * code_budget - mu_scale * scale_budget - nu_audit * audit_threshold
    guard = _guard_from_magnitude(
        magnitude=magnitude,
        evaluation_index=evaluation_index,
        operation_count=max(1, int(group_count * 2 * coordinate_count * 2 + problem.scale_dev.size)),
    )
    return _DualSummary(
        state_phi=state_phi,
        group_phi=group_phi,
        chosen_state=chosen_state,
        raw_lower_bound=float(raw),
        guard=guard,
        active_code_count=active_code_count,
        active_scale_count=int(np.count_nonzero(chosen_state)),
        active_audit_cost=float(active_audit),
        active_dev_cost=float(active_dev),
        active_state_hash=_digest_int64_array(chosen_state),
        active_direction_hash=active_direction_digest.hexdigest(),
        magnitude=magnitude,
    )


def evaluate_fixed_multipliers(
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    dev_diag: Any,
    dev_target: Any,
    dev_cross: Any,
    audit_diag: Any,
    audit_target: Any,
    audit_cross: Any,
    dev_state_residual: Any,
    audit_state_residual: Any,
    legal_minus: Any,
    legal_plus: Any,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    lambda_code: float,
    mu_scale: float,
    nu_audit: float,
    chunk_group_size: int = _DEFAULT_CHUNK_GROUP_SIZE,
) -> FactorizedDualPoint:
    problem = _validate_problem(
        scale_dev_costs=scale_dev_costs,
        scale_audit_costs=scale_audit_costs,
        dev_diag=dev_diag,
        dev_target=dev_target,
        dev_cross=dev_cross,
        audit_diag=audit_diag,
        audit_target=audit_target,
        audit_cross=audit_cross,
        dev_state_residual=dev_state_residual,
        audit_state_residual=audit_state_residual,
        legal_minus=legal_minus,
        legal_plus=legal_plus,
    )
    summary = _evaluate_dual_streaming(
        problem,
        code_budget=_validate_nonnegative_int(code_budget, "code_budget"),
        scale_budget=_validate_nonnegative_int(scale_budget, "scale_budget"),
        audit_threshold=_require_finite(float(audit_threshold), "audit_threshold"),
        lambda_code=lambda_code,
        mu_scale=mu_scale,
        nu_audit=nu_audit,
        evaluation_index=1,
        chunk_group_size=_validate_positive_int(chunk_group_size, "chunk_group_size"),
    )
    return _dual_from_summary(summary, lambda_code=lambda_code, mu_scale=mu_scale, nu_audit=nu_audit)


def _dual_from_summary(
    summary: _DualSummary,
    *,
    lambda_code: float,
    mu_scale: float,
    nu_audit: float,
) -> FactorizedDualPoint:
    return FactorizedDualPoint(
        lambda_code=float(lambda_code),
        mu_scale=float(mu_scale),
        nu_audit=float(nu_audit),
        raw_lower_bound=summary.raw_lower_bound,
        conservative_guard=summary.guard,
        certified_lower_bound=float(summary.raw_lower_bound - summary.guard),
        active_code_count=summary.active_code_count,
        active_scale_count=summary.active_scale_count,
        active_audit_cost=summary.active_audit_cost,
        active_dev_cost=summary.active_dev_cost,
        active_state_hash=summary.active_state_hash,
        active_direction_hash=summary.active_direction_hash,
    )


def _dual_key(point: FactorizedDualPoint) -> tuple[float, float, float, str, str]:
    return (
        -point.certified_lower_bound,
        point.raw_lower_bound,
        point.conservative_guard,
        point.active_state_hash,
        point.active_direction_hash,
    )


def _projected_subgradient_search(
    problem: _FactorizedProblem,
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    step_count: int,
    chunk_group_size: int,
) -> tuple[FactorizedDualPoint, _DualSummary, int]:
    if isinstance(step_count, bool) or not isinstance(step_count, int):
        raise TypeError("subgradient_steps must be an integer")
    if step_count < 0:
        raise ValueError("subgradient_steps must be non-negative")
    evaluation_count = 0
    best_point: FactorizedDualPoint | None = None
    best_summary: _DualSummary | None = None
    for start in _warm_start_multipliers(problem, chunk_group_size=chunk_group_size):
        lamb, mu, nu = start
        base_step = max(1.0, lamb, mu, nu)
        for step in range(step_count + 1):
            evaluation_count += 1
            summary = _evaluate_dual_streaming(
                problem,
                code_budget=code_budget,
                scale_budget=scale_budget,
                audit_threshold=audit_threshold,
                lambda_code=lamb,
                mu_scale=mu,
                nu_audit=nu,
                evaluation_index=evaluation_count,
                chunk_group_size=chunk_group_size,
            )
            point = _dual_from_summary(summary, lambda_code=lamb, mu_scale=mu, nu_audit=nu)
            if best_point is None or _dual_key(point) < _dual_key(best_point):
                best_point = point
                best_summary = summary
            if step == step_count:
                continue
            rate = base_step / math.sqrt(float(step + 1))
            lamb = max(0.0, lamb + rate * (point.active_code_count - code_budget))
            mu = max(0.0, mu + rate * (point.active_scale_count - scale_budget))
            nu = max(0.0, nu + rate * (point.active_audit_cost - audit_threshold))
    if best_point is None or best_summary is None:
        raise AssertionError("at least one dual point must be evaluated")
    return best_point, best_summary, evaluation_count


def _default_incumbent_state_mask(problem: _FactorizedProblem) -> npt.NDArray[np.bool_]:
    state_mask = np.zeros(problem.scale_dev.shape, dtype=np.bool_)
    state_mask[:, 0] = True
    return np.ascontiguousarray(state_mask)


def _default_incumbent_action_mask(problem: _FactorizedProblem) -> npt.NDArray[np.bool_]:
    group_count, coordinate_count, direction_count = _problem_shape(problem)
    return np.zeros((group_count, 2, coordinate_count, direction_count), dtype=np.bool_)


def _validate_optional_mask(values: Any, *, name: str, shape: tuple[int, ...]) -> npt.NDArray[np.bool_]:
    mask = np.ascontiguousarray(values, dtype=np.bool_)
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return mask


def _incumbent_action_has_illegal_selection(
    problem: _FactorizedProblem,
    incumbent_action: npt.NDArray[np.bool_],
    *,
    chunk_group_size: int,
) -> bool:
    group_count, _, _ = _problem_shape(problem)
    for group_slice in _group_slices(group_count, chunk_group_size):
        selected = incumbent_action[group_slice]
        if not np.any(selected):
            continue
        legal = _chunk_legal(problem, group_slice)
        if np.any(np.logical_and(selected, np.logical_not(legal))):
            return True
    return False


def _validate_incumbent_support(
    incumbent_state: npt.NDArray[np.bool_],
    incumbent_action: npt.NDArray[np.bool_],
    *,
    code_budget: int,
    scale_budget: int,
) -> None:
    if not np.all(np.sum(incumbent_state, axis=1) == 1):
        raise ValueError("incumbent_state_mask must select exactly one state per group")
    selected_state = np.argmax(incumbent_state, axis=1)
    scale_count = int(np.count_nonzero(selected_state))
    if scale_count > scale_budget:
        raise ValueError("incumbent_state_mask exceeds scale_budget")
    action_count = int(np.count_nonzero(incumbent_action))
    if action_count > code_budget:
        raise ValueError("incumbent_action_mask exceeds code_budget")
    if np.any(np.sum(incumbent_action, axis=3) > 1):
        raise ValueError("incumbent_action_mask selects multiple directions for one [group,state,coord]")
    for group_index, state_index in enumerate(selected_state):
        other_state = 1 - int(state_index)
        if np.any(incumbent_action[group_index, other_state]):
            raise ValueError("incumbent_action_mask can only select actions in the incumbent state")


def _finish_forced_summary(
    *,
    minimum: float,
    maximum: float,
    digest: hashlib._Hash,
    guard: float,
) -> ForcedBoundSummary:
    if not math.isfinite(minimum):
        minimum = math.inf
        maximum = math.inf
    digest.update(repr(float(guard)).encode("utf-8"))
    return ForcedBoundSummary(
        minimum_certified_lower_bound=float(minimum - guard) if math.isfinite(minimum) else math.inf,
        maximum_certified_lower_bound=float(maximum - guard) if math.isfinite(maximum) else math.inf,
        certified_lower_bound_hash=digest.hexdigest(),
        common_guard=guard,
    )


def _default_event_order_keys(group_count: int, coordinate_count: int) -> npt.NDArray[np.int64]:
    keys = np.empty((group_count, 2, coordinate_count), dtype=np.int64)
    for group_index in range(group_count):
        for state_index in range(2):
            for coordinate_index in range(coordinate_count):
                keys[group_index, state_index, coordinate_index] = (
                    (group_index * 2 + state_index) * coordinate_count + coordinate_index
                )
    return np.ascontiguousarray(keys)


def _validate_event_order_keys(values: Any, *, shape: tuple[int, int, int]) -> npt.NDArray[np.int64]:
    original = np.asarray(values)
    if original.shape != shape:
        raise ValueError(f"event_order_keys must have shape {shape}")
    if original.dtype.kind not in {"i", "u"} or original.dtype == np.dtype(np.bool_):
        raise ValueError("event_order_keys must have a non-bool integer dtype")
    array = np.ascontiguousarray(original, dtype=np.int64)
    if np.unique(array).size != array.size:
        raise ValueError("event_order_keys must be globally unique")
    return array


def _event_order_key_hash(event_order_keys: npt.NDArray[np.int64]) -> str:
    return str(_array_digest(np.ascontiguousarray(event_order_keys, dtype=np.int64))["sha256"])


def _best_negative_events_for_chunk(
    *,
    code_dev: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    order_keys: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int8], npt.NDArray[np.bool_]]:
    local_shape = code_dev.shape[:3]
    best_cost = np.full(local_shape, np.inf, dtype=np.float64)
    best_key = np.full(local_shape, -1, dtype=np.int64)
    best_direction = np.full(local_shape, _NO_OP_DIRECTION, dtype=np.int8)
    valid = np.zeros(local_shape, dtype=np.bool_)
    for direction_index in range(2):
        direction_cost = code_dev[:, :, :, direction_index]
        direction_legal = legal[:, :, :, direction_index]
        direction_valid = np.logical_and(direction_legal, direction_cost < 0.0)
        better = np.logical_and(direction_valid, direction_cost < best_cost)
        best_cost = np.where(better, direction_cost, best_cost)
        best_key = np.where(better, order_keys, best_key)
        best_direction = np.where(better, direction_index, best_direction)
        valid = np.logical_or(valid, better)
    return best_cost, best_key, best_direction, valid


def _prefix_closure_hash(
    best_dev_costs: npt.NDArray[np.float64],
    best_event_order_keys: npt.NDArray[np.int64],
    best_event_directions: npt.NDArray[np.int8],
    event_survivor_mask: npt.NDArray[np.bool_],
    event_keep_mask: npt.NDArray[np.bool_],
) -> str:
    rows: list[tuple[int, int, int, float, int, int, bool, bool]] = []
    for index in np.ndindex(best_dev_costs.shape):
        cost = float(best_dev_costs[index])
        if not math.isfinite(cost):
            continue
        rows.append(
            (
                int(index[0]),
                int(index[1]),
                int(index[2]),
                cost,
                int(best_event_order_keys[index]),
                int(best_event_directions[index]),
                bool(event_survivor_mask[index]),
                bool(event_keep_mask[index]),
            )
        )
    return _sha256_json(rows)


def _validate_incumbent_best_event_prefix_contract(
    *,
    incumbent_state_mask: npt.NDArray[np.bool_],
    incumbent_action_mask: npt.NDArray[np.bool_],
    best_event_cost: npt.NDArray[np.float64],
    best_event_order_key: npt.NDArray[np.int64],
    best_event_direction: npt.NDArray[np.int8],
    prefix_event_keep: npt.NDArray[np.bool_],
) -> None:
    group_count, _, coordinate_count = best_event_cost.shape
    selected_states = np.argmax(incumbent_state_mask, axis=1)
    for group_index in range(group_count):
        state_index = int(selected_states[group_index])
        lane_selected = np.zeros(coordinate_count, dtype=np.bool_)
        for coordinate_index in range(coordinate_count):
            selected_directions = np.flatnonzero(incumbent_action_mask[group_index, state_index, coordinate_index])
            if selected_directions.size > 1:
                raise ValueError("incumbent_action_mask selects multiple directions for one [group,state,coord]")
            if selected_directions.size == 0:
                continue
            direction = int(selected_directions[0])
            best_direction = int(best_event_direction[group_index, state_index, coordinate_index])
            if not math.isfinite(float(best_event_cost[group_index, state_index, coordinate_index])):
                raise ValueError("incumbent_action_mask selects a coordinate without a V17 best negative event")
            if direction != best_direction:
                raise ValueError("incumbent_action_mask must select the V17 dev-best negative direction")
            lane_selected[coordinate_index] = True
        ordered: list[tuple[float, int, int, int]] = []
        for coordinate_index in range(coordinate_count):
            cost = float(best_event_cost[group_index, state_index, coordinate_index])
            if not math.isfinite(cost):
                continue
            ordered.append(
                (
                    cost,
                    int(best_event_order_key[group_index, state_index, coordinate_index]),
                    coordinate_index,
                    int(best_event_direction[group_index, state_index, coordinate_index]),
                )
            )
        ordered.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        seen_gap = False
        for _, _, coordinate_index, _ in ordered:
            if lane_selected[coordinate_index]:
                if seen_gap:
                    raise ValueError("incumbent selected best events must form a prefix in V17 event order")
                if not bool(prefix_event_keep[group_index, state_index, coordinate_index]):
                    raise ValueError("incumbent selected best event is not kept by prefix closure")
            else:
                seen_gap = True


def _screen_forced_items_streaming(
    problem: _FactorizedProblem,
    *,
    best: FactorizedDualPoint,
    summary: _DualSummary,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    incumbent_dev_cost: float,
    improvement_epsilon: float,
    dual_evaluation_count: int,
    incumbent_state_mask: npt.NDArray[np.bool_],
    incumbent_action_mask: npt.NDArray[np.bool_],
    event_order_keys: npt.NDArray[np.int64],
    chunk_group_size: int,
) -> tuple[
    CompactMask,
    CompactMask,
    CompactMask,
    CompactMask,
    CompactMask,
    CompactMask,
    ForcedBoundSummary,
    ForcedBoundSummary,
    int,
    int,
    int,
    str,
]:
    cutoff = incumbent_dev_cost - improvement_epsilon
    group_count, coordinate_count, direction_count = _problem_shape(problem)
    dense_action_count = group_count * 2 * coordinate_count * direction_count
    magnitude = (
        abs(best.lambda_code * code_budget)
        + abs(best.mu_scale * scale_budget)
        + abs(best.nu_audit * audit_threshold)
        + abs(summary.raw_lower_bound)
        + float(np.sum(np.abs(summary.state_phi)))
        + float(np.sum(np.abs(summary.group_phi)))
        + summary.magnitude
    )
    common_guard = _guard_from_magnitude(
        magnitude=magnitude,
        evaluation_index=dual_evaluation_count + group_count * 2 + dense_action_count,
        operation_count=max(1, int(dense_action_count + problem.scale_dev.size + dense_action_count)),
    )

    state_raw = summary.raw_lower_bound + summary.state_phi - summary.group_phi[:, None]
    state_certified = state_raw - common_guard
    strict_state = state_certified < cutoff
    adapter_state = np.logical_or(strict_state, incumbent_state_mask)
    state_digest = hashlib.sha256()
    state_digest.update(_memory_bytes(np.ascontiguousarray(state_raw, dtype=np.float64)))
    state_summary = _finish_forced_summary(
        minimum=float(np.min(state_raw)),
        maximum=float(np.max(state_raw)),
        digest=state_digest,
        guard=common_guard,
    )

    strict_state_packer = _PackBitsStream(tuple(int(x) for x in strict_state.shape))
    adapter_state_packer = _PackBitsStream(tuple(int(x) for x in adapter_state.shape))
    strict_action_packer = _PackBitsStream((group_count, 2, coordinate_count, direction_count))
    adapter_action_packer = _PackBitsStream((group_count, 2, coordinate_count, direction_count))
    strict_state_packer.add(strict_state)
    adapter_state_packer.add(adapter_state)

    action_digest = hashlib.sha256()
    action_minimum = math.inf
    action_maximum = -math.inf
    best_event_cost = np.full((group_count, 2, coordinate_count), np.inf, dtype=np.float64)
    best_event_order_key = np.full((group_count, 2, coordinate_count), -1, dtype=np.int64)
    best_event_direction = np.full((group_count, 2, coordinate_count), _NO_OP_DIRECTION, dtype=np.int8)
    best_event_survivor = np.zeros((group_count, 2, coordinate_count), dtype=np.bool_)
    for group_slice in _group_slices(group_count, chunk_group_size):
        code_dev = _chunk_costs(problem, group_slice, audit=False)
        code_audit = _chunk_costs(problem, group_slice, audit=True)
        legal = _chunk_legal(problem, group_slice)
        adjusted = code_dev + best.lambda_code + best.nu_audit * code_audit
        legal_adjusted = np.where(legal, adjusted, np.inf)
        direction_min = np.min(legal_adjusted, axis=3)
        coordinate_min = np.where(direction_min < 0.0, direction_min, 0.0)
        action_raw = (
            summary.raw_lower_bound
            + summary.state_phi[group_slice, :, None, None]
            - summary.group_phi[group_slice, None, None, None]
            - coordinate_min[:, :, :, None]
            + adjusted
        )
        legal_raw = action_raw[legal]
        if legal_raw.size:
            action_minimum = min(action_minimum, float(legal_raw.min()))
            action_maximum = max(action_maximum, float(legal_raw.max()))
            action_digest.update(_memory_bytes(np.ascontiguousarray(legal_raw, dtype=np.float64)))
        strict_action = np.logical_and(legal, action_raw - common_guard < cutoff)
        adapter_action = np.logical_or(strict_action, incumbent_action_mask[group_slice])
        local_cost, local_key, local_direction, local_valid = _best_negative_events_for_chunk(
            code_dev=code_dev,
            legal=legal,
            order_keys=event_order_keys[group_slice],
        )
        local_survivor = np.zeros(local_valid.shape, dtype=np.bool_)
        for local_index in np.ndindex(local_valid.shape):
            if not bool(local_valid[local_index]):
                continue
            direction = int(local_direction[local_index])
            local_survivor[local_index] = bool(adapter_action[(*local_index, direction)])
        best_event_cost[group_slice] = local_cost
        best_event_order_key[group_slice] = local_key
        best_event_direction[group_slice] = local_direction
        best_event_survivor[group_slice] = local_survivor
        strict_action_packer.add(strict_action)
        adapter_action_packer.add(adapter_action)

    prefix_event_keep = prefix_closed_event_keep_mask(
        best_dev_costs=best_event_cost,
        best_event_order_keys=best_event_order_key,
        best_event_directions=best_event_direction,
        event_survivor_mask=best_event_survivor,
    )
    prefix_event_count = int(np.count_nonzero(np.isfinite(best_event_cost)))
    prefix_keep_count = int(np.count_nonzero(prefix_event_keep))
    _validate_incumbent_best_event_prefix_contract(
        incumbent_state_mask=incumbent_state_mask,
        incumbent_action_mask=incumbent_action_mask,
        best_event_cost=best_event_cost,
        best_event_order_key=best_event_order_key,
        best_event_direction=best_event_direction,
        prefix_event_keep=prefix_event_keep,
    )
    prefix_hash = _prefix_closure_hash(
        best_event_cost,
        best_event_order_key,
        best_event_direction,
        best_event_survivor,
        prefix_event_keep,
    )
    return (
        strict_state_packer.finish(),
        strict_action_packer.finish(),
        adapter_state_packer.finish(),
        adapter_action_packer.finish(),
        pack_bool_mask(best_event_survivor),
        pack_bool_mask(prefix_event_keep),
        state_summary,
        _finish_forced_summary(
            minimum=action_minimum,
            maximum=action_maximum,
            digest=action_digest,
            guard=common_guard,
        ),
        prefix_event_count,
        prefix_keep_count,
        prefix_event_count - prefix_keep_count,
        prefix_hash,
    )


def _mask_payload_bytes(*masks: CompactMask) -> int:
    return sum(len(mask.packed_hex) // 2 for mask in masks)


def _decision_hash(certificate: FactorizedAnytimeScreeningCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("decision_hash")
    payload.pop("certificate_hash")
    return _sha256_json(payload)


def _certificate_hash(certificate: FactorizedAnytimeScreeningCertificate) -> str:
    payload = dataclasses.asdict(dataclasses.replace(certificate, certificate_hash=""))
    return _sha256_json(payload)


def _source_tensor_bytes(problem: _FactorizedProblem) -> int:
    arrays = (
        problem.scale_dev,
        problem.scale_audit,
        problem.dev_diag,
        problem.dev_target,
        problem.dev_cross,
        problem.audit_diag,
        problem.audit_target,
        problem.audit_cross,
        problem.dev_state_residual,
        problem.audit_state_residual,
        problem.legal_minus,
        problem.legal_plus,
    )
    return int(sum(array.nbytes for array in arrays))


def _explicit_action_bytes(problem: _FactorizedProblem) -> int:
    group_count, coordinate_count, direction_count = _problem_shape(problem)
    dtype_bytes = int(np.dtype(problem.dev_diag.dtype).itemsize + np.dtype(problem.audit_diag.dtype).itemsize)
    return group_count * 2 * coordinate_count * direction_count * dtype_bytes


def solve_factorized_anytime_screening(
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    dev_diag: Any,
    dev_target: Any,
    dev_cross: Any,
    audit_diag: Any,
    audit_target: Any,
    audit_cross: Any,
    dev_state_residual: Any,
    audit_state_residual: Any,
    legal_minus: Any,
    legal_plus: Any,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    incumbent_dev_cost: float,
    incumbent_audit_cost: float,
    incumbent_state_mask: Any | None = None,
    incumbent_action_mask: Any | None = None,
    event_order_keys: Any | None = None,
    incumbent_selection_hash: str | None = None,
    incumbent_projected_step_hash: str | None = None,
    audit_tolerance: float = _EPS,
    improvement_epsilon: float = _EPS,
    subgradient_steps: int = _DEFAULT_SUBGRADIENT_STEPS,
    max_dual_evaluations: int | None = None,
    chunk_group_size: int = _DEFAULT_CHUNK_GROUP_SIZE,
) -> FactorizedAnytimeScreeningCertificate:
    code_budget = _validate_nonnegative_int(code_budget, "code_budget")
    scale_budget = _validate_nonnegative_int(scale_budget, "scale_budget")
    audit_threshold = _require_finite(float(audit_threshold), "audit_threshold")
    incumbent_dev_cost = _require_finite(float(incumbent_dev_cost), "incumbent_dev_cost")
    incumbent_audit_cost = _require_finite(float(incumbent_audit_cost), "incumbent_audit_cost")
    audit_tolerance = _validate_nonnegative_float(audit_tolerance, "audit_tolerance")
    improvement_epsilon = _validate_nonnegative_float(improvement_epsilon, "improvement_epsilon")
    chunk_group_size = _validate_positive_int(chunk_group_size, "chunk_group_size")
    if max_dual_evaluations is None:
        max_dual_evaluations = _WARM_START_COUNT * (subgradient_steps + 1)
    max_dual_evaluations = _validate_positive_int(max_dual_evaluations, "max_dual_evaluations")
    if max_dual_evaluations > _MAX_DUAL_EVALUATIONS:
        raise ValueError("max_dual_evaluations exceeds the v3 bounded-search limit")
    if max_dual_evaluations % _WARM_START_COUNT != 0:
        raise ValueError("max_dual_evaluations must be divisible by the fixed warm-start count")
    subgradient_steps = (max_dual_evaluations // _WARM_START_COUNT) - 1
    if incumbent_audit_cost > audit_threshold + audit_tolerance:
        raise ValueError("incumbent_audit_cost must satisfy the audit threshold")
    problem = _validate_problem(
        scale_dev_costs=scale_dev_costs,
        scale_audit_costs=scale_audit_costs,
        dev_diag=dev_diag,
        dev_target=dev_target,
        dev_cross=dev_cross,
        audit_diag=audit_diag,
        audit_target=audit_target,
        audit_cross=audit_cross,
        dev_state_residual=dev_state_residual,
        audit_state_residual=audit_state_residual,
        legal_minus=legal_minus,
        legal_plus=legal_plus,
    )
    group_count, coordinate_count, direction_count = _problem_shape(problem)
    action_shape = (group_count, 2, coordinate_count, direction_count)
    event_shape = (group_count, 2, coordinate_count)
    event_order_key_array = (
        _validate_event_order_keys(_default_event_order_keys(group_count, coordinate_count), shape=event_shape)
        if event_order_keys is None
        else _validate_event_order_keys(event_order_keys, shape=event_shape)
    )
    event_order_hash = _event_order_key_hash(event_order_key_array)
    incumbent_state = (
        _default_incumbent_state_mask(problem)
        if incumbent_state_mask is None
        else _validate_optional_mask(incumbent_state_mask, name="incumbent_state_mask", shape=problem.scale_dev.shape)
    )
    incumbent_action = (
        _default_incumbent_action_mask(problem)
        if incumbent_action_mask is None
        else _validate_optional_mask(incumbent_action_mask, name="incumbent_action_mask", shape=action_shape)
    )
    if _incumbent_action_has_illegal_selection(problem, incumbent_action, chunk_group_size=chunk_group_size):
        raise ValueError("incumbent_action_mask cannot select illegal actions")
    _validate_incumbent_support(
        incumbent_state,
        incumbent_action,
        code_budget=code_budget,
        scale_budget=scale_budget,
    )
    if incumbent_selection_hash is None or incumbent_projected_step_hash is None:
        raise ValueError("incumbent_selection_hash and incumbent_projected_step_hash must be provided")
    incumbent_selection_hash = _validate_hash_text(incumbent_selection_hash, "incumbent_selection_hash")
    incumbent_projected_step_hash = _validate_hash_text(
        incumbent_projected_step_hash,
        "incumbent_projected_step_hash",
    )

    best, summary, dual_evaluation_count = _projected_subgradient_search(
        problem,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        step_count=subgradient_steps,
        chunk_group_size=chunk_group_size,
    )
    certified_skip = best.certified_lower_bound >= incumbent_dev_cost - improvement_epsilon
    (
        strict_state_mask,
        strict_action_mask,
        adapter_state_mask,
        adapter_action_mask,
        prefix_event_survivor_mask,
        prefix_event_keep_mask,
        state_summary,
        action_summary,
        prefix_event_count,
        prefix_event_keep_count,
        prefix_screened_event_count,
        prefix_closure_hash,
    ) = _screen_forced_items_streaming(
        problem,
        best=best,
        summary=summary,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        incumbent_dev_cost=incumbent_dev_cost,
        improvement_epsilon=improvement_epsilon,
        dual_evaluation_count=dual_evaluation_count,
        incumbent_state_mask=incumbent_state,
        incumbent_action_mask=incumbent_action,
        event_order_keys=event_order_key_array,
        chunk_group_size=chunk_group_size,
    )
    incumbent_state_support = pack_bool_mask(incumbent_state)
    incumbent_action_support = pack_bool_mask(incumbent_action)
    dense_action_cell_count = group_count * 2 * coordinate_count * direction_count
    legal_forced_action_count = int(2 * (np.count_nonzero(problem.legal_minus) + np.count_nonzero(problem.legal_plus)))
    problem_digest = _problem_digest(problem)
    mask_payload_bytes = _mask_payload_bytes(
        strict_state_mask,
        strict_action_mask,
        incumbent_state_support,
        incumbent_action_support,
        adapter_state_mask,
        adapter_action_mask,
        prefix_event_survivor_mask,
        prefix_event_keep_mask,
    )
    source_tensor_bytes = _source_tensor_bytes(problem)
    source_reused_bytes = source_tensor_bytes
    event_identity_payload_bytes = int(event_order_key_array.nbytes + prefix_event_count * np.dtype(np.int8).itemsize)
    avoided_explicit_action_bytes = _explicit_action_bytes(problem)
    adapter_screened_state_count = group_count * 2 - adapter_state_mask.true_count
    adapter_screened_action_count = legal_forced_action_count - adapter_action_mask.true_count
    auxiliary_mask_bytes = mask_payload_bytes
    auxiliary_persistent_bytes = event_identity_payload_bytes + auxiliary_mask_bytes
    net_tensor_bytes_saved = avoided_explicit_action_bytes - source_tensor_bytes - auxiliary_persistent_bytes
    net_new_bytes_saved = avoided_explicit_action_bytes - auxiliary_persistent_bytes
    has_certified_reduction = prefix_screened_event_count > 0
    if certified_skip:
        decision: Decision = "certified_skip"
        reason = "factorized_lagrange_lower_bound_excludes_strict_incumbent_improvement"
    elif has_certified_reduction:
        decision = "certified_reduce"
        reason = "safe_factorized_forced_or_prefix_certificate_reduces_v17_search_space"
    else:
        decision = "no_claim_fallback"
        reason = "bounded_factorized_screening_makes_no_safe_reduction_claim"
    warm_start_span_pass_count = 1
    dual_bound_pass_count = dual_evaluation_count
    forced_pass_count = 1
    hash_input_pass_count = 1
    prefix_closure_pass_count = 1
    total_input_pass_count = (
        warm_start_span_pass_count
        + dual_bound_pass_count
        + forced_pass_count
        + hash_input_pass_count
        + prefix_closure_pass_count
    )
    unsigned = FactorizedAnytimeScreeningCertificate(
        version=VERSION,
        problem_hash=_problem_hash_from_digest(
            problem_digest,
            event_order_key_hash=event_order_hash,
            code_budget=code_budget,
            scale_budget=scale_budget,
            audit_threshold=audit_threshold,
            chunk_group_size=chunk_group_size,
        ),
        tensor_profile_hash=_tensor_profile_hash_from_digest(problem_digest, event_order_key_hash=event_order_hash),
        event_order_key_hash=event_order_hash,
        chunk_group_size=chunk_group_size,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        audit_tolerance=audit_tolerance,
        improvement_epsilon=improvement_epsilon,
        decision=decision,
        reason=reason,
        incumbent_dev_cost=incumbent_dev_cost,
        incumbent_audit_cost=incumbent_audit_cost,
        incumbent_selection_hash=incumbent_selection_hash,
        incumbent_projected_step_hash=incumbent_projected_step_hash,
        multipliers=(best.lambda_code, best.mu_scale, best.nu_audit),
        best_dual=best,
        max_dual_evaluations=max_dual_evaluations,
        dual_evaluation_count=dual_evaluation_count,
        dense_action_cell_count=dense_action_cell_count,
        legal_forced_action_count=legal_forced_action_count,
        source_reused_bytes=source_reused_bytes,
        source_tensor_bytes=source_tensor_bytes,
        event_identity_payload_bytes=event_identity_payload_bytes,
        auxiliary_mask_bytes=auxiliary_mask_bytes,
        auxiliary_persistent_bytes=auxiliary_persistent_bytes,
        avoided_explicit_action_bytes=avoided_explicit_action_bytes,
        net_tensor_bytes_saved=net_tensor_bytes_saved,
        net_new_bytes_saved=net_new_bytes_saved,
        dual_cell_visits=dual_evaluation_count * dense_action_cell_count,
        forced_cell_visits=dense_action_cell_count,
        hash_input_bytes_streamed=_hash_input_bytes_from_digest(problem_digest),
        input_copy_bytes=problem.input_copy_bytes,
        mask_payload_bytes=mask_payload_bytes,
        global_full_scan_count=total_input_pass_count,
        warm_start_span_pass_count=warm_start_span_pass_count,
        dual_bound_pass_count=dual_bound_pass_count,
        forced_pass_count=forced_pass_count,
        hash_input_pass_count=hash_input_pass_count,
        prefix_closure_pass_count=prefix_closure_pass_count,
        total_input_pass_count=total_input_pass_count,
        group_count=group_count,
        coordinate_count=coordinate_count,
        direction_count=direction_count,
        strict_state_survivor_mask=strict_state_mask,
        strict_action_survivor_mask=strict_action_mask,
        incumbent_state_support_mask=incumbent_state_support,
        incumbent_action_support_mask=incumbent_action_support,
        adapter_state_keep_mask=adapter_state_mask,
        adapter_action_keep_mask=adapter_action_mask,
        prefix_event_survivor_mask=prefix_event_survivor_mask,
        prefix_event_keep_mask=prefix_event_keep_mask,
        incumbent_state_support_count=incumbent_state_support.true_count,
        incumbent_action_support_count=incumbent_action_support.true_count,
        state_forced_bound_summary=state_summary,
        action_forced_bound_summary=action_summary,
        strict_screened_state_count=group_count * 2 - strict_state_mask.true_count,
        strict_screened_action_count=legal_forced_action_count - strict_action_mask.true_count,
        adapter_screened_state_count=adapter_screened_state_count,
        adapter_screened_action_count=adapter_screened_action_count,
        prefix_event_count=prefix_event_count,
        prefix_event_keep_count=prefix_event_keep_count,
        prefix_screened_event_count=prefix_screened_event_count,
        prefix_closure_hash=prefix_closure_hash,
        theorem_contract={
            "scope": "factorized arrowhead tensors before explicit [G,2,C,2] dev/audit cost materialization",
            "action_formula": "q^F(s)=0.5*d+s*(-d*t+c*r_gk), with direction index 0=minus(s=-1), 1=plus(s=+1)",
            "source_tensor_bytes": "bytes of factorized scale/diag/target/cross/dev-residual/audit-residual/legal tensors that are actually stored",
            "avoided_explicit_action_bytes": "raw dev+audit [G,2,C,2] action tensor bytes completely avoided by the formal solver",
            "net_tensor_bytes_saved": "avoided_explicit_action_bytes minus source_tensor_bytes and auxiliary_persistent_bytes; includes reused-source bytes for audit visibility",
            "net_new_bytes_saved": "avoided_explicit_action_bytes minus only the new auxiliary persistent payload introduced by V20",
            "source_reused_bytes": "bytes of V17-source factorized statistics read by V20, reported separately from new auxiliary payload",
            "auxiliary_persistent_bytes": "event-order identity payload plus packed masks persisted in the certificate",
            "event_order_keys": "default compact int64 key is the globally unique V17 event-id order rank/code index for each [G,2,C] best event; direction is stored separately",
            "dtype_policy": "float32/float64 input dtype is preserved; each group chunk is promoted to float64 only while computing",
            "screening": "safe Lagrangian forced-state/action bounds; no screened item is removed unless its certified forced bound misses the strict-improvement cutoff",
            "no_claim_semantics": "no_claim_fallback means bounded screening made no safe reduction claim; certified_reduce only claims certified search-space reduction",
            "pass_accounting": "one logical source scan is charged for warm-start span, each dual bound, forced screening, input hashing, and prefix closure",
            "adapter_keep": "adapter masks equal strict survivor masks union incumbent support masks",
            "prefix_closure": "prefix closure is applied independently per [group,state] lane using (dev_cost,event_order_key,coordinate,direction)",
        },
        decision_hash="",
        certificate_hash="",
    )
    decided = dataclasses.replace(unsigned, decision_hash=_decision_hash(unsigned))
    return dataclasses.replace(decided, certificate_hash=_certificate_hash(decided))


def prefix_closed_event_keep_mask(
    *,
    best_dev_costs: Any,
    best_event_order_keys: Any,
    best_event_directions: Any,
    event_survivor_mask: Any,
) -> npt.NDArray[np.bool_]:
    costs = np.asarray(best_dev_costs, dtype=np.float64)
    keys = np.asarray(best_event_order_keys, dtype=np.int64)
    directions = np.asarray(best_event_directions, dtype=np.int8)
    survivors = np.asarray(event_survivor_mask, dtype=np.bool_)
    if costs.shape != keys.shape or costs.shape != directions.shape or costs.shape != survivors.shape:
        raise ValueError(
            "best_dev_costs, best_event_order_keys, best_event_directions, and event_survivor_mask must share shape"
        )
    if costs.ndim != 3 or costs.shape[1] != 2:
        raise ValueError("prefix event arrays must have shape [G, 2, C]")
    keep = np.zeros_like(survivors, dtype=np.bool_)
    group_count, state_count, coordinate_count = costs.shape
    for group_index in range(group_count):
        for state_index in range(state_count):
            ordered: list[tuple[float, int, int, int]] = []
            for coordinate_index in range(coordinate_count):
                index = (group_index, state_index, coordinate_index)
                cost = float(costs[index])
                if not math.isfinite(cost):
                    continue
                ordered.append((cost, int(keys[index]), coordinate_index, int(directions[index])))
            ordered.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            for _, _, coordinate_index, _ in ordered:
                index = (group_index, state_index, coordinate_index)
                if not bool(survivors[index]):
                    break
                keep[index] = True
    return np.ascontiguousarray(keep)


def _dual_point_from_mapping(payload: Mapping[str, Any]) -> FactorizedDualPoint:
    return FactorizedDualPoint(
        lambda_code=float(payload["lambda_code"]),
        mu_scale=float(payload["mu_scale"]),
        nu_audit=float(payload["nu_audit"]),
        raw_lower_bound=float(payload["raw_lower_bound"]),
        conservative_guard=float(payload["conservative_guard"]),
        certified_lower_bound=float(payload["certified_lower_bound"]),
        active_code_count=int(payload["active_code_count"]),
        active_scale_count=int(payload["active_scale_count"]),
        active_audit_cost=float(payload["active_audit_cost"]),
        active_dev_cost=float(payload["active_dev_cost"]),
        active_state_hash=str(payload["active_state_hash"]),
        active_direction_hash=str(payload["active_direction_hash"]),
    )


def _forced_summary_from_mapping(payload: Mapping[str, Any]) -> ForcedBoundSummary:
    return ForcedBoundSummary(
        minimum_certified_lower_bound=float(payload["minimum_certified_lower_bound"]),
        maximum_certified_lower_bound=float(payload["maximum_certified_lower_bound"]),
        certified_lower_bound_hash=str(payload["certified_lower_bound_hash"]),
        common_guard=float(payload["common_guard"]),
    )


def certificate_from_mapping(payload: Mapping[str, Any]) -> FactorizedAnytimeScreeningCertificate:
    decision = str(payload["decision"])
    if decision not in {"certified_skip", "certified_reduce", "no_claim_fallback"}:
        raise ValueError(f"unsupported decision: {decision}")
    observed = FactorizedAnytimeScreeningCertificate(
        version=str(payload["version"]),
        problem_hash=str(payload["problem_hash"]),
        tensor_profile_hash=str(payload["tensor_profile_hash"]),
        event_order_key_hash=str(payload["event_order_key_hash"]),
        chunk_group_size=int(payload["chunk_group_size"]),
        code_budget=int(payload["code_budget"]),
        scale_budget=int(payload["scale_budget"]),
        audit_threshold=float(payload["audit_threshold"]),
        audit_tolerance=float(payload["audit_tolerance"]),
        improvement_epsilon=float(payload["improvement_epsilon"]),
        decision=cast(Decision, decision),
        reason=str(payload["reason"]),
        incumbent_dev_cost=float(payload["incumbent_dev_cost"]),
        incumbent_audit_cost=float(payload["incumbent_audit_cost"]),
        incumbent_selection_hash=str(payload["incumbent_selection_hash"]),
        incumbent_projected_step_hash=str(payload["incumbent_projected_step_hash"]),
        multipliers=tuple(float(x) for x in payload["multipliers"]),  # type: ignore[arg-type]
        best_dual=_dual_point_from_mapping(cast(Mapping[str, Any], payload["best_dual"])),
        max_dual_evaluations=int(payload["max_dual_evaluations"]),
        dual_evaluation_count=int(payload["dual_evaluation_count"]),
        dense_action_cell_count=int(payload["dense_action_cell_count"]),
        legal_forced_action_count=int(payload["legal_forced_action_count"]),
        source_reused_bytes=int(payload["source_reused_bytes"]),
        source_tensor_bytes=int(payload["source_tensor_bytes"]),
        event_identity_payload_bytes=int(payload["event_identity_payload_bytes"]),
        auxiliary_mask_bytes=int(payload["auxiliary_mask_bytes"]),
        auxiliary_persistent_bytes=int(payload["auxiliary_persistent_bytes"]),
        avoided_explicit_action_bytes=int(payload["avoided_explicit_action_bytes"]),
        net_tensor_bytes_saved=int(payload["net_tensor_bytes_saved"]),
        net_new_bytes_saved=int(payload["net_new_bytes_saved"]),
        dual_cell_visits=int(payload["dual_cell_visits"]),
        forced_cell_visits=int(payload["forced_cell_visits"]),
        hash_input_bytes_streamed=int(payload["hash_input_bytes_streamed"]),
        input_copy_bytes=int(payload["input_copy_bytes"]),
        mask_payload_bytes=int(payload["mask_payload_bytes"]),
        global_full_scan_count=int(payload["global_full_scan_count"]),
        warm_start_span_pass_count=int(payload["warm_start_span_pass_count"]),
        dual_bound_pass_count=int(payload["dual_bound_pass_count"]),
        forced_pass_count=int(payload["forced_pass_count"]),
        hash_input_pass_count=int(payload["hash_input_pass_count"]),
        prefix_closure_pass_count=int(payload["prefix_closure_pass_count"]),
        total_input_pass_count=int(payload["total_input_pass_count"]),
        group_count=int(payload["group_count"]),
        coordinate_count=int(payload["coordinate_count"]),
        direction_count=int(payload["direction_count"]),
        strict_state_survivor_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["strict_state_survivor_mask"])),
        strict_action_survivor_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["strict_action_survivor_mask"])),
        incumbent_state_support_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["incumbent_state_support_mask"])),
        incumbent_action_support_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["incumbent_action_support_mask"])),
        adapter_state_keep_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["adapter_state_keep_mask"])),
        adapter_action_keep_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["adapter_action_keep_mask"])),
        prefix_event_survivor_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["prefix_event_survivor_mask"])),
        prefix_event_keep_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["prefix_event_keep_mask"])),
        incumbent_state_support_count=int(payload["incumbent_state_support_count"]),
        incumbent_action_support_count=int(payload["incumbent_action_support_count"]),
        state_forced_bound_summary=_forced_summary_from_mapping(cast(Mapping[str, Any], payload["state_forced_bound_summary"])),
        action_forced_bound_summary=_forced_summary_from_mapping(cast(Mapping[str, Any], payload["action_forced_bound_summary"])),
        strict_screened_state_count=int(payload["strict_screened_state_count"]),
        strict_screened_action_count=int(payload["strict_screened_action_count"]),
        adapter_screened_state_count=int(payload["adapter_screened_state_count"]),
        adapter_screened_action_count=int(payload["adapter_screened_action_count"]),
        prefix_event_count=int(payload["prefix_event_count"]),
        prefix_event_keep_count=int(payload["prefix_event_keep_count"]),
        prefix_screened_event_count=int(payload["prefix_screened_event_count"]),
        prefix_closure_hash=str(payload["prefix_closure_hash"]),
        theorem_contract=dict(payload["theorem_contract"]),
        decision_hash=str(payload["decision_hash"]),
        certificate_hash=str(payload["certificate_hash"]),
    )
    if observed.version != VERSION:
        raise ValueError(f"unsupported certificate version: {observed.version}")
    if observed.direction_count != 2:
        raise ValueError("direction_count must remain fixed to minus=0/plus=1")
    if observed.dual_evaluation_count < _WARM_START_COUNT or observed.dual_evaluation_count % _WARM_START_COUNT != 0:
        raise ValueError("dual_evaluation_count is inconsistent with the fixed warm-start schedule")
    if observed.max_dual_evaluations > _MAX_DUAL_EVALUATIONS or observed.dual_evaluation_count > observed.max_dual_evaluations:
        raise ValueError("dual_evaluation_count exceeds the bounded-search budget")
    for compact in (
        observed.strict_state_survivor_mask,
        observed.strict_action_survivor_mask,
        observed.incumbent_state_support_mask,
        observed.incumbent_action_support_mask,
        observed.adapter_state_keep_mask,
        observed.adapter_action_keep_mask,
        observed.prefix_event_survivor_mask,
        observed.prefix_event_keep_mask,
    ):
        unpack_bool_mask(compact)
    expected_total = (
        observed.warm_start_span_pass_count
        + observed.dual_bound_pass_count
        + observed.forced_pass_count
        + observed.hash_input_pass_count
        + observed.prefix_closure_pass_count
    )
    if observed.total_input_pass_count != expected_total:
        raise ValueError("total_input_pass_count mismatch")
    if observed.dual_bound_pass_count != observed.dual_evaluation_count:
        raise ValueError("dual_bound_pass_count must equal dual_evaluation_count")
    if observed.global_full_scan_count != observed.total_input_pass_count:
        raise ValueError("global_full_scan_count must equal total_input_pass_count")
    if observed.source_reused_bytes != observed.source_tensor_bytes:
        raise ValueError("source_reused_bytes accounting mismatch")
    if observed.auxiliary_mask_bytes != observed.mask_payload_bytes:
        raise ValueError("auxiliary_mask_bytes accounting mismatch")
    if observed.auxiliary_persistent_bytes != observed.event_identity_payload_bytes + observed.auxiliary_mask_bytes:
        raise ValueError("auxiliary_persistent_bytes accounting mismatch")
    if observed.net_new_bytes_saved != observed.avoided_explicit_action_bytes - observed.auxiliary_persistent_bytes:
        raise ValueError("net_new_bytes_saved accounting mismatch")
    if (
        observed.net_tensor_bytes_saved
        != observed.avoided_explicit_action_bytes - observed.source_tensor_bytes - observed.auxiliary_persistent_bytes
    ):
        raise ValueError("net_tensor_bytes_saved accounting mismatch")
    _validate_hash_text(observed.incumbent_selection_hash, "incumbent_selection_hash")
    _validate_hash_text(observed.incumbent_projected_step_hash, "incumbent_projected_step_hash")
    _validate_hash_text(observed.event_order_key_hash, "event_order_key_hash")
    if observed.decision == "certified_reduce" and observed.prefix_screened_event_count <= 0:
        raise ValueError("certified_reduce requires a prefix-screened V17 event")
    if observed.decision == "no_claim_fallback" and observed.prefix_screened_event_count > 0:
        raise ValueError("no_claim_fallback cannot hide a prefix-screened V17 event")
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    return observed


def validate_factorized_anytime_screening_certificate(
    certificate: FactorizedAnytimeScreeningCertificate | Mapping[str, Any],
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    dev_diag: Any,
    dev_target: Any,
    dev_cross: Any,
    audit_diag: Any,
    audit_target: Any,
    audit_cross: Any,
    dev_state_residual: Any,
    audit_state_residual: Any,
    legal_minus: Any,
    legal_plus: Any,
    event_order_keys: Any | None = None,
) -> FactorizedAnytimeScreeningCertificate:
    observed = certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    rebuilt = solve_factorized_anytime_screening(
        scale_dev_costs=scale_dev_costs,
        scale_audit_costs=scale_audit_costs,
        dev_diag=dev_diag,
        dev_target=dev_target,
        dev_cross=dev_cross,
        audit_diag=audit_diag,
        audit_target=audit_target,
        audit_cross=audit_cross,
        dev_state_residual=dev_state_residual,
        audit_state_residual=audit_state_residual,
        legal_minus=legal_minus,
        legal_plus=legal_plus,
        event_order_keys=event_order_keys,
        code_budget=observed.code_budget,
        scale_budget=observed.scale_budget,
        audit_threshold=observed.audit_threshold,
        incumbent_dev_cost=observed.incumbent_dev_cost,
        incumbent_audit_cost=observed.incumbent_audit_cost,
        incumbent_state_mask=unpack_bool_mask(observed.incumbent_state_support_mask),
        incumbent_action_mask=unpack_bool_mask(observed.incumbent_action_support_mask),
        incumbent_selection_hash=observed.incumbent_selection_hash,
        incumbent_projected_step_hash=observed.incumbent_projected_step_hash,
        audit_tolerance=observed.audit_tolerance,
        improvement_epsilon=observed.improvement_epsilon,
        max_dual_evaluations=observed.max_dual_evaluations,
        chunk_group_size=observed.chunk_group_size,
    )
    if observed != rebuilt:
        raise ValueError("factorized anytime screening certificate differs from independent rebuild")
    return observed
