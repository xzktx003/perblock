from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt


Decision = Literal["certified_skip", "survivor"]
VERSION = "pcqr_v19_raw_fold_safe_screening_v4"
_EPS = 1e-12
_DEFAULT_SUBGRADIENT_STEPS = 48
_WARM_START_COUNT = 8
_DEFAULT_CHUNK_GROUP_SIZE = 64
_NO_OP_DIRECTION = -1


@dataclass(frozen=True)
class _RawFoldProblem:
    scale_dev: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    scale_audit: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    code_dev: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    code_audit: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    legal: npt.NDArray[np.bool_]
    input_copy_bytes: int


@dataclass(frozen=True)
class CompactMask:
    shape: tuple[int, ...]
    bit_count: int
    true_count: int
    packed_hex: str
    mask_hash: str


@dataclass(frozen=True)
class RawDualPoint:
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
class RawForcedBoundSummary:
    minimum_certified_lower_bound: float
    maximum_certified_lower_bound: float
    certified_lower_bound_hash: str
    common_guard: float


@dataclass(frozen=True)
class RawFoldSafeScreeningCertificate:
    version: str
    problem_hash: str
    tensor_profile_hash: str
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
    multipliers: tuple[float, float, float]
    best_dual: RawDualPoint
    dual_evaluation_count: int
    dense_action_cell_count: int
    legal_forced_action_count: int
    dual_cell_visits: int
    forced_cell_visits: int
    hash_input_bytes_streamed: int
    input_copy_bytes: int
    mask_payload_bytes: int
    global_full_scan_count: int
    group_count: int
    coordinate_count: int
    direction_count: int
    strict_state_survivor_mask: CompactMask
    strict_action_survivor_mask: CompactMask
    incumbent_state_support_mask: CompactMask
    incumbent_action_support_mask: CompactMask
    adapter_state_keep_mask: CompactMask
    adapter_action_keep_mask: CompactMask
    incumbent_state_support_count: int
    incumbent_action_support_count: int
    state_forced_bound_summary: RawForcedBoundSummary
    action_forced_bound_summary: RawForcedBoundSummary
    strict_screened_state_count: int
    strict_screened_action_count: int
    adapter_screened_state_count: int
    adapter_screened_action_count: int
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
    code_dev_costs: Any,
    code_audit_costs: Any,
    legal_mask: Any,
) -> _RawFoldProblem:
    scale_dev, scale_dev_copy = _as_supported_float_array(scale_dev_costs, "scale_dev_costs", 2)
    scale_audit, scale_audit_copy = _as_supported_float_array(scale_audit_costs, "scale_audit_costs", 2)
    code_dev, code_dev_copy = _as_supported_float_array(code_dev_costs, "code_dev_costs", 4)
    code_audit, code_audit_copy = _as_supported_float_array(code_audit_costs, "code_audit_costs", 4)
    legal, legal_copy = _as_bool_array(legal_mask, "legal_mask", 4)
    if scale_dev.shape != scale_audit.shape:
        raise ValueError("scale_dev_costs and scale_audit_costs must have the same shape")
    if scale_dev.shape[1] != 2:
        raise ValueError("scale costs must have shape [G, 2]")
    if code_dev.shape != code_audit.shape or code_dev.shape != legal.shape:
        raise ValueError("code_dev_costs, code_audit_costs, and legal_mask must have the same shape")
    if code_dev.shape[:2] != scale_dev.shape:
        raise ValueError("code cost tensors must have leading shape [G, 2]")
    return _RawFoldProblem(
        scale_dev=scale_dev,
        scale_audit=scale_audit,
        code_dev=code_dev,
        code_audit=code_audit,
        legal=legal,
        input_copy_bytes=scale_dev_copy + scale_audit_copy + code_dev_copy + code_audit_copy + legal_copy,
    )


def _memory_bytes(array: np.ndarray) -> memoryview:
    return memoryview(cast(Any, array)).cast("B")


def _array_digest(array: np.ndarray) -> Mapping[str, Any]:
    contiguous = np.ascontiguousarray(array)
    metadata = {"shape": tuple(int(x) for x in contiguous.shape), "dtype": str(contiguous.dtype)}
    digest = hashlib.sha256()
    digest.update(_normal_json(metadata).encode("utf-8"))
    digest.update(_memory_bytes(contiguous))
    return {**metadata, "sha256": digest.hexdigest(), "nbytes": int(contiguous.nbytes)}


def _problem_digest(problem: _RawFoldProblem) -> Mapping[str, Any]:
    return {
        "scale_dev": _array_digest(problem.scale_dev),
        "scale_audit": _array_digest(problem.scale_audit),
        "code_dev": _array_digest(problem.code_dev),
        "code_audit": _array_digest(problem.code_audit),
        "legal": _array_digest(problem.legal),
    }


def _hash_input_bytes_from_digest(digest: Mapping[str, Any]) -> int:
    return int(sum(int(cast(Mapping[str, Any], value)["nbytes"]) for value in digest.values()))


def _problem_hash_from_digest(
    digest: Mapping[str, Any],
    *,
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
            "tensors": digest,
        }
    )


def _problem_shape(problem: _RawFoldProblem) -> tuple[int, int, int]:
    return int(problem.code_dev.shape[0]), int(problem.code_dev.shape[2]), int(problem.code_dev.shape[3])


def _group_slices(group_count: int, chunk_group_size: int) -> Iterable[slice]:
    for start in range(0, group_count, chunk_group_size):
        yield slice(start, min(group_count, start + chunk_group_size))


def problem_hash(
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    code_dev_costs: Any,
    code_audit_costs: Any,
    legal_mask: Any,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    chunk_group_size: int = _DEFAULT_CHUNK_GROUP_SIZE,
) -> str:
    code_budget = _validate_nonnegative_int(code_budget, "code_budget")
    scale_budget = _validate_nonnegative_int(scale_budget, "scale_budget")
    audit_threshold = _require_finite(float(audit_threshold), "audit_threshold")
    chunk_group_size = _validate_positive_int(chunk_group_size, "chunk_group_size")
    problem = _validate_problem(
        scale_dev_costs=scale_dev_costs,
        scale_audit_costs=scale_audit_costs,
        code_dev_costs=code_dev_costs,
        code_audit_costs=code_audit_costs,
        legal_mask=legal_mask,
    )
    return _problem_hash_from_digest(
        _problem_digest(problem),
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        chunk_group_size=chunk_group_size,
    )


def _tensor_profile_hash_from_digest(digest: Mapping[str, Any]) -> str:
    return _sha256_json(digest)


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


def _value_span_streaming(problem: _RawFoldProblem, *, chunk_group_size: int) -> float:
    minimum = math.inf
    maximum = -math.inf
    for array in (problem.scale_dev, problem.scale_audit):
        values64 = array.astype(np.float64, copy=False)
        minimum = min(minimum, float(values64.min()))
        maximum = max(maximum, float(values64.max()))
    group_count, _, _ = _problem_shape(problem)
    for group_slice in _group_slices(group_count, chunk_group_size):
        legal = problem.legal[group_slice]
        if np.any(legal):
            for array in (problem.code_dev[group_slice], problem.code_audit[group_slice]):
                values64 = array.astype(np.float64, copy=False)
                selected = values64[legal]
                minimum = min(minimum, float(selected.min()))
                maximum = max(maximum, float(selected.max()))
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        return 1.0
    return float(max(1.0, maximum - minimum))


def _warm_start_multipliers(problem: _RawFoldProblem, *, chunk_group_size: int) -> tuple[tuple[float, float, float], ...]:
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
    problem: _RawFoldProblem,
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
        code_dev = problem.code_dev[group_slice].astype(np.float64, copy=False)
        code_audit = problem.code_audit[group_slice].astype(np.float64, copy=False)
        legal = problem.legal[group_slice]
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
        operation_count=max(1, int(problem.code_dev.size + problem.scale_dev.size)),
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


def _dual_from_summary(summary: _DualSummary, *, lambda_code: float, mu_scale: float, nu_audit: float) -> RawDualPoint:
    return RawDualPoint(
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


def _dual_key(point: RawDualPoint) -> tuple[float, float, float, str, str]:
    return (
        -point.certified_lower_bound,
        point.raw_lower_bound,
        point.conservative_guard,
        point.active_state_hash,
        point.active_direction_hash,
    )


def _projected_subgradient_search(
    problem: _RawFoldProblem,
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    step_count: int,
    chunk_group_size: int,
) -> tuple[RawDualPoint, _DualSummary, int]:
    if isinstance(step_count, bool) or not isinstance(step_count, int):
        raise TypeError("subgradient_steps must be an integer")
    if step_count < 0:
        raise ValueError("subgradient_steps must be non-negative")
    evaluation_count = 0
    best_point: RawDualPoint | None = None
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


def _default_incumbent_state_mask(problem: _RawFoldProblem) -> npt.NDArray[np.bool_]:
    state_mask = np.zeros(problem.scale_dev.shape, dtype=np.bool_)
    state_mask[:, 0] = True
    return np.ascontiguousarray(state_mask)


def _default_incumbent_action_mask(problem: _RawFoldProblem) -> npt.NDArray[np.bool_]:
    return np.zeros(problem.code_dev.shape, dtype=np.bool_)


def _validate_optional_mask(values: Any, *, name: str, shape: tuple[int, ...]) -> npt.NDArray[np.bool_]:
    mask = np.ascontiguousarray(values, dtype=np.bool_)
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return mask


def _finish_forced_summary(
    *,
    minimum: float,
    maximum: float,
    digest: hashlib._Hash,
    guard: float,
) -> RawForcedBoundSummary:
    if not math.isfinite(minimum):
        minimum = math.inf
        maximum = math.inf
    digest.update(repr(float(guard)).encode("utf-8"))
    return RawForcedBoundSummary(
        minimum_certified_lower_bound=float(minimum - guard) if math.isfinite(minimum) else math.inf,
        maximum_certified_lower_bound=float(maximum - guard) if math.isfinite(maximum) else math.inf,
        certified_lower_bound_hash=digest.hexdigest(),
        common_guard=guard,
    )


def _screen_forced_items_streaming(
    problem: _RawFoldProblem,
    *,
    best: RawDualPoint,
    summary: _DualSummary,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    incumbent_dev_cost: float,
    improvement_epsilon: float,
    dual_evaluation_count: int,
    incumbent_state_mask: npt.NDArray[np.bool_],
    incumbent_action_mask: npt.NDArray[np.bool_],
    chunk_group_size: int,
) -> tuple[CompactMask, CompactMask, CompactMask, CompactMask, RawForcedBoundSummary, RawForcedBoundSummary]:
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
        operation_count=max(1, int(problem.code_dev.size + problem.scale_dev.size + dense_action_count)),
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
    strict_action_packer = _PackBitsStream(tuple(int(x) for x in problem.code_dev.shape))
    adapter_action_packer = _PackBitsStream(tuple(int(x) for x in problem.code_dev.shape))
    strict_state_packer.add(strict_state)
    adapter_state_packer.add(adapter_state)

    action_digest = hashlib.sha256()
    action_minimum = math.inf
    action_maximum = -math.inf
    for group_slice in _group_slices(group_count, chunk_group_size):
        code_dev = problem.code_dev[group_slice].astype(np.float64, copy=False)
        code_audit = problem.code_audit[group_slice].astype(np.float64, copy=False)
        legal = problem.legal[group_slice]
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
        strict_action_packer.add(strict_action)
        adapter_action_packer.add(adapter_action)

    return (
        strict_state_packer.finish(),
        strict_action_packer.finish(),
        adapter_state_packer.finish(),
        adapter_action_packer.finish(),
        state_summary,
        _finish_forced_summary(
            minimum=action_minimum,
            maximum=action_maximum,
            digest=action_digest,
            guard=common_guard,
        ),
    )


def _mask_payload_bytes(*masks: CompactMask) -> int:
    return sum(len(mask.packed_hex) // 2 for mask in masks)


def _decision_hash(certificate: RawFoldSafeScreeningCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("decision_hash")
    payload.pop("certificate_hash")
    return _sha256_json(payload)


def _certificate_hash(certificate: RawFoldSafeScreeningCertificate) -> str:
    payload = dataclasses.asdict(dataclasses.replace(certificate, certificate_hash=""))
    return _sha256_json(payload)


def solve_raw_fold_safe_screening(
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    code_dev_costs: Any,
    code_audit_costs: Any,
    legal_mask: Any,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    incumbent_dev_cost: float,
    incumbent_audit_cost: float,
    incumbent_state_mask: Any | None = None,
    incumbent_action_mask: Any | None = None,
    audit_tolerance: float = _EPS,
    improvement_epsilon: float = _EPS,
    subgradient_steps: int = _DEFAULT_SUBGRADIENT_STEPS,
    chunk_group_size: int = _DEFAULT_CHUNK_GROUP_SIZE,
) -> RawFoldSafeScreeningCertificate:
    code_budget = _validate_nonnegative_int(code_budget, "code_budget")
    scale_budget = _validate_nonnegative_int(scale_budget, "scale_budget")
    audit_threshold = _require_finite(float(audit_threshold), "audit_threshold")
    incumbent_dev_cost = _require_finite(float(incumbent_dev_cost), "incumbent_dev_cost")
    incumbent_audit_cost = _require_finite(float(incumbent_audit_cost), "incumbent_audit_cost")
    audit_tolerance = _validate_nonnegative_float(audit_tolerance, "audit_tolerance")
    improvement_epsilon = _validate_nonnegative_float(improvement_epsilon, "improvement_epsilon")
    chunk_group_size = _validate_positive_int(chunk_group_size, "chunk_group_size")
    if incumbent_audit_cost > audit_threshold + audit_tolerance:
        raise ValueError("incumbent_audit_cost must satisfy the audit threshold")
    problem = _validate_problem(
        scale_dev_costs=scale_dev_costs,
        scale_audit_costs=scale_audit_costs,
        code_dev_costs=code_dev_costs,
        code_audit_costs=code_audit_costs,
        legal_mask=legal_mask,
    )
    incumbent_state = (
        _default_incumbent_state_mask(problem)
        if incumbent_state_mask is None
        else _validate_optional_mask(incumbent_state_mask, name="incumbent_state_mask", shape=problem.scale_dev.shape)
    )
    incumbent_action = (
        _default_incumbent_action_mask(problem)
        if incumbent_action_mask is None
        else _validate_optional_mask(incumbent_action_mask, name="incumbent_action_mask", shape=problem.code_dev.shape)
    )
    if np.any(np.logical_and(incumbent_action, np.logical_not(problem.legal))):
        raise ValueError("incumbent_action_mask cannot select illegal actions")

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
        state_summary,
        action_summary,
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
        chunk_group_size=chunk_group_size,
    )
    incumbent_state_support = pack_bool_mask(incumbent_state)
    incumbent_action_support = pack_bool_mask(incumbent_action)
    group_count, coordinate_count, direction_count = _problem_shape(problem)
    dense_action_cell_count = int(problem.code_dev.size)
    legal_forced_action_count = int(np.count_nonzero(problem.legal))
    problem_digest = _problem_digest(problem)
    mask_payload_bytes = _mask_payload_bytes(
        strict_state_mask,
        strict_action_mask,
        incumbent_state_support,
        incumbent_action_support,
        adapter_state_mask,
        adapter_action_mask,
    )
    unsigned = RawFoldSafeScreeningCertificate(
        version=VERSION,
        problem_hash=_problem_hash_from_digest(
            problem_digest,
            code_budget=code_budget,
            scale_budget=scale_budget,
            audit_threshold=audit_threshold,
            chunk_group_size=chunk_group_size,
        ),
        tensor_profile_hash=_tensor_profile_hash_from_digest(problem_digest),
        chunk_group_size=chunk_group_size,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        audit_tolerance=audit_tolerance,
        improvement_epsilon=improvement_epsilon,
        decision="certified_skip" if certified_skip else "survivor",
        reason=(
            "raw_lagrange_lower_bound_excludes_strict_incumbent_improvement"
            if certified_skip
            else "raw_lagrange_lower_bound_is_too_loose_or_allows_improvement"
        ),
        incumbent_dev_cost=incumbent_dev_cost,
        incumbent_audit_cost=incumbent_audit_cost,
        multipliers=(best.lambda_code, best.mu_scale, best.nu_audit),
        best_dual=best,
        dual_evaluation_count=dual_evaluation_count,
        dense_action_cell_count=dense_action_cell_count,
        legal_forced_action_count=legal_forced_action_count,
        dual_cell_visits=dual_evaluation_count * dense_action_cell_count,
        forced_cell_visits=dense_action_cell_count,
        hash_input_bytes_streamed=_hash_input_bytes_from_digest(problem_digest),
        input_copy_bytes=problem.input_copy_bytes,
        mask_payload_bytes=mask_payload_bytes,
        global_full_scan_count=dual_evaluation_count + 1,
        group_count=group_count,
        coordinate_count=coordinate_count,
        direction_count=direction_count,
        strict_state_survivor_mask=strict_state_mask,
        strict_action_survivor_mask=strict_action_mask,
        incumbent_state_support_mask=incumbent_state_support,
        incumbent_action_support_mask=incumbent_action_support,
        adapter_state_keep_mask=adapter_state_mask,
        adapter_action_keep_mask=adapter_action_mask,
        incumbent_state_support_count=incumbent_state_support.true_count,
        incumbent_action_support_count=incumbent_action_support.true_count,
        state_forced_bound_summary=state_summary,
        action_forced_bound_summary=action_summary,
        strict_screened_state_count=group_count * 2 - strict_state_mask.true_count,
        strict_screened_action_count=legal_forced_action_count - strict_action_mask.true_count,
        adapter_screened_state_count=group_count * 2 - adapter_state_mask.true_count,
        adapter_screened_action_count=legal_forced_action_count - adapter_action_mask.true_count,
        theorem_contract={
            "scope": "raw per-fold state/action tensors before FoldGroup, PhysicalEvent, local-prefix, or candidate construction",
            "dtype_policy": "float32/float64 input dtype is preserved; each group chunk is promoted to float64 only while computing",
            "chunk_group_size": "number of groups streamed per dual/forced chunk; validator rebuilds with the certificate value",
            "dense_action_cell_count": "G*2*C*D dense action cells, including illegal cells and no candidate objects",
            "legal_forced_action_count": "legal action cells considered by forced-action certificates",
            "dual_cell_visits": "dense action cells visited by all dual oracle evaluations",
            "forced_cell_visits": "dense action cells visited once by the forced screening pass",
            "hash_input_bytes_streamed": "contiguous input bytes streamed into SHA-256 digests via memoryview",
            "input_copy_bytes": "bytes copied only to preserve supported dtype/contiguous layout for nonconforming inputs",
            "mask_payload_bytes": "packed bytes across strict, incumbent-support, and adapter masks",
            "global_full_scan_count": "dual_evaluation_count full oracle scans plus one forced screening scan; input hashing is byte-accounted separately",
            "screening": (
                "forced-state uses D-phi_g+phi_gk; forced-action recomputes each chunk and uses "
                "D-phi_g+phi_gk-m_gki+adjusted_event"
            ),
            "adapter_keep": "adapter masks equal strict survivor masks union incumbent support masks",
            "roundoff_policy": "the best dual point has its own guard; the forced stage uses one shared conservative guard",
        },
        decision_hash="",
        certificate_hash="",
    )
    decided = dataclasses.replace(unsigned, decision_hash=_decision_hash(unsigned))
    return dataclasses.replace(decided, certificate_hash=_certificate_hash(decided))


def _dual_point_from_mapping(payload: Mapping[str, Any]) -> RawDualPoint:
    return RawDualPoint(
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


def _forced_summary_from_mapping(payload: Mapping[str, Any]) -> RawForcedBoundSummary:
    return RawForcedBoundSummary(
        minimum_certified_lower_bound=float(payload["minimum_certified_lower_bound"]),
        maximum_certified_lower_bound=float(payload["maximum_certified_lower_bound"]),
        certified_lower_bound_hash=str(payload["certified_lower_bound_hash"]),
        common_guard=float(payload["common_guard"]),
    )


def certificate_from_mapping(payload: Mapping[str, Any]) -> RawFoldSafeScreeningCertificate:
    decision = str(payload["decision"])
    if decision not in {"certified_skip", "survivor"}:
        raise ValueError(f"unsupported decision: {decision}")
    observed = RawFoldSafeScreeningCertificate(
        version=str(payload["version"]),
        problem_hash=str(payload["problem_hash"]),
        tensor_profile_hash=str(payload["tensor_profile_hash"]),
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
        multipliers=tuple(float(x) for x in payload["multipliers"]),  # type: ignore[arg-type]
        best_dual=_dual_point_from_mapping(cast(Mapping[str, Any], payload["best_dual"])),
        dual_evaluation_count=int(payload["dual_evaluation_count"]),
        dense_action_cell_count=int(payload["dense_action_cell_count"]),
        legal_forced_action_count=int(payload["legal_forced_action_count"]),
        dual_cell_visits=int(payload["dual_cell_visits"]),
        forced_cell_visits=int(payload["forced_cell_visits"]),
        hash_input_bytes_streamed=int(payload["hash_input_bytes_streamed"]),
        input_copy_bytes=int(payload["input_copy_bytes"]),
        mask_payload_bytes=int(payload["mask_payload_bytes"]),
        global_full_scan_count=int(payload["global_full_scan_count"]),
        group_count=int(payload["group_count"]),
        coordinate_count=int(payload["coordinate_count"]),
        direction_count=int(payload["direction_count"]),
        strict_state_survivor_mask=_compact_mask_from_mapping(
            cast(Mapping[str, Any], payload["strict_state_survivor_mask"])
        ),
        strict_action_survivor_mask=_compact_mask_from_mapping(
            cast(Mapping[str, Any], payload["strict_action_survivor_mask"])
        ),
        incumbent_state_support_mask=_compact_mask_from_mapping(
            cast(Mapping[str, Any], payload["incumbent_state_support_mask"])
        ),
        incumbent_action_support_mask=_compact_mask_from_mapping(
            cast(Mapping[str, Any], payload["incumbent_action_support_mask"])
        ),
        adapter_state_keep_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["adapter_state_keep_mask"])),
        adapter_action_keep_mask=_compact_mask_from_mapping(cast(Mapping[str, Any], payload["adapter_action_keep_mask"])),
        incumbent_state_support_count=int(payload["incumbent_state_support_count"]),
        incumbent_action_support_count=int(payload["incumbent_action_support_count"]),
        state_forced_bound_summary=_forced_summary_from_mapping(
            cast(Mapping[str, Any], payload["state_forced_bound_summary"])
        ),
        action_forced_bound_summary=_forced_summary_from_mapping(
            cast(Mapping[str, Any], payload["action_forced_bound_summary"])
        ),
        strict_screened_state_count=int(payload["strict_screened_state_count"]),
        strict_screened_action_count=int(payload["strict_screened_action_count"]),
        adapter_screened_state_count=int(payload["adapter_screened_state_count"]),
        adapter_screened_action_count=int(payload["adapter_screened_action_count"]),
        theorem_contract=dict(payload["theorem_contract"]),
        decision_hash=str(payload["decision_hash"]),
        certificate_hash=str(payload["certificate_hash"]),
    )
    if observed.version != VERSION:
        raise ValueError(f"unsupported certificate version: {observed.version}")
    if observed.chunk_group_size < 1:
        raise ValueError("chunk_group_size must be positive")
    if len(observed.multipliers) != 3:
        raise ValueError("multipliers must contain lambda, mu, and nu")
    if observed.dual_evaluation_count < _WARM_START_COUNT or observed.dual_evaluation_count % _WARM_START_COUNT != 0:
        raise ValueError("dual_evaluation_count is inconsistent with the fixed warm-start schedule")
    for compact in (
        observed.strict_state_survivor_mask,
        observed.strict_action_survivor_mask,
        observed.incumbent_state_support_mask,
        observed.incumbent_action_support_mask,
        observed.adapter_state_keep_mask,
        observed.adapter_action_keep_mask,
    ):
        unpack_bool_mask(compact)
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    return observed


def validate_raw_fold_safe_screening_certificate(
    certificate: RawFoldSafeScreeningCertificate | Mapping[str, Any],
    *,
    scale_dev_costs: Any,
    scale_audit_costs: Any,
    code_dev_costs: Any,
    code_audit_costs: Any,
    legal_mask: Any,
) -> RawFoldSafeScreeningCertificate:
    observed = certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    incumbent_state_mask = unpack_bool_mask(observed.incumbent_state_support_mask)
    incumbent_action_mask = unpack_bool_mask(observed.incumbent_action_support_mask)
    rebuilt = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev_costs,
        scale_audit_costs=scale_audit_costs,
        code_dev_costs=code_dev_costs,
        code_audit_costs=code_audit_costs,
        legal_mask=legal_mask,
        code_budget=observed.code_budget,
        scale_budget=observed.scale_budget,
        audit_threshold=observed.audit_threshold,
        incumbent_dev_cost=observed.incumbent_dev_cost,
        incumbent_audit_cost=observed.incumbent_audit_cost,
        incumbent_state_mask=incumbent_state_mask,
        incumbent_action_mask=incumbent_action_mask,
        audit_tolerance=observed.audit_tolerance,
        improvement_epsilon=observed.improvement_epsilon,
        subgradient_steps=(observed.dual_evaluation_count // _WARM_START_COUNT) - 1,
        chunk_group_size=observed.chunk_group_size,
    )
    if observed != rebuilt:
        raise ValueError("raw fold safe-screening certificate differs from independent rebuild")
    return observed
