from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldGroup,
    PhysicalEvent,
)


Decision = Literal["certified_skip", "certified_reduce", "no_claim_fallback"]
VERSION = "pcqr_v21_prefix_exact_candidate_free_screening_v4"
_EPS = 1e-12
_DEFAULT_CHUNK_GROUP_SIZE = 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIRECTION_SIGNS = np.array([-1.0, 1.0], dtype=np.float64)
_DIRECTION_VALUES = (-1, 1)
_INT64_MIN = int(np.iinfo(np.int64).min)
_UINT64_MAX = (1 << 64) - 1
BoolArray = npt.NDArray[Any]


@dataclass(frozen=True)
class FrozenIncumbent:
    selection_hash: str
    projected_step_hash: str
    event_support_digest: str
    scale_state_digest: str
    source_problem_hash: str
    audit_threshold: float
    incumbent_dev_cost: float
    incumbent_audit_cost: float
    incumbent_prefix_len: tuple[tuple[int, int], ...]
    selected_state_mask: tuple[tuple[bool, bool], ...]


@dataclass(frozen=True)
class PrefixDualPoint:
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
    active_profile_hash: str


@dataclass(frozen=True)
class PrefixExactScreeningCertificate:
    version: str
    decision: Decision
    reason: str
    source_problem_hash: str
    source_tensor_hash: str
    profile_digest_hash: str
    dual_grid_hash: str
    frozen_incumbent_hash: str
    kept_count_hash: str
    suffix_bound_hash: str
    pass_accounting_hash: str
    cell_accounting_hash: str
    byte_accounting_hash: str
    code_budget: int
    scale_budget: int
    audit_threshold: float
    audit_tolerance: float
    improvement_epsilon: float
    chunk_group_size: int
    dual_grid: tuple[tuple[float, float, float], ...]
    best_dual: PrefixDualPoint
    frozen_incumbent: FrozenIncumbent
    group_count: int
    coordinate_count: int
    raw_negative_event_count: int
    full_prefix_relevant_event_count: int
    budget_cap_deterministic_reduction_count: int
    suffix_certificate_reduction_count: int
    raw_adapter_total_reduction_count: int
    kept_event_count: tuple[tuple[int, int], ...]
    certified_suffix_start_length: tuple[tuple[int, int], ...]
    pre_incumbent_keep_count: tuple[tuple[int, int], ...]
    full_prefix_len: tuple[tuple[int, int], ...]
    raw_negative_len: tuple[tuple[int, int], ...]
    source_validation_pass_count: int
    source_validation_input_bytes: int
    input_copy_bytes: int
    source_hash_pass_count: int
    profile_dual_pass_count: int
    forced_suffix_pass_count: int
    factorize_sort_pass_count: int
    total_source_read_pass_count: int
    total_input_pass_count: int
    dual_prefix_cell_visits: int
    forced_prefix_cell_visits: int
    forced_suffix_bound_count: int
    candidate_object_count: int
    transient_python_event_row_count: int
    source_reused_bytes: int
    chunk_action_workspace_bytes: int
    chunk_best_event_workspace_bytes: int
    chunk_prefix_workspace_bytes: int
    chunk_sort_workspace_bytes: int
    chunk_suffix_workspace_bytes: int
    profile_digest_payload_peak_bytes: int
    suffix_digest_payload_peak_bytes: int
    global_summary_bytes: int
    auxiliary_numeric_persistent_bytes: int
    hash_payload_bytes: int
    auxiliary_persistent_bytes: int
    chunk_peak_workspace_bytes: int
    event_identity_payload_bytes: int
    source_hash_input_bytes: int
    theorem_contract: Mapping[str, Any]
    decision_hash: str
    certificate_hash: str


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
    legal_minus: BoolArray
    legal_plus: BoolArray
    event_order_keys: npt.NDArray[np.int64]
    input_copy_bytes: int


@dataclass(frozen=True)
class _LaneProfile:
    dev_prefix: npt.NDArray[np.float64]
    audit_prefix: npt.NDArray[np.float64]
    event_order_keys: npt.NDArray[np.int64]
    code_indices: npt.NDArray[np.int64]
    directions: npt.NDArray[np.int8]
    raw_negative_count: int
    full_prefix_count: int
    sort_workspace_bytes: int


@dataclass(frozen=True)
class _DualSummary:
    point: PrefixDualPoint
    group_min: npt.NDArray[np.float64]


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _memory_bytes(array: np.ndarray[Any, Any]) -> memoryview:
    return memoryview(cast(Any, array)).cast("B")


def _array_digest(array: np.ndarray[Any, Any]) -> Mapping[str, Any]:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    meta = {"shape": tuple(int(x) for x in contiguous.shape), "dtype": str(contiguous.dtype)}
    digest.update(_normal_json(meta).encode("utf-8"))
    digest.update(_memory_bytes(contiguous))
    return {**meta, "sha256": digest.hexdigest(), "nbytes": int(contiguous.nbytes)}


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


def _default_event_order_keys(*, group_count: int, coordinate_count: int) -> npt.NDArray[np.int64]:
    keys = np.empty((group_count, 2, coordinate_count), dtype=np.int64)
    for group_index in range(group_count):
        for state_index in range(2):
            for coordinate_index in range(coordinate_count):
                keys[group_index, state_index, coordinate_index] = (group_index * 2 + state_index) * coordinate_count + coordinate_index
    return np.ascontiguousarray(keys)


def _validate_event_order_keys(values: Any, *, shape: tuple[int, int, int]) -> npt.NDArray[np.int64]:
    original = np.asarray(values)
    if original.shape != shape:
        raise ValueError(f"event_order_keys must have shape {shape}")
    if original.dtype == np.dtype(np.bool_) or not np.issubdtype(original.dtype, np.integer):
        raise TypeError("event_order_keys must be an integer array")
    keys = np.ascontiguousarray(original, dtype=np.int64)
    if np.unique(keys).size != keys.size:
        raise ValueError("event_order_keys must be globally unique")
    return keys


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


def _as_bool_array(values: Any, name: str, ndim: int) -> tuple[BoolArray, int]:
    original = np.asarray(values)
    if original.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}")
    if original.dtype != np.dtype(np.bool_) or not original.flags.c_contiguous:
        array = np.ascontiguousarray(original, dtype=np.bool_)
        copied = int(array.nbytes)
    else:
        array = original
        copied = 0
    return cast(BoolArray, array), copied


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
    event_order_keys: Any | None = None,
) -> _FactorizedProblem:
    scale_dev, scale_dev_copy = _as_supported_float_array(scale_dev_costs, "scale_dev_costs", 2)
    scale_audit, scale_audit_copy = _as_supported_float_array(scale_audit_costs, "scale_audit_costs", 2)
    dev_diag_arr, dev_diag_copy = _as_supported_float_array(dev_diag, "dev_diag", 2)
    dev_target_arr, dev_target_copy = _as_supported_float_array(dev_target, "dev_target", 2)
    dev_cross_arr, dev_cross_copy = _as_supported_float_array(dev_cross, "dev_cross", 2)
    audit_diag_arr, audit_diag_copy = _as_supported_float_array(audit_diag, "audit_diag", 2)
    audit_target_arr, audit_target_copy = _as_supported_float_array(audit_target, "audit_target", 2)
    audit_cross_arr, audit_cross_copy = _as_supported_float_array(audit_cross, "audit_cross", 2)
    dev_residual, dev_residual_copy = _as_supported_float_array(dev_state_residual, "dev_state_residual", 2)
    audit_residual, audit_residual_copy = _as_supported_float_array(audit_state_residual, "audit_state_residual", 2)
    legal_m, legal_m_copy = _as_bool_array(legal_minus, "legal_minus", 2)
    legal_p, legal_p_copy = _as_bool_array(legal_plus, "legal_plus", 2)
    if scale_dev.shape != scale_audit.shape or scale_dev.shape != dev_residual.shape or scale_dev.shape != audit_residual.shape:
        raise ValueError("scale costs and residual arrays must share shape [G, 2]")
    if scale_dev.shape[0] == 0 or scale_dev.shape[1] != 2:
        raise ValueError("scale costs and residual arrays must have non-empty shape [G, 2]")
    if np.any(scale_dev[:, 0] != 0.0) or np.any(scale_audit[:, 0] != 0.0):
        raise ValueError("V21/V17 exact source requires strict zero off-state scale costs")
    matrix_shape = dev_diag_arr.shape
    if matrix_shape[0] != scale_dev.shape[0] or matrix_shape[1] == 0:
        raise ValueError("factorized code arrays must have non-empty shape [G, C]")
    for name, array in (
        ("dev_target", dev_target_arr),
        ("dev_cross", dev_cross_arr),
        ("audit_diag", audit_diag_arr),
        ("audit_target", audit_target_arr),
        ("audit_cross", audit_cross_arr),
        ("legal_minus", legal_m),
        ("legal_plus", legal_p),
    ):
        if array.shape != matrix_shape:
            raise ValueError(f"{name} must have shape {matrix_shape}")
    if event_order_keys is None:
        keys = _default_event_order_keys(group_count=scale_dev.shape[0], coordinate_count=matrix_shape[1])
        keys_copy = int(keys.nbytes)
    else:
        keys = _validate_event_order_keys(event_order_keys, shape=(scale_dev.shape[0], 2, matrix_shape[1]))
        keys_copy = 0
    return _FactorizedProblem(
        scale_dev=scale_dev,
        scale_audit=scale_audit,
        dev_diag=dev_diag_arr,
        dev_target=dev_target_arr,
        dev_cross=dev_cross_arr,
        audit_diag=audit_diag_arr,
        audit_target=audit_target_arr,
        audit_cross=audit_cross_arr,
        dev_state_residual=dev_residual,
        audit_state_residual=audit_residual,
        legal_minus=legal_m,
        legal_plus=legal_p,
        event_order_keys=keys,
        input_copy_bytes=(
            scale_dev_copy
            + scale_audit_copy
            + dev_diag_copy
            + dev_target_copy
            + dev_cross_copy
            + audit_diag_copy
            + audit_target_copy
            + audit_cross_copy
            + dev_residual_copy
            + audit_residual_copy
            + legal_m_copy
            + legal_p_copy
            + keys_copy
        ),
    )


def _problem_shape(problem: _FactorizedProblem) -> tuple[int, int]:
    return int(problem.dev_diag.shape[0]), int(problem.dev_diag.shape[1])


def _group_slices(group_count: int, chunk_group_size: int) -> Iterable[slice]:
    for start in range(0, group_count, chunk_group_size):
        yield slice(start, min(group_count, start + chunk_group_size))


def _chunk_costs(problem: _FactorizedProblem, group_slice: slice, *, audit: bool) -> npt.NDArray[np.float64]:
    diag = (problem.audit_diag if audit else problem.dev_diag)[group_slice].astype(np.float64, copy=False)
    target = (problem.audit_target if audit else problem.dev_target)[group_slice].astype(np.float64, copy=False)
    cross = (problem.audit_cross if audit else problem.dev_cross)[group_slice].astype(np.float64, copy=False)
    residual_source = problem.audit_state_residual if audit else problem.dev_state_residual
    residual = residual_source[group_slice].astype(np.float64, copy=False)
    base = 0.5 * diag[:, None, :, None]
    linear = -diag[:, None, :, None] * target[:, None, :, None] + cross[:, None, :, None] * residual[:, :, None, None]
    return np.ascontiguousarray(base + linear * _DIRECTION_SIGNS[None, None, None, :])


def _chunk_legal(problem: _FactorizedProblem, group_slice: slice) -> BoolArray:
    minus = problem.legal_minus[group_slice]
    plus = problem.legal_plus[group_slice]
    return np.ascontiguousarray(np.stack((minus, plus), axis=-1)[:, None, :, :].repeat(2, axis=1))


def explicit_action_costs(*, diag: Any, target: Any, cross: Any, state_residual: Any) -> npt.NDArray[np.float64]:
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


def explicit_legal_mask(*, legal_minus: Any, legal_plus: Any) -> BoolArray:
    minus = np.asarray(legal_minus, dtype=np.bool_)
    plus = np.asarray(legal_plus, dtype=np.bool_)
    if minus.shape != plus.shape:
        raise ValueError("legal_minus and legal_plus must share shape [G, C]")
    return np.ascontiguousarray(np.stack((minus, plus), axis=-1)[:, None, :, :].repeat(2, axis=1))


def _source_digest(problem: _FactorizedProblem) -> Mapping[str, Any]:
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
        "event_order_keys": _array_digest(problem.event_order_keys),
        "tie_policy": {
            "direction_scan_order": [-1, 1],
            "direction_tie": "keep_existing_strictly_smaller_only",
            "prefix_sort": ["dev_cost", "event_order_key", "code_index", "direction"],
        },
    }


def _source_tensor_hash(source_digest: Mapping[str, Any]) -> str:
    return _sha256_json(source_digest)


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
        problem.event_order_keys,
    )
    return int(sum(array.nbytes for array in arrays))


def _source_hash_input_bytes(source_digest: Mapping[str, Any]) -> int:
    total = 0
    for value in source_digest.values():
        if isinstance(value, Mapping) and "nbytes" in value:
            total += int(value["nbytes"])
    return total


def _source_problem_hash_from_digest(
    source_digest: Mapping[str, Any],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> str:
    return _sha256_json(
        {
            "version": VERSION,
            "source": source_digest,
            "code_budget": int(code_budget),
            "scale_budget": int(scale_budget),
            "audit_threshold": float(audit_threshold),
        }
    )


def source_problem_hash_from_inputs(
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
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> str:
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
        event_order_keys=event_order_keys,
    )
    code_budget = _validate_nonnegative_int(code_budget, "code_budget")
    scale_budget = _validate_nonnegative_int(scale_budget, "scale_budget")
    audit_threshold = _require_finite(float(audit_threshold), "audit_threshold")
    return _source_problem_hash_from_digest(
        _source_digest(problem),
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )


def canonical_scale_state_digest(selected_state_mask: Any) -> str:
    mask = np.ascontiguousarray(selected_state_mask, dtype=np.bool_)
    return _sha256_json({"selected_state_mask": mask.tolist(), "shape": tuple(int(x) for x in mask.shape)})


def canonical_event_support_digest(incumbent_prefix_len: Any) -> str:
    prefix = np.ascontiguousarray(incumbent_prefix_len, dtype=np.int64)
    return _sha256_json({"incumbent_prefix_len": prefix.tolist(), "shape": tuple(int(x) for x in prefix.shape)})


def _validate_dual_grid(dual_grid: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(dual_grid, tuple):
        raise TypeError("dual_grid must be an explicit tuple")
    if not 1 <= len(dual_grid) <= 8:
        raise ValueError("dual_grid length must be in [1, 8]")
    validated: list[tuple[float, float, float]] = []
    for point_index, point in enumerate(dual_grid):
        if not isinstance(point, tuple) or len(point) != 3:
            raise TypeError("each dual_grid point must be a tuple(lambda, mu, nu)")
        validated.append(
            (
                _validate_nonnegative_float(float(point[0]), f"dual_grid[{point_index}].lambda_code"),
                _validate_nonnegative_float(float(point[1]), f"dual_grid[{point_index}].mu_scale"),
                _validate_nonnegative_float(float(point[2]), f"dual_grid[{point_index}].nu_audit"),
            )
        )
    return tuple(validated)


def _event_order_key_prefix(event_order_key: int) -> str:
    offset_key = int(event_order_key) - _INT64_MIN
    if not 0 <= offset_key <= _UINT64_MAX:
        raise ValueError("event_order_key must be representable as int64")
    return f"{offset_key:020d}"


def _event_id(event_order_key: int, group_index: int, state_index: int, coordinate_index: int, direction_index: int) -> str:
    return (
        f"o{_event_order_key_prefix(event_order_key)}:"
        f"g{group_index:08d}:s{state_index}:c{coordinate_index:08d}:d{_DIRECTION_VALUES[direction_index]:+d}"
    )


def _best_negative_events(
    *,
    dev_costs: npt.NDArray[np.float64],
    audit_costs: npt.NDArray[np.float64],
    legal: BoolArray,
    order_keys: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int8], BoolArray]:
    lane_shape = dev_costs.shape[:3]
    best_dev = np.full(lane_shape, np.inf, dtype=np.float64)
    best_audit = np.full(lane_shape, np.inf, dtype=np.float64)
    best_key = np.full(lane_shape, -1, dtype=np.int64)
    best_code = np.broadcast_to(np.arange(lane_shape[2], dtype=np.int64), lane_shape).copy()
    best_direction = np.zeros(lane_shape, dtype=np.int8)
    valid = np.zeros(lane_shape, dtype=np.bool_)
    for direction_index in range(2):
        direction_valid = np.logical_and(legal[:, :, :, direction_index], dev_costs[:, :, :, direction_index] < 0.0)
        better = np.logical_and(direction_valid, dev_costs[:, :, :, direction_index] < best_dev)
        for local_group in range(lane_shape[0]):
            for state_index in range(2):
                for coordinate_index in range(lane_shape[2]):
                    if not bool(better[local_group, state_index, coordinate_index]):
                        continue
                    best_key[local_group, state_index, coordinate_index] = int(order_keys[local_group, state_index, coordinate_index])
        best_dev = np.where(better, dev_costs[:, :, :, direction_index], best_dev)
        best_audit = np.where(better, audit_costs[:, :, :, direction_index], best_audit)
        best_direction = np.where(better, _DIRECTION_VALUES[direction_index], best_direction).astype(np.int8, copy=False)
        valid = np.logical_or(valid, better)
    return best_dev, best_audit, best_key, best_code, best_direction, valid


def _lane_profile(
    *,
    scale_dev: float,
    scale_audit: float,
    best_dev: npt.NDArray[np.float64],
    best_audit: npt.NDArray[np.float64],
    best_key: npt.NDArray[np.int64],
    best_code: npt.NDArray[np.int64],
    best_direction: npt.NDArray[np.int8],
    valid: BoolArray,
    code_budget: int,
) -> _LaneProfile:
    raw_count = int(np.count_nonzero(valid))
    flat_valid = np.flatnonzero(valid)
    cap = min(raw_count, code_budget)
    sort_workspace = int(flat_valid.nbytes)
    if raw_count:
        flat_dev = np.ravel(best_dev)[flat_valid]
        flat_key = np.ravel(best_key)[flat_valid]
        flat_code = np.ravel(best_code)[flat_valid]
        flat_direction = np.ravel(best_direction)[flat_valid]
        flat_audit = np.ravel(best_audit)[flat_valid]
        order = np.lexsort(cast(Any, (flat_direction, flat_code, flat_key, flat_dev)))
        retained = order[:cap]
        retained_dev = flat_dev[retained]
        retained_audit = flat_audit[retained]
        retained_key = flat_key[retained]
        retained_code = flat_code[retained]
        retained_direction = flat_direction[retained]
        sort_workspace += int(
            flat_dev.nbytes
            + flat_key.nbytes
            + flat_code.nbytes
            + flat_direction.nbytes
            + flat_audit.nbytes
            + order.nbytes
            + retained_dev.nbytes
            + retained_audit.nbytes
            + retained_key.nbytes
            + retained_code.nbytes
            + retained_direction.nbytes
        )
    else:
        retained_dev = np.empty(0, dtype=np.float64)
        retained_audit = np.empty(0, dtype=np.float64)
        retained_key = np.empty(0, dtype=np.int64)
        retained_code = np.empty(0, dtype=np.int64)
        retained_direction = np.empty(0, dtype=np.int8)
    dev_prefix = np.empty(cap + 1, dtype=np.float64)
    audit_prefix = np.empty(cap + 1, dtype=np.float64)
    dev_prefix[0] = float(scale_dev)
    audit_prefix[0] = float(scale_audit)
    event_keys = np.ascontiguousarray(retained_key, dtype=np.int64)
    code_indices = np.ascontiguousarray(retained_code, dtype=np.int64)
    directions = np.ascontiguousarray(retained_direction, dtype=np.int8)
    if cap:
        dev_prefix[1:] = float(scale_dev) + np.cumsum(retained_dev, dtype=np.float64)
        audit_prefix[1:] = float(scale_audit) + np.cumsum(retained_audit, dtype=np.float64)
    return _LaneProfile(
        dev_prefix=dev_prefix,
        audit_prefix=audit_prefix,
        event_order_keys=event_keys,
        code_indices=code_indices,
        directions=directions,
        raw_negative_count=raw_count,
        full_prefix_count=cap,
        sort_workspace_bytes=sort_workspace,
    )


def _profiles_for_slice(
    problem: _FactorizedProblem,
    *,
    group_slice: slice,
    code_budget: int,
) -> tuple[list[list[_LaneProfile]], int, int, int, int]:
    group_offset = group_slice.start or 0
    dev_costs = _chunk_costs(problem, group_slice, audit=False)
    audit_costs = _chunk_costs(problem, group_slice, audit=True)
    legal = _chunk_legal(problem, group_slice)
    action_workspace = int(dev_costs.nbytes + audit_costs.nbytes + legal.nbytes)
    best_dev, best_audit, best_key, best_code, best_direction, valid = _best_negative_events(
        dev_costs=dev_costs,
        audit_costs=audit_costs,
        legal=legal,
        order_keys=problem.event_order_keys[group_slice],
    )
    scale_dev = problem.scale_dev[group_slice].astype(np.float64, copy=False)
    scale_audit = problem.scale_audit[group_slice].astype(np.float64, copy=False)
    best_workspace = int(
        best_dev.nbytes
        + best_audit.nbytes
        + best_key.nbytes
        + best_code.nbytes
        + best_direction.nbytes
        + valid.nbytes
    )
    prefix_workspace = 0
    sort_workspace = 0
    profiles: list[list[_LaneProfile]] = []
    group_count = group_slice.stop or _problem_shape(problem)[0]
    for local_group, _group_index in enumerate(range(group_offset, group_count)):
        lanes = []
        for state_index in range(2):
            lanes.append(
                _lane_profile(
                    scale_dev=float(scale_dev[local_group, state_index]),
                    scale_audit=float(scale_audit[local_group, state_index]),
                    best_dev=best_dev[local_group, state_index],
                    best_audit=best_audit[local_group, state_index],
                    best_key=best_key[local_group, state_index],
                    best_code=best_code[local_group, state_index],
                    best_direction=best_direction[local_group, state_index],
                    valid=valid[local_group, state_index],
                    code_budget=code_budget,
                )
            )
            profile = lanes[-1]
            prefix_workspace += int(
                profile.dev_prefix.nbytes
                + profile.audit_prefix.nbytes
                + profile.event_order_keys.nbytes
                + profile.code_indices.nbytes
                + profile.directions.nbytes
            )
            sort_workspace = max(sort_workspace, profile.sort_workspace_bytes)
        profiles.append(lanes)
    return profiles, action_workspace, best_workspace, prefix_workspace, sort_workspace


def _update_profile_digest(digest: hashlib._Hash, *, group_index: int, state_index: int, profile: _LaneProfile) -> int:
    payload = _normal_json(
        {
            "g": group_index,
            "k": state_index,
            "raw_negative_count": profile.raw_negative_count,
            "full_prefix_count": profile.full_prefix_count,
            "dev_prefix": profile.dev_prefix.tolist(),
            "audit_prefix": profile.audit_prefix.tolist(),
            "event_order_keys": profile.event_order_keys.tolist(),
            "code_indices": profile.code_indices.tolist(),
            "directions": profile.directions.tolist(),
        }
    ).encode("utf-8")
    digest.update(payload)
    return len(payload)


def _build_profiles(problem: _FactorizedProblem, *, code_budget: int, chunk_group_size: int) -> tuple[list[list[_LaneProfile]], str, int]:
    """Test helper: materialize profiles for equivalence/bruteforce checks.

    The formal solver below does not call this helper; it rebuilds chunk-local
    profiles in two bounded passes so numeric profiles are not persisted
    globally.
    """

    group_count, _ = _problem_shape(problem)
    profiles: list[list[_LaneProfile]] = [[None, None] for _ in range(group_count)]  # type: ignore[list-item]
    digest = hashlib.sha256()
    chunk_peak = 0
    for group_slice in _group_slices(group_count, chunk_group_size):
        group_offset = group_slice.start or 0
        local_profiles, local_action, local_best, local_prefix, local_sort = _profiles_for_slice(problem, group_slice=group_slice, code_budget=code_budget)
        chunk_peak = max(chunk_peak, local_action + local_best + local_prefix + local_sort)
        for local_group, group_index in enumerate(range(group_offset, group_slice.stop or group_count)):
            for state_index, profile in enumerate(local_profiles[local_group]):
                profiles[group_index][state_index] = profile
                _update_profile_digest(digest, group_index=group_index, state_index=state_index, profile=profile)
    return profiles, digest.hexdigest(), chunk_peak


def _roundoff_guard(*, magnitude: float, cell_count: int, pass_index: int) -> float:
    return float((192.0 + pass_index + cell_count) * math.ulp(1.0) * max(1.0, magnitude))


def _profile_options(profile: _LaneProfile, state_index: int) -> Iterable[tuple[int, int, float, float]]:
    scale_count = int(state_index == 1)
    for code_count, (dev, audit) in enumerate(zip(profile.dev_prefix, profile.audit_prefix, strict=True)):
        yield code_count, scale_count, float(dev), float(audit)


def _evaluate_dual_grid(
    profiles: Sequence[Sequence[_LaneProfile]],
    *,
    dual_grid: tuple[tuple[float, float, float], ...],
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> _DualSummary:
    group_count = len(profiles)
    point_count = len(dual_grid)
    raw_sums = np.zeros(point_count, dtype=np.float64)
    group_min_by_point = np.full((point_count, group_count), np.inf, dtype=np.float64)
    active_dev = np.zeros(point_count, dtype=np.float64)
    active_audit = np.zeros(point_count, dtype=np.float64)
    active_code = np.zeros(point_count, dtype=np.int64)
    active_scale = np.zeros(point_count, dtype=np.int64)
    active_hash_payload: list[list[str]] = [[] for _ in range(point_count)]
    magnitude = np.zeros(point_count, dtype=np.float64)
    cell_count = 0
    for point_index, (lambda_code, mu_scale, nu_audit) in enumerate(dual_grid):
        magnitude[point_index] += abs(lambda_code * code_budget) + abs(mu_scale * scale_budget) + abs(nu_audit * audit_threshold)
    for group_index, lanes in enumerate(profiles):
        for point_index, (lambda_code, mu_scale, nu_audit) in enumerate(dual_grid):
            best_value = math.inf
            best_tuple: tuple[int, int, float, float] | None = None
            for state_index, profile in enumerate(lanes):
                for code_count, scale_count, dev, audit in _profile_options(profile, state_index):
                    cell_count += 1
                    value = dev + lambda_code * code_count + mu_scale * scale_count + nu_audit * audit
                    magnitude[point_index] += abs(value)
                    key = (value, state_index, code_count)
                    current_key = (best_value, best_tuple[0], best_tuple[1]) if best_tuple is not None else (math.inf, 99, 99)
                    if key < current_key:
                        best_value = float(value)
                        best_tuple = (state_index, code_count, dev, audit)
            if best_tuple is None:
                raise AssertionError("each group must have at least one prefix option")
            state_index, code_count, dev, audit = best_tuple
            raw_sums[point_index] += best_value
            group_min_by_point[point_index, group_index] = best_value
            active_dev[point_index] += dev
            active_audit[point_index] += audit
            active_code[point_index] += code_count
            active_scale[point_index] += int(state_index == 1)
            active_hash_payload[point_index].append(f"{group_index}:{state_index}:{code_count}")
    points: list[PrefixDualPoint] = []
    for point_index, (lambda_code, mu_scale, nu_audit) in enumerate(dual_grid):
        raw = raw_sums[point_index] - lambda_code * code_budget - mu_scale * scale_budget - nu_audit * audit_threshold
        guard = _roundoff_guard(magnitude=float(magnitude[point_index]), cell_count=cell_count, pass_index=point_index + 1)
        points.append(
            PrefixDualPoint(
                lambda_code=float(lambda_code),
                mu_scale=float(mu_scale),
                nu_audit=float(nu_audit),
                raw_lower_bound=float(raw),
                conservative_guard=guard,
                certified_lower_bound=float(raw - guard),
                active_code_count=int(active_code[point_index]),
                active_scale_count=int(active_scale[point_index]),
                active_audit_cost=float(active_audit[point_index]),
                active_dev_cost=float(active_dev[point_index]),
                active_profile_hash=_sha256_json(active_hash_payload[point_index]),
            )
        )
    best_index = min(
        range(point_count),
        key=lambda index: (
            -points[index].certified_lower_bound,
            points[index].raw_lower_bound,
            points[index].conservative_guard,
            points[index].active_profile_hash,
        ),
    )
    return _DualSummary(point=points[best_index], group_min=group_min_by_point[best_index])


def _evaluate_dual_grid_streaming(
    problem: _FactorizedProblem,
    *,
    dual_grid: tuple[tuple[float, float, float], ...],
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    chunk_group_size: int,
    incumbent_prefix_len: npt.NDArray[np.int64],
    selected_state_mask: BoolArray,
) -> tuple[_DualSummary, str, npt.NDArray[np.int64], npt.NDArray[np.int64], float, float, int, int, int, int, int, int]:
    group_count, _ = _problem_shape(problem)
    point_count = len(dual_grid)
    raw_sums = np.zeros(point_count, dtype=np.float64)
    group_min_by_point = np.full((point_count, group_count), np.inf, dtype=np.float64)
    active_dev = np.zeros(point_count, dtype=np.float64)
    active_audit = np.zeros(point_count, dtype=np.float64)
    active_code = np.zeros(point_count, dtype=np.int64)
    active_scale = np.zeros(point_count, dtype=np.int64)
    active_hash_payload: list[list[str]] = [[] for _ in range(point_count)]
    magnitude = np.zeros(point_count, dtype=np.float64)
    raw_negative_len = np.zeros((group_count, 2), dtype=np.int64)
    full_prefix_len = np.zeros((group_count, 2), dtype=np.int64)
    profile_digest = hashlib.sha256()
    action_peak = 0
    best_peak = 0
    prefix_peak = 0
    sort_peak = 0
    profile_digest_peak = 0
    cell_count = 0
    incumbent_dev = 0.0
    incumbent_audit = 0.0
    for point_index, (lambda_code, mu_scale, nu_audit) in enumerate(dual_grid):
        magnitude[point_index] += abs(lambda_code * code_budget) + abs(mu_scale * scale_budget) + abs(nu_audit * audit_threshold)
    for group_slice in _group_slices(group_count, chunk_group_size):
        group_offset = group_slice.start or 0
        local_profiles, local_action, local_best, local_prefix, local_sort = _profiles_for_slice(
            problem,
            group_slice=group_slice,
            code_budget=code_budget,
        )
        action_peak = max(action_peak, local_action)
        best_peak = max(best_peak, local_best)
        prefix_peak = max(prefix_peak, local_prefix)
        sort_peak = max(sort_peak, local_sort)
        for local_group, group_index in enumerate(range(group_offset, group_slice.stop or group_count)):
            lanes = local_profiles[local_group]
            for state_index, profile in enumerate(lanes):
                raw_negative_len[group_index, state_index] = profile.raw_negative_count
                full_prefix_len[group_index, state_index] = profile.full_prefix_count
                profile_digest_peak = max(
                    profile_digest_peak,
                    _update_profile_digest(profile_digest, group_index=group_index, state_index=state_index, profile=profile),
                )
                if bool(selected_state_mask[group_index, state_index]):
                    prefix_len = int(incumbent_prefix_len[group_index, state_index])
                    if 0 <= prefix_len < profile.dev_prefix.size:
                        incumbent_dev = math.fsum((incumbent_dev, float(profile.dev_prefix[prefix_len])))
                        incumbent_audit = math.fsum((incumbent_audit, float(profile.audit_prefix[prefix_len])))
            for point_index, (lambda_code, mu_scale, nu_audit) in enumerate(dual_grid):
                best_value = math.inf
                best_tuple: tuple[int, int, float, float] | None = None
                for state_index, profile in enumerate(lanes):
                    for code_count, scale_count, dev, audit in _profile_options(profile, state_index):
                        cell_count += 1
                        value = dev + lambda_code * code_count + mu_scale * scale_count + nu_audit * audit
                        magnitude[point_index] += abs(value)
                        key = (value, state_index, code_count)
                        current_key = (best_value, best_tuple[0], best_tuple[1]) if best_tuple is not None else (math.inf, 99, 99)
                        if key < current_key:
                            best_value = float(value)
                            best_tuple = (state_index, code_count, dev, audit)
                if best_tuple is None:
                    raise AssertionError("each group must have at least one prefix option")
                state_index, code_count, dev, audit = best_tuple
                raw_sums[point_index] += best_value
                group_min_by_point[point_index, group_index] = best_value
                active_dev[point_index] += dev
                active_audit[point_index] += audit
                active_code[point_index] += code_count
                active_scale[point_index] += int(state_index == 1)
                active_hash_payload[point_index].append(f"{group_index}:{state_index}:{code_count}")
    points: list[PrefixDualPoint] = []
    for point_index, (lambda_code, mu_scale, nu_audit) in enumerate(dual_grid):
        raw = raw_sums[point_index] - lambda_code * code_budget - mu_scale * scale_budget - nu_audit * audit_threshold
        guard = _roundoff_guard(magnitude=float(magnitude[point_index]), cell_count=cell_count, pass_index=point_index + 1)
        points.append(
            PrefixDualPoint(
                lambda_code=float(lambda_code),
                mu_scale=float(mu_scale),
                nu_audit=float(nu_audit),
                raw_lower_bound=float(raw),
                conservative_guard=guard,
                certified_lower_bound=float(raw - guard),
                active_code_count=int(active_code[point_index]),
                active_scale_count=int(active_scale[point_index]),
                active_audit_cost=float(active_audit[point_index]),
                active_dev_cost=float(active_dev[point_index]),
                active_profile_hash=_sha256_json(active_hash_payload[point_index]),
            )
        )
    best_index = min(
        range(point_count),
        key=lambda index: (
            -points[index].certified_lower_bound,
            points[index].raw_lower_bound,
            points[index].conservative_guard,
            points[index].active_profile_hash,
        ),
    )
    return (
        _DualSummary(point=points[best_index], group_min=group_min_by_point[best_index]),
        profile_digest.hexdigest(),
        raw_negative_len,
        full_prefix_len,
        float(incumbent_dev),
        float(incumbent_audit),
        action_peak,
        best_peak,
        prefix_peak,
        sort_peak,
        profile_digest_peak,
        int(group_min_by_point.nbytes + raw_sums.nbytes + active_dev.nbytes + active_audit.nbytes + active_code.nbytes + active_scale.nbytes),
    )


def _tuple_int_matrix(array: npt.NDArray[np.int64]) -> tuple[tuple[int, int], ...]:
    return tuple((int(row[0]), int(row[1])) for row in array)


def _strict_bool_matrix(values: Any, *, shape: tuple[int, int], name: str) -> BoolArray:
    observed = np.asarray(values)
    if observed.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if observed.dtype != np.dtype(np.bool_):
        raise TypeError(f"{name} must contain bool values, not integer surrogates")
    array = np.ascontiguousarray(observed, dtype=np.bool_)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return array


def _strict_int_matrix(values: Any, *, shape: tuple[int, int], name: str) -> npt.NDArray[np.int64]:
    observed = np.asarray(values)
    if observed.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if observed.dtype == np.dtype(np.bool_) or not np.issubdtype(observed.dtype, np.integer):
        raise TypeError(f"{name} must contain integer values and cannot be bool")
    array = np.ascontiguousarray(observed, dtype=np.int64)
    if np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    return array


def _prevalidate_frozen_incumbent_identity(
    incumbent: FrozenIncumbent | Mapping[str, Any],
    *,
    shape: tuple[int, int],
    audit_threshold: float,
    source_problem_hash: str,
) -> FrozenIncumbent:
    if isinstance(incumbent, Mapping):
        prefix = _strict_int_matrix(incumbent["incumbent_prefix_len"], shape=shape, name="incumbent_prefix_len")
        state = _strict_bool_matrix(incumbent["selected_state_mask"], shape=shape, name="selected_state_mask")
        frozen = FrozenIncumbent(
            selection_hash=str(incumbent["selection_hash"]),
            projected_step_hash=str(incumbent["projected_step_hash"]),
            event_support_digest=str(incumbent["event_support_digest"]),
            scale_state_digest=str(incumbent["scale_state_digest"]),
            source_problem_hash=str(incumbent["source_problem_hash"]),
            audit_threshold=float(incumbent["audit_threshold"]),
            incumbent_dev_cost=float(incumbent["incumbent_dev_cost"]),
            incumbent_audit_cost=float(incumbent["incumbent_audit_cost"]),
            incumbent_prefix_len=_tuple_int_matrix(prefix),
            selected_state_mask=tuple((bool(row[0]), bool(row[1])) for row in state),
        )
    else:
        frozen = incumbent
    for field_name in (
        "selection_hash",
        "projected_step_hash",
        "event_support_digest",
        "scale_state_digest",
        "source_problem_hash",
    ):
        _validate_hash_text(str(getattr(frozen, field_name)), field_name)
    if frozen.source_problem_hash != source_problem_hash:
        raise ValueError("frozen incumbent source_problem_hash does not match current factorized source")
    if float(frozen.audit_threshold) != float(audit_threshold):
        raise ValueError("frozen incumbent audit_threshold must exactly match the certificate threshold")
    supplied_dev = _require_finite(float(frozen.incumbent_dev_cost), "incumbent_dev_cost")
    supplied_audit = _require_finite(float(frozen.incumbent_audit_cost), "incumbent_audit_cost")
    prefix = _strict_int_matrix(frozen.incumbent_prefix_len, shape=shape, name="incumbent_prefix_len")
    state = _strict_bool_matrix(frozen.selected_state_mask, shape=shape, name="selected_state_mask")
    if not np.all(np.sum(state, axis=1) == 1):
        raise ValueError("selected_state_mask must select exactly one state per group")
    if np.any(np.logical_and(prefix > 0, np.logical_not(state))):
        raise ValueError("incumbent_prefix_len may be positive only on the selected scale state")
    if frozen.event_support_digest != canonical_event_support_digest(prefix):
        raise ValueError("frozen incumbent event_support_digest mismatch")
    if frozen.scale_state_digest != canonical_scale_state_digest(state):
        raise ValueError("frozen incumbent scale_state_digest mismatch")
    return dataclasses.replace(
        frozen,
        incumbent_dev_cost=supplied_dev,
        incumbent_audit_cost=supplied_audit,
        audit_threshold=float(audit_threshold),
        incumbent_prefix_len=_tuple_int_matrix(prefix),
        selected_state_mask=tuple((bool(row[0]), bool(row[1])) for row in state),
    )


def _finalize_frozen_incumbent_costs(
    frozen: FrozenIncumbent,
    *,
    full_prefix_len: npt.NDArray[np.int64],
    computed_dev_cost: float,
    computed_audit_cost: float,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    audit_tolerance: float,
) -> FrozenIncumbent:
    prefix = _strict_int_matrix(frozen.incumbent_prefix_len, shape=full_prefix_len.shape, name="incumbent_prefix_len")
    state = _strict_bool_matrix(frozen.selected_state_mask, shape=full_prefix_len.shape, name="selected_state_mask")
    if np.any(prefix > full_prefix_len):
        raise ValueError("incumbent_prefix_len cannot exceed full prefix-relevant lengths")
    if int(np.count_nonzero(state[:, 1])) > scale_budget:
        raise ValueError("frozen incumbent selected states exceed scale_budget")
    if int(np.sum(prefix)) > code_budget:
        raise ValueError("frozen incumbent prefixes exceed code_budget")
    computed_dev = _require_finite(float(computed_dev_cost), "computed_incumbent_dev_cost")
    computed_audit = _require_finite(float(computed_audit_cost), "computed_incumbent_audit_cost")
    if not math.isclose(float(frozen.incumbent_dev_cost), computed_dev, rel_tol=0.0, abs_tol=audit_tolerance):
        raise ValueError("frozen incumbent_dev_cost does not match prefix-profile recomputation")
    if not math.isclose(float(frozen.incumbent_audit_cost), computed_audit, rel_tol=0.0, abs_tol=audit_tolerance):
        raise ValueError("frozen incumbent_audit_cost does not match prefix-profile recomputation")
    if computed_audit > audit_threshold + audit_tolerance:
        raise ValueError("frozen incumbent audit cost violates audit threshold")
    return dataclasses.replace(
        frozen,
        incumbent_dev_cost=computed_dev,
        incumbent_audit_cost=computed_audit,
    )


def make_frozen_incumbent(
    *,
    selection_hash: str,
    projected_step_hash: str,
    source_problem_hash: str,
    audit_threshold: float,
    incumbent_dev_cost: float,
    incumbent_audit_cost: float,
    incumbent_prefix_len: Any,
    selected_state_mask: Any,
) -> FrozenIncumbent:
    observed_prefix = np.asarray(incumbent_prefix_len)
    observed_state = np.asarray(selected_state_mask)
    if observed_prefix.ndim != 2 or observed_prefix.shape[1] != 2:
        raise ValueError("incumbent_prefix_len must have shape [G, 2]")
    if observed_state.shape != observed_prefix.shape:
        raise ValueError("selected_state_mask must have the same shape as incumbent_prefix_len")
    shape = (int(observed_prefix.shape[0]), int(observed_prefix.shape[1]))
    prefix = _strict_int_matrix(observed_prefix, shape=shape, name="incumbent_prefix_len")
    state = _strict_bool_matrix(observed_state, shape=shape, name="selected_state_mask")
    return FrozenIncumbent(
        selection_hash=_validate_hash_text(selection_hash, "selection_hash"),
        projected_step_hash=_validate_hash_text(projected_step_hash, "projected_step_hash"),
        event_support_digest=canonical_event_support_digest(prefix),
        scale_state_digest=canonical_scale_state_digest(state),
        source_problem_hash=_validate_hash_text(source_problem_hash, "source_problem_hash"),
        audit_threshold=_require_finite(float(audit_threshold), "audit_threshold"),
        incumbent_dev_cost=_require_finite(float(incumbent_dev_cost), "incumbent_dev_cost"),
        incumbent_audit_cost=_require_finite(float(incumbent_audit_cost), "incumbent_audit_cost"),
        incumbent_prefix_len=_tuple_int_matrix(prefix),
        selected_state_mask=tuple((bool(row[0]), bool(row[1])) for row in state),
    )


def _screen_suffixes(
    profiles: Sequence[Sequence[_LaneProfile]],
    *,
    best: PrefixDualPoint,
    group_min: npt.NDArray[np.float64],
    incumbent: FrozenIncumbent,
    improvement_epsilon: float,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], str, int]:
    group_count = len(profiles)
    cutoff = incumbent.incumbent_dev_cost - improvement_epsilon
    kept = np.zeros((group_count, 2), dtype=np.int64)
    pre_incumbent = np.zeros((group_count, 2), dtype=np.int64)
    suffix_start = np.zeros((group_count, 2), dtype=np.int64)
    incumbent_prefix = np.ascontiguousarray(incumbent.incumbent_prefix_len, dtype=np.int64)
    digest = hashlib.sha256()
    cell_count = 0
    magnitude = abs(best.raw_lower_bound) + abs(best.lambda_code * code_budget) + abs(best.mu_scale * scale_budget) + abs(best.nu_audit * audit_threshold)
    for group_index, lanes in enumerate(profiles):
        for state_index, profile in enumerate(lanes):
            scale_count = int(state_index == 1)
            values = (
                profile.dev_prefix
                + best.lambda_code * np.arange(profile.dev_prefix.size, dtype=np.float64)
                + best.mu_scale * scale_count
                + best.nu_audit * profile.audit_prefix
            )
            cell_count += int(values.size)
            magnitude += float(np.sum(np.abs(values)))
            suffix_min = np.minimum.accumulate(values[::-1])[::-1]
            guard = _roundoff_guard(magnitude=magnitude, cell_count=cell_count, pass_index=2)
            certified = best.raw_lower_bound - float(group_min[group_index]) + suffix_min - guard
            hits = np.flatnonzero(certified >= cutoff)
            c_strict = int(hits[0]) if hits.size else profile.full_prefix_count + 1
            keep_before_incumbent = max(0, c_strict - 1)
            keep = max(keep_before_incumbent, int(incumbent_prefix[group_index, state_index]))
            keep = min(keep, profile.full_prefix_count)
            suffix_start[group_index, state_index] = c_strict
            pre_incumbent[group_index, state_index] = keep_before_incumbent
            kept[group_index, state_index] = keep
            digest.update(
                _normal_json(
                    {
                        "g": group_index,
                        "k": state_index,
                        "suffix_start": c_strict,
                        "pre_incumbent_keep": keep_before_incumbent,
                        "kept": keep,
                        "certified": certified.tolist(),
                    }
                ).encode("utf-8")
            )
    return kept, pre_incumbent, suffix_start, digest.hexdigest(), cell_count


def _screen_suffixes_streaming(
    problem: _FactorizedProblem,
    *,
    code_budget: int,
    chunk_group_size: int,
    best: PrefixDualPoint,
    group_min: npt.NDArray[np.float64],
    incumbent: FrozenIncumbent,
    improvement_epsilon: float,
    scale_budget: int,
    audit_threshold: float,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], str, int, int, int, int, int, int, int]:
    group_count, _ = _problem_shape(problem)
    cutoff = incumbent.incumbent_dev_cost - improvement_epsilon
    kept = np.zeros((group_count, 2), dtype=np.int64)
    pre_incumbent = np.zeros((group_count, 2), dtype=np.int64)
    suffix_start = np.zeros((group_count, 2), dtype=np.int64)
    incumbent_prefix = np.ascontiguousarray(incumbent.incumbent_prefix_len, dtype=np.int64)
    digest = hashlib.sha256()
    cell_count = 0
    action_peak = 0
    best_peak = 0
    prefix_peak = 0
    sort_peak = 0
    suffix_peak = 0
    suffix_digest_peak = 0
    magnitude = abs(best.raw_lower_bound) + abs(best.lambda_code * code_budget) + abs(best.mu_scale * scale_budget) + abs(best.nu_audit * audit_threshold)
    for group_slice in _group_slices(group_count, chunk_group_size):
        group_offset = group_slice.start or 0
        local_profiles, local_action, local_best, local_prefix, local_sort = _profiles_for_slice(
            problem,
            group_slice=group_slice,
            code_budget=code_budget,
        )
        action_peak = max(action_peak, local_action)
        best_peak = max(best_peak, local_best)
        prefix_peak = max(prefix_peak, local_prefix)
        sort_peak = max(sort_peak, local_sort)
        for local_group, group_index in enumerate(range(group_offset, group_slice.stop or group_count)):
            for state_index, profile in enumerate(local_profiles[local_group]):
                scale_count = int(state_index == 1)
                values = (
                    profile.dev_prefix
                    + best.lambda_code * np.arange(profile.dev_prefix.size, dtype=np.float64)
                    + best.mu_scale * scale_count
                    + best.nu_audit * profile.audit_prefix
                )
                cell_count += int(values.size)
                magnitude += float(np.sum(np.abs(values)))
                suffix_min = np.minimum.accumulate(values[::-1])[::-1]
                guard = _roundoff_guard(magnitude=magnitude, cell_count=cell_count, pass_index=2)
                certified = best.raw_lower_bound - float(group_min[group_index]) + suffix_min - guard
                suffix_peak = max(suffix_peak, int(values.nbytes + suffix_min.nbytes + certified.nbytes))
                hits = np.flatnonzero(certified >= cutoff)
                c_strict = int(hits[0]) if hits.size else profile.full_prefix_count + 1
                keep_before_incumbent = max(0, c_strict - 1)
                keep = max(keep_before_incumbent, int(incumbent_prefix[group_index, state_index]))
                keep = min(keep, profile.full_prefix_count)
                suffix_start[group_index, state_index] = c_strict
                pre_incumbent[group_index, state_index] = keep_before_incumbent
                kept[group_index, state_index] = keep
                payload = _normal_json(
                    {
                        "g": group_index,
                        "k": state_index,
                        "suffix_start": c_strict,
                        "pre_incumbent_keep": keep_before_incumbent,
                        "kept": keep,
                        "certified": certified.tolist(),
                    }
                ).encode("utf-8")
                digest.update(payload)
                suffix_digest_peak = max(suffix_digest_peak, len(payload))
    return kept, pre_incumbent, suffix_start, digest.hexdigest(), cell_count, action_peak, best_peak, prefix_peak, sort_peak, suffix_peak, suffix_digest_peak


def _decision_hash(certificate: PrefixExactScreeningCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("decision_hash")
    payload.pop("certificate_hash")
    return _sha256_json(payload)


def _certificate_hash(certificate: PrefixExactScreeningCertificate) -> str:
    payload = dataclasses.asdict(dataclasses.replace(certificate, certificate_hash=""))
    return _sha256_json(payload)


def _to_fold_groups(problem: _FactorizedProblem) -> tuple[FoldGroup, ...]:
    group_count, _ = _problem_shape(problem)
    groups: list[FoldGroup] = []
    for group_slice in _group_slices(group_count, group_count):
        dev_costs = _chunk_costs(problem, group_slice, audit=False)
        audit_costs = _chunk_costs(problem, group_slice, audit=True)
        legal = _chunk_legal(problem, group_slice)
        best_dev, best_audit, _, _, best_direction, valid = _best_negative_events(
            dev_costs=dev_costs,
            audit_costs=audit_costs,
            legal=legal,
            order_keys=problem.event_order_keys[group_slice],
        )
        for group_index in range(group_count):
            state_events: list[list[PhysicalEvent]] = [[], []]
            for state_index in range(2):
                for coordinate_index in range(best_dev.shape[2]):
                    if not bool(valid[group_index, state_index, coordinate_index]):
                        continue
                    direction = int(best_direction[group_index, state_index, coordinate_index])
                    direction_index = 0 if direction == -1 else 1
                    event_order_key = int(problem.event_order_keys[group_index, state_index, coordinate_index])
                    state_events[state_index].append(
                        PhysicalEvent(
                            event_id=_event_id(event_order_key, group_index, state_index, coordinate_index, direction_index),
                            code_index=coordinate_index,
                            direction=cast(Literal[-1, 1], direction),
                            dev_cost=float(best_dev[group_index, state_index, coordinate_index]),
                            audit_cost=float(best_audit[group_index, state_index, coordinate_index]),
                        )
                    )
            groups.append(
                FoldGroup(
                    group_id=f"g{group_index:08d}",
                    scale_dev_cost=float(problem.scale_dev[group_index, 1]),
                    scale_audit_cost=float(problem.scale_audit[group_index, 1]),
                    off_events=tuple(state_events[0]),
                    on_events=tuple(state_events[1]),
                )
            )
    return tuple(groups)


def factorized_to_v17_fold_groups(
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
) -> tuple[FoldGroup, ...]:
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
        event_order_keys=event_order_keys,
    )
    return _to_fold_groups(problem)


def solve_prefix_exact_candidate_free_screening(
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
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    frozen_incumbent: FrozenIncumbent | Mapping[str, Any],
    dual_grid: tuple[tuple[float, float, float], ...],
    audit_tolerance: float = _EPS,
    improvement_epsilon: float = _EPS,
    chunk_group_size: int = _DEFAULT_CHUNK_GROUP_SIZE,
) -> PrefixExactScreeningCertificate:
    code_budget = _validate_nonnegative_int(code_budget, "code_budget")
    scale_budget = _validate_nonnegative_int(scale_budget, "scale_budget")
    audit_threshold = _require_finite(float(audit_threshold), "audit_threshold")
    audit_tolerance = _validate_nonnegative_float(audit_tolerance, "audit_tolerance")
    improvement_epsilon = _validate_nonnegative_float(improvement_epsilon, "improvement_epsilon")
    chunk_group_size = _validate_positive_int(chunk_group_size, "chunk_group_size")
    dual_grid = _validate_dual_grid(dual_grid)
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
        event_order_keys=event_order_keys,
    )
    group_count, coordinate_count = _problem_shape(problem)
    source_digest = _source_digest(problem)
    source_hash = _source_tensor_hash(source_digest)
    source_problem_hash = _source_problem_hash_from_digest(
        source_digest,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )
    frozen_identity = _prevalidate_frozen_incumbent_identity(
        frozen_incumbent,
        shape=(group_count, 2),
        audit_threshold=audit_threshold,
        source_problem_hash=source_problem_hash,
    )
    incumbent_prefix_array = np.ascontiguousarray(frozen_identity.incumbent_prefix_len, dtype=np.int64)
    selected_state_array = np.ascontiguousarray(frozen_identity.selected_state_mask, dtype=np.bool_)
    (
        dual_summary,
        profile_digest_hash,
        raw_negative_len,
        full_prefix_len,
        computed_incumbent_dev,
        computed_incumbent_audit,
        profile_action_workspace,
        profile_best_workspace,
        profile_prefix_workspace,
        profile_sort_workspace,
        profile_digest_payload_peak,
        global_summary_bytes,
    ) = _evaluate_dual_grid_streaming(
        problem,
        dual_grid=dual_grid,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        chunk_group_size=chunk_group_size,
        incumbent_prefix_len=incumbent_prefix_array,
        selected_state_mask=selected_state_array,
    )
    frozen = _finalize_frozen_incumbent_costs(
        frozen_identity,
        full_prefix_len=full_prefix_len,
        computed_dev_cost=computed_incumbent_dev,
        computed_audit_cost=computed_incumbent_audit,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        audit_tolerance=audit_tolerance,
    )
    best = dual_summary.point
    certified_skip = best.certified_lower_bound >= frozen.incumbent_dev_cost - improvement_epsilon
    (
        kept,
        pre_incumbent,
        suffix_start,
        suffix_bound_hash,
        forced_cells,
        suffix_action_workspace,
        suffix_best_workspace,
        suffix_prefix_workspace,
        suffix_sort_workspace,
        suffix_workspace,
        suffix_digest_payload_peak,
    ) = _screen_suffixes_streaming(
        problem,
        code_budget=code_budget,
        chunk_group_size=chunk_group_size,
        best=best,
        group_min=dual_summary.group_min,
        incumbent=frozen,
        improvement_epsilon=improvement_epsilon,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )
    chunk_action_workspace = max(profile_action_workspace, suffix_action_workspace)
    chunk_best_workspace = max(profile_best_workspace, suffix_best_workspace)
    chunk_prefix_workspace = max(profile_prefix_workspace, suffix_prefix_workspace)
    chunk_sort_workspace = max(profile_sort_workspace, suffix_sort_workspace)
    chunk_suffix_workspace = suffix_workspace
    chunk_peak = max(
        profile_action_workspace + profile_best_workspace + profile_prefix_workspace + profile_sort_workspace + profile_digest_payload_peak,
        suffix_action_workspace
        + suffix_best_workspace
        + suffix_prefix_workspace
        + suffix_sort_workspace
        + suffix_workspace
        + suffix_digest_payload_peak,
    )
    raw_negative_event_count = int(np.sum(raw_negative_len))
    full_prefix_relevant_event_count = int(np.sum(full_prefix_len))
    budget_cap_reduction = int(raw_negative_event_count - full_prefix_relevant_event_count)
    suffix_reduction = int(full_prefix_relevant_event_count - np.sum(kept))
    raw_adapter_reduction = int(raw_negative_event_count - np.sum(kept))
    if certified_skip:
        decision: Decision = "certified_skip"
        reason = "prefix_exact_lower_bound_excludes_any_strict_incumbent_improvement"
    elif suffix_reduction > 0:
        decision = "certified_reduce"
        reason = "forced_suffix_bound_reduces_full_prefix_relevant_events_after_incumbent_protection"
    else:
        decision = "no_claim_fallback"
        reason = "no_suffix_certificate_reduces_the_full_prefix_relevant_menu"
    pass_accounting = {
        "source_validation_pass_count": 1,
        "source_hash_pass_count": 1,
        "profile_dual_pass_count": 1,
        "forced_suffix_pass_count": 1,
        "factorize_sort_pass_count": 2,
        "total_source_read_pass_count": 4,
    }
    cell_accounting = {
        "dual_prefix_cell_visits": len(dual_grid) * full_prefix_relevant_event_count + len(dual_grid) * group_count * 2,
        "forced_prefix_cell_visits": full_prefix_relevant_event_count + group_count * 2,
        "forced_suffix_bound_count": full_prefix_relevant_event_count + group_count * 2,
    }
    byte_accounting = {
        "source_reused_bytes": _source_tensor_bytes(problem),
        "source_validation_input_bytes": _source_tensor_bytes(problem),
        "source_hash_input_bytes": _source_hash_input_bytes(source_digest),
        "input_copy_bytes": problem.input_copy_bytes,
        "chunk_action_workspace_bytes": chunk_action_workspace,
        "chunk_best_event_workspace_bytes": chunk_best_workspace,
        "chunk_prefix_workspace_bytes": chunk_prefix_workspace,
        "chunk_sort_workspace_bytes": chunk_sort_workspace,
        "chunk_suffix_workspace_bytes": chunk_suffix_workspace,
        "profile_digest_payload_peak_bytes": profile_digest_payload_peak,
        "suffix_digest_payload_peak_bytes": suffix_digest_payload_peak,
        "global_summary_bytes": int(global_summary_bytes),
        "auxiliary_numeric_persistent_bytes": int(
            kept.nbytes
            + pre_incumbent.nbytes
            + suffix_start.nbytes
            + full_prefix_len.nbytes
            + raw_negative_len.nbytes
            + dual_summary.group_min.nbytes
        ),
        "chunk_peak_workspace_bytes": int(chunk_peak),
        "event_identity_payload_bytes": 0,
    }
    hash_payload_bytes = len(_normal_json(pass_accounting).encode("utf-8")) + len(_normal_json(cell_accounting).encode("utf-8")) + len(
        _normal_json(byte_accounting).encode("utf-8")
    )
    byte_accounting["hash_payload_bytes"] = hash_payload_bytes
    byte_accounting["auxiliary_persistent_bytes"] = int(
        byte_accounting["auxiliary_numeric_persistent_bytes"] + byte_accounting["hash_payload_bytes"]
    )
    unsigned = PrefixExactScreeningCertificate(
        version=VERSION,
        decision=decision,
        reason=reason,
        source_problem_hash=source_problem_hash,
        source_tensor_hash=source_hash,
        profile_digest_hash=profile_digest_hash,
        dual_grid_hash=_sha256_json(dual_grid),
        frozen_incumbent_hash=_sha256_json(dataclasses.asdict(frozen)),
        kept_count_hash=_sha256_json(kept.tolist()),
        suffix_bound_hash=suffix_bound_hash,
        pass_accounting_hash=_sha256_json(pass_accounting),
        cell_accounting_hash=_sha256_json(cell_accounting),
        byte_accounting_hash=_sha256_json(byte_accounting),
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        audit_tolerance=audit_tolerance,
        improvement_epsilon=improvement_epsilon,
        chunk_group_size=chunk_group_size,
        dual_grid=dual_grid,
        best_dual=best,
        frozen_incumbent=frozen,
        group_count=group_count,
        coordinate_count=coordinate_count,
        raw_negative_event_count=raw_negative_event_count,
        full_prefix_relevant_event_count=full_prefix_relevant_event_count,
        budget_cap_deterministic_reduction_count=budget_cap_reduction,
        suffix_certificate_reduction_count=suffix_reduction,
        raw_adapter_total_reduction_count=raw_adapter_reduction,
        kept_event_count=_tuple_int_matrix(kept),
        certified_suffix_start_length=_tuple_int_matrix(suffix_start),
        pre_incumbent_keep_count=_tuple_int_matrix(pre_incumbent),
        full_prefix_len=_tuple_int_matrix(full_prefix_len),
        raw_negative_len=_tuple_int_matrix(raw_negative_len),
        source_validation_pass_count=1,
        source_validation_input_bytes=int(byte_accounting["source_validation_input_bytes"]),
        input_copy_bytes=int(byte_accounting["input_copy_bytes"]),
        source_hash_pass_count=1,
        profile_dual_pass_count=1,
        forced_suffix_pass_count=1,
        factorize_sort_pass_count=2,
        total_source_read_pass_count=4,
        total_input_pass_count=4,
        dual_prefix_cell_visits=int(cell_accounting["dual_prefix_cell_visits"]),
        forced_prefix_cell_visits=int(cell_accounting["forced_prefix_cell_visits"]),
        forced_suffix_bound_count=int(cell_accounting["forced_suffix_bound_count"]),
        candidate_object_count=0,
        transient_python_event_row_count=0,
        source_reused_bytes=int(byte_accounting["source_reused_bytes"]),
        chunk_action_workspace_bytes=int(byte_accounting["chunk_action_workspace_bytes"]),
        chunk_best_event_workspace_bytes=int(byte_accounting["chunk_best_event_workspace_bytes"]),
        chunk_prefix_workspace_bytes=int(byte_accounting["chunk_prefix_workspace_bytes"]),
        chunk_sort_workspace_bytes=int(byte_accounting["chunk_sort_workspace_bytes"]),
        chunk_suffix_workspace_bytes=int(byte_accounting["chunk_suffix_workspace_bytes"]),
        profile_digest_payload_peak_bytes=int(byte_accounting["profile_digest_payload_peak_bytes"]),
        suffix_digest_payload_peak_bytes=int(byte_accounting["suffix_digest_payload_peak_bytes"]),
        global_summary_bytes=int(byte_accounting["global_summary_bytes"]),
        auxiliary_numeric_persistent_bytes=int(byte_accounting["auxiliary_numeric_persistent_bytes"]),
        hash_payload_bytes=int(byte_accounting["hash_payload_bytes"]),
        auxiliary_persistent_bytes=int(byte_accounting["auxiliary_persistent_bytes"]),
        chunk_peak_workspace_bytes=int(byte_accounting["chunk_peak_workspace_bytes"]),
        event_identity_payload_bytes=0,
        source_hash_input_bytes=int(byte_accounting["source_hash_input_bytes"]),
        theorem_contract={
            "profile_exactness": "two-fold factorized sources reproduce one dev-best negative V17 event per coordinate/state and exact prefix profiles",
            "no_candidate_objects": "candidate_object_count excludes PhysicalEvent/FoldGroup/LocalOption objects; transient_python_event_row_count is separately zero",
            "dual_grid_policy": "caller supplies explicit finite non-negative tuple grid of length 1..8; order is certificate-bound",
            "reduction_semantics": "budget cap reduction is reported separately; certified_reduce requires post-cap suffix reduction after incumbent protection",
            "workspace_accounting": "persistent bytes, workspace peak bytes, and digest transient payload peak bytes are separated; Python interpreter/container overhead is not included",
            "fallback_safety": "no certificate means kept_event_count equals full_prefix_len and full exact V17 may run unchanged",
        },
        decision_hash="",
        certificate_hash="",
    )
    with_decision = dataclasses.replace(unsigned, decision_hash=_decision_hash(unsigned))
    return dataclasses.replace(with_decision, certificate_hash=_certificate_hash(with_decision))


def _certificate_from_mapping(payload: Mapping[str, Any]) -> PrefixExactScreeningCertificate:
    best = PrefixDualPoint(**payload["best_dual"])
    frozen = FrozenIncumbent(**payload["frozen_incumbent"])
    return PrefixExactScreeningCertificate(
        **{
            **payload,
            "dual_grid": tuple(tuple(float(x) for x in point) for point in payload["dual_grid"]),
            "best_dual": best,
            "frozen_incumbent": frozen,
            "kept_event_count": tuple(tuple(int(x) for x in row) for row in payload["kept_event_count"]),
            "certified_suffix_start_length": tuple(tuple(int(x) for x in row) for row in payload["certified_suffix_start_length"]),
            "pre_incumbent_keep_count": tuple(tuple(int(x) for x in row) for row in payload["pre_incumbent_keep_count"]),
            "full_prefix_len": tuple(tuple(int(x) for x in row) for row in payload["full_prefix_len"]),
            "raw_negative_len": tuple(tuple(int(x) for x in row) for row in payload["raw_negative_len"]),
        }
    )


def validate_prefix_exact_candidate_free_screening_certificate(
    certificate: PrefixExactScreeningCertificate | Mapping[str, Any],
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
) -> PrefixExactScreeningCertificate:
    observed = _certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision_hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate_hash mismatch")
    rebuilt = solve_prefix_exact_candidate_free_screening(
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
        frozen_incumbent=observed.frozen_incumbent,
        dual_grid=observed.dual_grid,
        audit_tolerance=observed.audit_tolerance,
        improvement_epsilon=observed.improvement_epsilon,
        chunk_group_size=observed.chunk_group_size,
    )
    if dataclasses.asdict(rebuilt) != dataclasses.asdict(observed):
        raise ValueError("certificate does not match independent rebuild from factorized sources")
    return observed
