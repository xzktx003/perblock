from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from research_propagation.pcqr_v21_prefix_exact_candidate_free_screening import (  # type: ignore[import-untyped]
    FrozenIncumbent,
    _LaneProfile,
    _group_slices,
    _problem_shape,
    _profiles_for_slice,
    _validate_problem,
    source_problem_hash_from_inputs,
)


VERSION = "pcqr_v23_gap_safe_option_acquisition_v4_directed_intervals"


@dataclass(frozen=True)
class GapSafeOptionAcquisitionCertificate:
    version: str
    source_problem_hash: str
    dual_grid_hash: str
    frozen_incumbent_hash: str
    kept_mask_hash: str
    lower_bound_hash: str
    code_budget: int
    scale_budget: int
    audit_threshold: float
    improvement_epsilon: float
    group_count: int
    raw_option_count: int
    protected_incumbent_option_count: int
    safely_deleted_option_count: int
    kept_option_count: int
    dual_point_count: int
    interval_width_max: float
    inactive_dual_point_count: int
    candidate_object_count: int
    profile_cell_count: int
    dual_cell_visits: int
    source_reused_bytes: int
    auxiliary_numeric_bytes: int
    profile_workspace_peak_bytes: int
    packed_certificate_bytes: int
    kept_mask_packed_hex: str
    lane_offsets_u64_hex: str
    theorem_contract: Mapping[str, Any]
    certificate_hash: str

    def is_kept_option(self, group_index: int, state_index: int, prefix_index: int) -> bool:
        """Read one option bit without expanding the packed certificate."""

        if group_index < 0 or group_index >= self.group_count:
            raise IndexError("group_index is outside the certificate")
        if state_index not in (0, 1):
            raise IndexError("state_index must be 0 or 1")
        if prefix_index < 0:
            raise IndexError("prefix_index must be non-negative")
        lane_index = group_index * 2 + state_index
        offset_hex_start = lane_index * 16
        start = int.from_bytes(
            bytes.fromhex(self.lane_offsets_u64_hex[offset_hex_start : offset_hex_start + 16]), "little"
        )
        stop = int.from_bytes(
            bytes.fromhex(self.lane_offsets_u64_hex[offset_hex_start + 16 : offset_hex_start + 32]), "little"
        )
        if prefix_index >= stop - start:
            raise IndexError("prefix_index is outside the option lane")
        absolute_index = int(start) + prefix_index
        byte_value = int(self.kept_mask_packed_hex[2 * (absolute_index // 8) : 2 * (absolute_index // 8 + 1)], 16)
        return bool(byte_value & (1 << (absolute_index % 8)))


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _as_dual_grid(values: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    if not values:
        raise ValueError("dual_grid must be non-empty")
    grid = []
    for point in values:
        if len(point) != 3:
            raise ValueError("each dual point must have three entries")
        lam, mu, nu = (float(point[0]), float(point[1]), float(point[2]))
        if not all(math.isfinite(x) and x >= 0.0 for x in (lam, mu, nu)):
            raise ValueError("dual multipliers must be finite and non-negative")
        grid.append((lam, mu, nu))
    return tuple(grid)


def _source_bytes(problem: Any) -> int:
    total = 0
    # dataclasses.astuple recursively copies ndarrays; inspect fields directly
    # so memory accounting itself does not allocate a second input-sized copy.
    for field in dataclasses.fields(problem):
        value = getattr(problem, field.name)
        if isinstance(value, np.ndarray):
            total += int(value.nbytes)
    return total


def _dual_value_interval(
    profile: _LaneProfile,
    *,
    state_index: int,
    code_indices: npt.NDArray[np.float64],
    dual_point: tuple[float, float, float],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    lam, mu, nu = dual_point
    direction_down = np.float64(-np.inf)
    direction_up = np.float64(np.inf)
    scale_count = int(state_index == 1)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        code_product = lam * code_indices
        scale_product = mu * scale_count
        audit_product = nu * profile.audit_prefix
        code_lower = np.nextafter(code_product, direction_down)
        code_upper = np.nextafter(code_product, direction_up)
        scale_lower = np.nextafter(scale_product, direction_down)
        scale_upper = np.nextafter(scale_product, direction_up)
        audit_lower = np.nextafter(audit_product, direction_down)
        audit_upper = np.nextafter(audit_product, direction_up)

        lower = np.nextafter(profile.dev_prefix + code_lower, direction_down)
        lower = np.nextafter(lower + scale_lower, direction_down)
        lower = np.nextafter(lower + audit_lower, direction_down)
        upper = np.nextafter(profile.dev_prefix + code_upper, direction_up)
        upper = np.nextafter(upper + scale_upper, direction_up)
        upper = np.nextafter(upper + audit_upper, direction_up)
    return lower, upper


def _directed_penalty_interval(
    dual_point: tuple[float, float, float],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> tuple[float, float]:
    lam, mu, nu = dual_point
    products = (
        (lam, float(code_budget)),
        (mu, float(scale_budget)),
        (nu, float(audit_threshold)),
    )
    lower = 0.0
    upper = 0.0
    for left, right in products:
        product = left * right
        product_lower = math.nextafter(product, -math.inf)
        product_upper = math.nextafter(product, math.inf)
        lower = math.nextafter(lower + product_lower, -math.inf)
        upper = math.nextafter(upper + product_upper, math.inf)
    return lower, upper


def _append_packed_bits(buffer: bytearray, option_offset: int, mask: npt.NDArray[np.bool_]) -> None:
    """Append little-bit-order booleans into one global bitstream."""

    if mask.size == 0:
        return
    packed = np.packbits(mask, bitorder="little")
    destination = np.frombuffer(buffer, dtype=np.uint8)
    first_byte = option_offset // 8
    bit_shift = option_offset % 8
    low_count = min(int(packed.size), max(0, int(destination.size) - first_byte))
    if low_count:
        destination[first_byte : first_byte + low_count] |= packed[:low_count] << bit_shift
    if bit_shift:
        carry_start = first_byte + 1
        carry_count = min(int(packed.size), max(0, int(destination.size) - carry_start))
        if carry_count:
            destination[carry_start : carry_start + carry_count] |= packed[:carry_count] >> (8 - bit_shift)


def solve_gap_safe_option_acquisition(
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
    frozen_incumbent: FrozenIncumbent,
    dual_grid: Sequence[Sequence[float]],
    event_order_keys: Any | None = None,
    improvement_epsilon: float = 1e-12,
    chunk_group_size: int = 64,
) -> GapSafeOptionAcquisitionCertificate:
    if isinstance(code_budget, bool) or not isinstance(code_budget, int) or code_budget < 0:
        raise ValueError("code_budget must be a non-negative integer")
    if isinstance(scale_budget, bool) or not isinstance(scale_budget, int) or scale_budget < 0:
        raise ValueError("scale_budget must be a non-negative integer")
    if isinstance(chunk_group_size, bool) or not isinstance(chunk_group_size, int) or chunk_group_size < 1:
        raise ValueError("chunk_group_size must be a positive integer")
    if isinstance(improvement_epsilon, bool):
        raise ValueError("improvement_epsilon must be finite and non-negative")
    try:
        improvement_epsilon = float(improvement_epsilon)
        audit_threshold = float(audit_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("improvement_epsilon and audit_threshold must be finite numbers") from exc
    if not math.isfinite(improvement_epsilon) or improvement_epsilon < 0.0:
        raise ValueError("improvement_epsilon must be finite and non-negative")
    if not math.isfinite(audit_threshold):
        raise ValueError("audit_threshold must be finite")
    grid = _as_dual_grid(dual_grid)
    code_budget = int(code_budget)
    scale_budget = int(scale_budget)
    if code_budget > (1 << 53) or scale_budget > (1 << 53):
        raise ValueError("budgets must be exactly representable as binary64 integers (<= 2^53)")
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
    source_hash = source_problem_hash_from_inputs(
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
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )
    if frozen_incumbent.source_problem_hash != source_hash:
        raise ValueError("frozen incumbent source hash does not match inputs")

    group_count, _coordinate_count = _problem_shape(problem)
    selected = np.asarray(frozen_incumbent.selected_state_mask, dtype=np.bool_)
    incumbent_prefix = np.asarray(frozen_incumbent.incumbent_prefix_len, dtype=np.int64)
    if selected.shape != (group_count, 2) or incumbent_prefix.shape != (group_count, 2):
        raise ValueError("frozen incumbent shape does not match profile groups")
    incumbent_dev_cost = float(frozen_incumbent.incumbent_dev_cost)
    if not math.isfinite(incumbent_dev_cost):
        raise ValueError("frozen incumbent development cost must be finite")
    rounded_threshold = incumbent_dev_cost - improvement_epsilon
    if not math.isfinite(rounded_threshold):
        raise ValueError("strict-improvement threshold must be finite")
    # The exact real difference of the binary64 inputs is enclosed above by
    # one representable step; this is conservative for the strict comparison.
    threshold_upper = math.nextafter(rounded_threshold, math.inf)

    # Pass 1 streams profiles and obtains outward-rounded intervals for the
    # minimum Lagrangian cost in every group. Non-finite arithmetic disables a
    # dual point; it can never authorize a deletion.
    group_min_lower = np.full((len(grid), group_count), np.inf, dtype=np.float64)
    group_min_upper = np.full((len(grid), group_count), np.inf, dtype=np.float64)
    penalty_upper = np.full(len(grid), np.inf, dtype=np.float64)
    dual_valid = np.ones(len(grid), dtype=np.bool_)
    interval_width_max = 0.0

    def observe_width(lower: npt.NDArray[np.float64] | float, upper: npt.NDArray[np.float64] | float) -> None:
        nonlocal interval_width_max
        with np.errstate(over="ignore", invalid="ignore"):
            width = np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64)
        if width.size:
            observed = float(np.max(width))
            if not math.isfinite(observed):
                observed = float(np.finfo(np.float64).max)
            interval_width_max = max(interval_width_max, max(0.0, observed))

    for point_index, dual_point in enumerate(grid):
        penalty_lo, penalty_hi = _directed_penalty_interval(
            dual_point,
            code_budget=code_budget,
            scale_budget=scale_budget,
            audit_threshold=audit_threshold,
        )
        if math.isfinite(penalty_lo) and math.isfinite(penalty_hi):
            penalty_upper[point_index] = penalty_hi
            observe_width(penalty_lo, penalty_hi)
        else:
            dual_valid[point_index] = False

    raw_count = 0
    max_lane_length = 0
    profile_workspace_peak = 0
    dual_cell_visits_pass1 = 0
    for group_slice in _group_slices(group_count, chunk_group_size):
        group_offset = group_slice.start or 0
        local_profiles, local_action, local_best, local_prefix, local_sort = _profiles_for_slice(
            problem,
            group_slice=group_slice,
            code_budget=code_budget,
        )
        profile_workspace_peak = max(
            profile_workspace_peak,
            int(local_action + local_best + local_prefix + local_sort),
        )
        for local_group, group_index in enumerate(range(group_offset, group_slice.stop or group_count)):
            for state_index, profile in enumerate(local_profiles[local_group]):
                option_count = int(profile.dev_prefix.size)
                if option_count == 0:
                    raise AssertionError("each lane must contain its zero-prefix option")
                raw_count += option_count
                max_lane_length = max(max_lane_length, option_count)
                if option_count - 1 > (1 << 53):
                    raise ValueError("option indices must be exactly representable as binary64 integers (<= 2^53)")
                code_indices = np.arange(option_count, dtype=np.float64)
                for point_index, dual_point in enumerate(grid):
                    if not dual_valid[point_index]:
                        continue
                    dual_cell_visits_pass1 += option_count
                    lower, upper = _dual_value_interval(
                        profile,
                        state_index=state_index,
                        code_indices=code_indices,
                        dual_point=dual_point,
                    )
                    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
                        dual_valid[point_index] = False
                        continue
                    observe_width(lower, upper)
                    group_min_lower[point_index, group_index] = min(
                        float(group_min_lower[point_index, group_index]), float(np.min(lower))
                    )
                    group_min_upper[point_index, group_index] = min(
                        float(group_min_upper[point_index, group_index]), float(np.min(upper))
                    )

    # Directed lower addition of the per-group minima followed by subtracting
    # the selected group's upper endpoint gives a lower bound on every other
    # group's combined contribution.
    other_groups_lower = np.full((len(grid), group_count), -math.inf, dtype=np.float64)
    for point_index in range(len(grid)):
        if not dual_valid[point_index]:
            continue
        if not (
            np.all(np.isfinite(group_min_lower[point_index])) and np.all(np.isfinite(group_min_upper[point_index]))
        ):
            dual_valid[point_index] = False
            continue
        total_lower = 0.0
        for group_index in range(group_count):
            with np.errstate(over="ignore", invalid="ignore"):
                total_lower = float(np.nextafter(total_lower + group_min_lower[point_index, group_index], -np.inf))
            if not math.isfinite(total_lower):
                dual_valid[point_index] = False
                break
        if not dual_valid[point_index]:
            continue
        for group_index in range(group_count):
            with np.errstate(over="ignore", invalid="ignore"):
                other_lower = float(np.nextafter(total_lower - group_min_upper[point_index, group_index], -np.inf))
            if not math.isfinite(other_lower):
                dual_valid[point_index] = False
                break
            other_groups_lower[point_index, group_index] = other_lower
            observe_width(
                group_min_lower[point_index, group_index],
                group_min_upper[point_index, group_index],
            )
        if not dual_valid[point_index]:
            other_groups_lower[point_index].fill(-math.inf)

    # The certificate stores a compact global bitstream and lane offsets, not
    # Python bool/float objects for every option. Bounds are streamed into a
    # digest so the evidence remains auditable without retaining all values.
    lane_count = group_count * 2
    packed_mask = bytearray((raw_count + 7) // 8)
    lane_offsets = np.zeros(lane_count + 1, dtype="<u8")
    lower_bound_digest = hashlib.sha256()
    lower_bound_digest.update(b"pcqr-v23-fixed-option-lower-bounds-f64le-v1\0")
    option_offset = 0
    lane_index = 0
    deleted = 0
    protected_count = 0
    kept_count = 0
    dual_cell_visits_pass2 = 0
    for group_slice in _group_slices(group_count, chunk_group_size):
        group_offset = group_slice.start or 0
        local_profiles, local_action, local_best, local_prefix, local_sort = _profiles_for_slice(
            problem,
            group_slice=group_slice,
            code_budget=code_budget,
        )
        profile_workspace_peak = max(
            profile_workspace_peak,
            int(local_action + local_best + local_prefix + local_sort),
        )
        for local_group, group_index in enumerate(range(group_offset, group_slice.stop or group_count)):
            for state_index, profile in enumerate(local_profiles[local_group]):
                option_count = int(profile.dev_prefix.size)
                code_indices = np.arange(option_count, dtype=np.float64)
                best_bound = np.full(option_count, -math.inf, dtype=np.float64)
                for point_index, dual_point in enumerate(grid):
                    if not dual_valid[point_index]:
                        continue
                    dual_cell_visits_pass2 += option_count
                    value_lower, _value_upper = _dual_value_interval(
                        profile,
                        state_index=state_index,
                        code_indices=code_indices,
                        dual_point=dual_point,
                    )
                    if not np.all(np.isfinite(value_lower)):
                        continue
                    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                        combined_lower = np.nextafter(
                            value_lower + other_groups_lower[point_index, group_index], -np.inf
                        )
                        bound_lower = np.nextafter(combined_lower - penalty_upper[point_index], -np.inf)
                    finite_bound = np.isfinite(bound_lower)
                    np.maximum(best_bound, bound_lower, out=best_bound, where=finite_bound)

                protected_lane = np.zeros(option_count, dtype=np.bool_)
                protected_lane[0] = True
                if bool(selected[group_index, state_index]):
                    protected_prefix = int(incumbent_prefix[group_index, state_index])
                    if protected_prefix < 0 or protected_prefix >= option_count:
                        raise ValueError("frozen incumbent prefix length is outside the profile")
                    protected_lane[protected_prefix] = True
                keep_lane = best_bound < threshold_upper
                keep_lane |= protected_lane
                protected_count += int(np.count_nonzero(protected_lane))
                kept_count += int(np.count_nonzero(keep_lane))
                deleted += int(option_count - np.count_nonzero(keep_lane))

                _append_packed_bits(packed_mask, option_offset, keep_lane)
                lower_bound_digest.update(struct.pack("<QQQ", group_index, state_index, option_count))
                lower_bound_digest.update(np.asarray(best_bound, dtype="<f8").tobytes(order="C"))
                option_offset += option_count
                lane_index += 1
                lane_offsets[lane_index] = option_offset

    if option_offset != raw_count or lane_index != lane_count:
        raise AssertionError("streaming profile passes disagree on lane/option counts")
    lane_offsets_bytes = lane_offsets.tobytes(order="C")
    packed_mask_bytes = bytes(packed_mask)
    kept_mask_digest = hashlib.sha256()
    kept_mask_digest.update(b"pcqr-v23-kept-mask-bitorder-little-v1\0")
    kept_mask_digest.update(lane_offsets_bytes)
    kept_mask_digest.update(packed_mask_bytes)
    packed_certificate_bytes = len(lane_offsets_bytes) + len(packed_mask_bytes)
    auxiliary_numeric_bytes = max(
        int(
            group_min_lower.nbytes
            + group_min_upper.nbytes
            + penalty_upper.nbytes
            + dual_valid.nbytes
            + profile_workspace_peak
        ),
        int(
            group_min_lower.nbytes
            + group_min_upper.nbytes
            + penalty_upper.nbytes
            + other_groups_lower.nbytes
            + dual_valid.nbytes
            + lane_offsets.nbytes
            + len(packed_mask)
            + profile_workspace_peak
            + 6 * max_lane_length * np.dtype(np.float64).itemsize
            + 2 * max_lane_length
        ),
    )
    payload_without_hash = {
        "version": VERSION,
        "source_problem_hash": source_hash,
        "dual_grid_hash": _sha256_json(grid),
        "frozen_incumbent_hash": _sha256_json(dataclasses.asdict(frozen_incumbent)),
        "kept_mask_hash": kept_mask_digest.hexdigest(),
        "lower_bound_hash": lower_bound_digest.hexdigest(),
        "code_budget": int(code_budget),
        "scale_budget": int(scale_budget),
        "audit_threshold": float(audit_threshold),
        "improvement_epsilon": float(improvement_epsilon),
        "group_count": int(group_count),
        "raw_option_count": int(raw_count),
        "protected_incumbent_option_count": int(protected_count),
        "safely_deleted_option_count": int(deleted),
        "kept_option_count": int(kept_count),
        "dual_point_count": int(len(grid)),
        "interval_width_max": float(interval_width_max),
        "inactive_dual_point_count": int(np.count_nonzero(~dual_valid)),
        "candidate_object_count": 0,
        "profile_cell_count": int(raw_count),
        "dual_cell_visits": int(dual_cell_visits_pass1 + dual_cell_visits_pass2),
        "source_reused_bytes": _source_bytes(problem),
        "auxiliary_numeric_bytes": auxiliary_numeric_bytes,
        "profile_workspace_peak_bytes": int(profile_workspace_peak),
        "packed_certificate_bytes": int(packed_certificate_bytes),
        "kept_mask_packed_hex": packed_mask_bytes.hex(),
        "lane_offsets_u64_hex": lane_offsets_bytes.hex(),
        "theorem_contract": {
            "claim": "Every deleted option has a fixed-option Lagrangian lower bound, computed with outward-directed binary64 intervals, no smaller than the exact real difference incumbent_dev_cost - improvement_epsilon.",
            "safety_scope": "preserves all strict incumbent improver routes; does not claim to preserve non-improving V17 tie routes",
            "arithmetic_contract": "Inputs in the V21 profile table, finite dual grid and audit threshold are treated as exact binary64 reals; budgets and option indices are exactly representable integers <= 2^53. Every multiply/add/subtract endpoint is expanded outward with nextafter under IEEE-754 binary64 round-to-nearest and gradual-underflow semantics. A finite dual point whose interval arithmetic becomes non-finite is disabled, so overflow can only reduce screening power. This certifies the factorized profile-table problem, not upstream profile construction or source-model loss.",
            "bound_derivation": "For each group and dual point, min(option lower endpoints) bounds that group's exact minimum from below, while min(option upper endpoints) bounds it from above. A directed lower sum of group minima minus the selected group's upper endpoint bounds all other groups. Subtracting the directed upper resource penalty yields a fixed-option lower bound; the maximum across valid dual points remains a lower bound.",
            "interval_width": "interval_width_max is diagnostic only and does not participate in the deletion decision; no heuristic roundoff allowance is used",
            "memory_contract": "profiles and dual-expanded option costs are rebuilt per group chunk; the certificate retains one packed bit per option plus compact lane offsets and streaming hashes",
            "fallback": "if no strict kept route is found downstream, return the frozen incumbent",
        },
    }
    return GapSafeOptionAcquisitionCertificate(
        **payload_without_hash,
        certificate_hash=_sha256_json(payload_without_hash),
    )


def validate_gap_safe_option_acquisition_certificate(
    certificate: Mapping[str, Any],
    **inputs: Any,
) -> GapSafeOptionAcquisitionCertificate:
    cert = GapSafeOptionAcquisitionCertificate(**certificate)
    rebuilt = solve_gap_safe_option_acquisition(**inputs)
    if dataclasses.asdict(rebuilt) != dataclasses.asdict(cert):
        raise ValueError("gap-safe option acquisition certificate mismatch")
    return rebuilt
