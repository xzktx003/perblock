"""Pure-CPU math core for AQCT root-lattice code transport.

The routines in this file deliberately operate on small Python scalars and
lists.  They are intended for deterministic candidate scoring, feasibility
checks, and unit tests before any model/GPU integration is considered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence
import math
import struct


Coordinate = tuple[str, int, int, int]


@dataclass(frozen=True)
class TransportCandidate:
    """Serializable AQCT transport candidate.

    A candidate moves one integer code unit between two coordinates in the same
    root-lattice row/group.  ``fold_linear`` and ``fold_lowrank_features`` define
    the fold-wise RC-AQCT shrinkage objective

        Q_alpha,f(S) = sum_i g_f(i)
            + (1 / (2 R)) sum_i ||v_f(i)||_2^2
            + (alpha / R) sum_{i<j} <v_f(i), v_f(j)>,

    where ``R`` is the shared low-rank feature dimension and alpha is in [0, 1].
    Alpha 0 is the diagonal objective; alpha 1 is the full interaction objective.

    The low-rank square is what makes pair interactions explicit while keeping
    the core easy to audit with exhaustive tests.
    """

    id: str
    coord_a: Coordinate
    coord_b: Coordinate
    direction_a: int
    direction_b: int
    conflict_keys: tuple[str, ...]
    fold_linear: tuple[float, ...]
    fold_lowrank_features: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "coord_a": list(self.coord_a),
            "coord_b": list(self.coord_b),
            "direction_a": self.direction_a,
            "direction_b": self.direction_b,
            "conflict_keys": list(self.conflict_keys),
            "fold_linear": list(self.fold_linear),
            "fold_lowrank_features": [list(row) for row in self.fold_lowrank_features],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransportCandidate":
        return cls(
            id=str(data["id"]),
            coord_a=_parse_coordinate(data["coord_a"]),
            coord_b=_parse_coordinate(data["coord_b"]),
            direction_a=int(data["direction_a"]),
            direction_b=int(data["direction_b"]),
            conflict_keys=tuple(str(item) for item in data.get("conflict_keys", ())),
            fold_linear=tuple(float(item) for item in data["fold_linear"]),
            fold_lowrank_features=tuple(
                tuple(float(value) for value in row) for row in data["fold_lowrank_features"]
            ),
        )


def _parse_coordinate(value: Sequence[Any]) -> Coordinate:
    if len(value) != 4:
        raise ValueError("coordinate must have four fields: module, row, group, column")
    return (str(value[0]), int(value[1]), int(value[2]), int(value[3]))


def validate_transport_candidate(
    candidate: TransportCandidate,
    *,
    code_values: Mapping[Coordinate, int] | None = None,
    code_min: int = 0,
    code_max: int = 7,
) -> None:
    """Validate local root-lattice/code invariants for one candidate.

    Checks are intentionally strict: unit ±1 moves, same module/row/group,
    integer code conservation, optional post-move box legality, and fold feature
    shape consistency.
    """

    if candidate.direction_a not in (-1, 1) or candidate.direction_b not in (-1, 1):
        raise ValueError("directions must be unit ±1 moves")
    if candidate.direction_a + candidate.direction_b != 0:
        raise ValueError("integer code sum must be conserved")
    module_a, row_a, group_a, _col_a = candidate.coord_a
    module_b, row_b, group_b, _col_b = candidate.coord_b
    if module_a != module_b:
        raise ValueError("candidate coordinates must be in the same module")
    if row_a != row_b:
        raise ValueError("candidate coordinates must be in the same row")
    if group_a != group_b:
        raise ValueError("candidate coordinates must be in the same group")
    if candidate.coord_a == candidate.coord_b:
        raise ValueError("transport endpoints must be distinct coordinates")
    if not candidate.fold_linear:
        raise ValueError("candidate must contain at least one fold")
    if len(candidate.fold_linear) != len(candidate.fold_lowrank_features):
        raise ValueError("fold_linear and fold_lowrank_features must have equal fold counts")
    feature_dim = len(candidate.fold_lowrank_features[0])
    if feature_dim == 0:
        raise ValueError("low-rank feature vectors must be nonempty")
    for features in candidate.fold_lowrank_features:
        if len(features) != feature_dim:
            raise ValueError("all fold low-rank feature vectors must share one dimension")
    values = [*candidate.fold_linear, *(value for row in candidate.fold_lowrank_features for value in row)]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("transport scores and features must be finite")
    if code_values is not None:
        for coord, direction in (
            (candidate.coord_a, candidate.direction_a),
            (candidate.coord_b, candidate.direction_b),
        ):
            if coord not in code_values:
                raise ValueError(f"missing code value for coordinate {coord!r}")
            value = code_values[coord]
            if int(value) != value:
                raise ValueError("code values must be integers")
            moved = int(value) + direction
            if moved < code_min or moved > code_max:
                raise ValueError("post-move code violates box legality")


def validate_transport_candidates(
    candidates: Iterable[TransportCandidate],
    *,
    code_values: Mapping[Coordinate, int] | None = None,
    code_min: int = 0,
    code_max: int = 7,
) -> None:
    fold_count: int | None = None
    feature_dim: int | None = None
    ids: set[str] = set()
    for candidate in candidates:
        if candidate.id in ids:
            raise ValueError(f"duplicate candidate id {candidate.id!r}")
        ids.add(candidate.id)
        validate_transport_candidate(candidate, code_values=code_values, code_min=code_min, code_max=code_max)
        if fold_count is None:
            fold_count = len(candidate.fold_linear)
            feature_dim = len(candidate.fold_lowrank_features[0])
        elif len(candidate.fold_linear) != fold_count or len(candidate.fold_lowrank_features[0]) != feature_dim:
            raise ValueError("all candidates must share fold count and low-rank feature dimension")


def fold_objectives(candidates: Sequence[TransportCandidate], *, alpha: float = 1.0) -> list[float]:
    """Return complete fold-wise RC-AQCT Q_alpha values for a selected set."""

    _validate_alpha(alpha)
    if not candidates:
        return []
    fold_count = len(candidates[0].fold_linear)
    feature_dim = len(candidates[0].fold_lowrank_features[0])
    totals = [0.0 for _ in range(fold_count)]
    feature_sums = [[0.0 for _ in range(feature_dim)] for _ in range(fold_count)]
    diagonal_norms = [0.0 for _ in range(fold_count)]
    for candidate in candidates:
        _require_same_shape(candidate, fold_count, feature_dim)
        for fold in range(fold_count):
            totals[fold] += candidate.fold_linear[fold]
            diagonal_norms[fold] += _squared_norm(candidate.fold_lowrank_features[fold])
            for idx, value in enumerate(candidate.fold_lowrank_features[fold]):
                feature_sums[fold][idx] += value
    quadratic_scale = 0.5 / feature_dim
    return [
        totals[fold]
        + quadratic_scale
        * (alpha * _squared_norm(feature_sums[fold]) + (1.0 - alpha) * diagonal_norms[fold])
        for fold in range(fold_count)
    ]


def objective_value(candidates: Sequence[TransportCandidate], *, alpha: float = 1.0) -> float:
    """Robust objective: max complete Q over folds."""

    if not candidates:
        return 0.0
    return max(fold_objectives(candidates, alpha=alpha))


def conditional_marginal(
    selected: Sequence[TransportCandidate],
    candidate: TransportCandidate,
    *,
    mode: str = "interaction",
    alpha: float = 1.0,
) -> list[float]:
    """Fold-wise marginal of adding ``candidate`` to ``selected``.

    ``interaction`` uses alpha=1 full conditional low-rank cross terms,
    ``diagonal`` uses alpha=0, ``shrinkage`` uses the provided alpha in [0, 1],
    and ``linear`` keeps only the fold-linear part.
    """

    if mode not in {"interaction", "diagonal", "linear", "shrinkage", "reliability"}:
        raise ValueError("mode must be one of interaction, diagonal, linear, shrinkage, reliability")
    if mode == "reliability" and len(candidate.fold_linear) != 2:
        raise ValueError("reliability policy requires exactly two folds")
    if mode == "interaction":
        effective_alpha = 1.0
    elif mode == "diagonal":
        effective_alpha = 0.0
    elif mode == "reliability":
        effective_alpha = 1.0
    else:
        effective_alpha = alpha
    if mode != "linear":
        _validate_alpha(effective_alpha)
    fold_count = len(candidate.fold_linear)
    feature_dim = len(candidate.fold_lowrank_features[0])
    if feature_dim == 0:
        raise ValueError("low-rank feature vectors must be nonempty")
    quadratic_scale = 0.5 / feature_dim
    sums = [[0.0 for _ in range(feature_dim)] for _ in range(fold_count)]
    for item in selected:
        _require_same_shape(item, fold_count, feature_dim)
        for fold in range(fold_count):
            for idx, value in enumerate(item.fold_lowrank_features[fold]):
                sums[fold][idx] += value
    reliability_cross_terms = [
        _dot(sums[idx], candidate.fold_lowrank_features[idx]) / feature_dim
        for idx in range(fold_count)
    ]
    reliability = reliability_weight(reliability_cross_terms) if mode == "reliability" else None
    result: list[float] = []
    for fold in range(fold_count):
        linear = candidate.fold_linear[fold]
        if mode == "linear":
            result.append(linear)
        else:
            cross = _dot(sums[fold], candidate.fold_lowrank_features[fold])
            if mode == "reliability":
                result.append(
                    linear
                    + quadratic_scale * _squared_norm(candidate.fold_lowrank_features[fold])
                    + reliability * reliability_cross_terms[fold]
                )
                continue
            result.append(
                linear
                + quadratic_scale * _squared_norm(candidate.fold_lowrank_features[fold])
                + (effective_alpha / feature_dim) * cross
            )
    return result


def greedy_transport_selection(
    candidates: Sequence[TransportCandidate],
    *,
    budget: int,
    mode: str = "interaction",
    alpha: float = 1.0,
    row_conflict: bool = False,
    enforce_coordinate_conflict: bool = True,
    validate: bool = True,
) -> dict[str, Any]:
    """Deterministic robust greedy selection.

    At each step, feasible candidates are considered in stable ``id`` order.
    Interaction and shrinkage modes choose the candidate that minimizes the max
    fold objective after insertion.  Diagonal and linear modes choose by their
    corresponding predicted robust marginal.  Every step reports complete
    fold objectives under the mode's effective objective.

    ``reliability`` is a state-dependent policy over two folds.  It records the
    policy cross terms and shrinkage weight, but is not an integrable objective
    and is not a Hessian estimator.
    """

    if budget < 0:
        raise ValueError("budget must be non-negative")
    if mode not in {"interaction", "diagonal", "linear", "shrinkage", "reliability"}:
        raise ValueError("mode must be one of interaction, diagonal, linear, shrinkage, reliability")
    if mode == "interaction":
        effective_alpha = 1.0
    elif mode == "diagonal":
        effective_alpha = 0.0
    elif mode == "reliability":
        effective_alpha = 1.0
    else:
        effective_alpha = alpha
    if mode != "linear":
        _validate_alpha(effective_alpha)
    ordered = sorted(candidates, key=lambda item: item.id)
    if validate:
        validate_transport_candidates(ordered)
    selected: list[TransportCandidate] = []
    used_conflict_keys: set[str] = set()
    used_coordinates: set[Coordinate] = set()
    used_rows: set[tuple[str, int]] = set()
    remaining = list(ordered)
    steps: list[dict[str, Any]] = []
    fold_count = len(ordered[0].fold_linear) if ordered else 0
    if mode == "reliability" and fold_count != 2:
        raise ValueError("reliability policy requires exactly two folds")
    feature_dim = len(ordered[0].fold_lowrank_features[0]) if ordered else 0
    current_features = [[0.0 for _ in range(feature_dim)] for _ in range(fold_count)]
    current_fold_objectives = [0.0 for _ in range(fold_count)]
    current_objective = 0.0
    quadratic_scale = 0.5 / feature_dim if feature_dim else 0.0

    while len(selected) < budget:
        feasible = [
            candidate
            for candidate in remaining
            if _is_feasible(
                candidate,
                used_conflict_keys=used_conflict_keys,
                used_coordinates=used_coordinates,
                used_rows=used_rows,
                row_conflict=row_conflict,
                enforce_coordinate_conflict=enforce_coordinate_conflict,
            )
        ]
        if not feasible:
            break
        scored: list[
            tuple[
                tuple[float, str],
                TransportCandidate,
                list[float],
                list[float],
                float,
                float | None,
                list[float] | None,
            ]
        ] = []
        for candidate in feasible:
            predicted = []
            interaction_marginal = []
            cross_terms = [
                _dot(current_features[fold], candidate.fold_lowrank_features[fold]) / feature_dim
                for fold in range(fold_count)
            ]
            candidate_reliability = reliability_weight(cross_terms) if mode == "reliability" else None
            for fold in range(fold_count):
                features = candidate.fold_lowrank_features[fold]
                diagonal_norm = _squared_norm(features)
                diagonal = quadratic_scale * diagonal_norm
                if mode == "reliability":
                    cross = candidate_reliability * cross_terms[fold]
                else:
                    cross = (effective_alpha / feature_dim) * _dot(current_features[fold], features)
                full_delta = candidate.fold_linear[fold] + diagonal + cross
                interaction_marginal.append(full_delta)
                if mode == "interaction":
                    predicted.append(full_delta)
                elif mode == "shrinkage":
                    predicted.append(full_delta)
                elif mode == "reliability":
                    predicted.append(full_delta)
                elif mode == "diagonal":
                    predicted.append(candidate.fold_linear[fold] + diagonal)
                else:
                    predicted.append(candidate.fold_linear[fold])
            full_folds = [
                current_fold_objectives[fold] + interaction_marginal[fold]
                for fold in range(fold_count)
            ]
            full_robust = max(full_folds)
            if mode in {"interaction", "shrinkage"}:
                score = full_robust
            elif mode == "reliability":
                score = full_robust
            else:
                score = max(predicted)
            scored.append(
                (
                    (score, candidate.id),
                    candidate,
                    predicted,
                    full_folds,
                    full_robust,
                    candidate_reliability,
                    cross_terms if mode == "reliability" else None,
                )
            )
        (
            _key,
            chosen,
            predicted,
            full_folds,
            full_robust,
            chosen_reliability,
            chosen_cross_terms,
        ) = min(scored, key=lambda item: item[0])
        selected.append(chosen)
        remaining = [candidate for candidate in remaining if candidate.id != chosen.id]
        used_conflict_keys.update(chosen.conflict_keys)
        used_coordinates.update((chosen.coord_a, chosen.coord_b))
        used_rows.add((chosen.coord_a[0], chosen.coord_a[1]))
        for fold in range(fold_count):
            for index, value in enumerate(chosen.fold_lowrank_features[fold]):
                current_features[fold][index] += value
        step = {
            "id": chosen.id,
            "predicted_marginal": predicted,
            "predicted_robust_marginal": max(predicted) if predicted else 0.0,
            "fold_objectives": full_folds,
            "robust_objective": full_robust,
            "actual_robust_delta": full_robust - current_objective,
        }
        if mode == "reliability":
            step["reliability_weight"] = chosen_reliability
            step["cross_terms"] = chosen_cross_terms
        steps.append(step)
        current_objective = full_robust
        current_fold_objectives = full_folds

    return {
        "mode": mode,
        "alpha": effective_alpha,
        "budget": budget,
        "selected_ids": [candidate.id for candidate in selected],
        "selected": [candidate.to_dict() for candidate in selected],
        "steps": steps,
        "fold_objectives": current_fold_objectives,
        "robust_objective": current_objective,
        "exhausted_budget": len(selected) == budget,
    }


def verify_bf16_actual_delta_exact_zero(
    before: Any,
    after: Any,
    *,
    to_bf16: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Verify that a candidate has exact zero realized BF16 delta.

    The caller supplies CPU values and, optionally, a conversion hook.  For
    built-in scalars/lists this file provides a dependency-free BF16 rounder; if
    tensors are passed, use ``to_bf16=lambda x: x.to(torch.bfloat16).cpu()`` from
    the call site to keep this core free of GPU assumptions.
    """

    convert = _to_builtin_bf16 if to_bf16 is None else to_bf16
    before_bf16 = convert(before)
    after_bf16 = convert(after)
    exact = _nested_equal(before_bf16, after_bf16)
    return {"exact_zero": exact, "before_bf16": before_bf16, "after_bf16": after_bf16}


def _is_feasible(
    candidate: TransportCandidate,
    *,
    used_conflict_keys: set[str],
    used_coordinates: set[Coordinate],
    used_rows: set[tuple[str, int]],
    row_conflict: bool,
    enforce_coordinate_conflict: bool,
) -> bool:
    if used_conflict_keys.intersection(candidate.conflict_keys):
        return False
    if enforce_coordinate_conflict and ({candidate.coord_a, candidate.coord_b} & used_coordinates):
        return False
    if row_conflict and (candidate.coord_a[0], candidate.coord_a[1]) in used_rows:
        return False
    return True


def reliability_weight(cross_terms: Sequence[float]) -> float:
    """Two-fold reliability shrinkage weight for policy-level cross terms."""

    if len(cross_terms) != 2:
        raise ValueError("reliability weight requires exactly two folds")
    c0 = float(cross_terms[0])
    c1 = float(cross_terms[1])
    if not math.isfinite(c0) or not math.isfinite(c1):
        raise ValueError("reliability cross terms must be finite")
    if c0 * c1 <= 0.0:
        return 0.0
    mu = 0.5 * (c0 + c1)
    se_proxy = 0.5 * abs(c0 - c1)
    denominator = mu * mu + se_proxy * se_proxy
    if denominator == 0.0:
        return 0.0
    return (mu * mu) / denominator


def _validate_alpha(alpha: float) -> None:
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")


def _require_same_shape(candidate: TransportCandidate, fold_count: int, feature_dim: int) -> None:
    if len(candidate.fold_linear) != fold_count or len(candidate.fold_lowrank_features) != fold_count:
        raise ValueError("fold count mismatch")
    if any(len(features) != feature_dim for features in candidate.fold_lowrank_features):
        raise ValueError("low-rank feature dimension mismatch")


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _squared_norm(values: Sequence[float]) -> float:
    return sum(value * value for value in values)


def _to_builtin_bf16(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_builtin_bf16(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin_bf16(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return _round_float_to_bf16(float(value))
    raise TypeError("provide to_bf16 hook for non-scalar/non-list values")


def _round_float_to_bf16(value: float) -> float:
    if not math.isfinite(value) or value == 0.0:
        return value
    packed = int.from_bytes(struct.pack(">f", float(value)), "big")
    lsb = (packed >> 16) & 1
    rounded = packed + 0x7FFF + lsb
    bf16_as_f32 = rounded & 0xFFFF0000
    return struct.unpack(">f", bf16_as_f32.to_bytes(4, "big"))[0]


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_nested_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right))
    return left == right
