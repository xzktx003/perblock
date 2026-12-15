"""CPU core for Pareto-Certified Exchange AQCT (PEX-AQCT).

The module implements the preregistered software-only part of
``report/pareto_certified_exchange_aqct_protocol_20260914-223000.md``:

* build a deterministic 128-transport robust Linear base solution;
* perform at most 16 one-for-one exchanges;
* accept an exchange only when both construction folds strictly improve under
  ``Q_f(S)=sum g + ||sum v||^2/(2R)`` by more than the float64 certificate
  tolerance;
* emit the exchange path and fixed radius-prefix selections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from research_propagation.root_lattice_code_transport import (
    TransportCandidate,
    validate_transport_candidates,
)


DEFAULT_BUDGET_TRANSPORTS = 128
DEFAULT_MAX_EXCHANGES = 16
PARETO_TOLERANCE = 1e-12
PREFIX_RADII = (0, 1, 2, 4, 8, 16)


@dataclass(frozen=True)
class TensorizedCandidates:
    ids: tuple[str, ...]
    candidates: tuple[TransportCandidate, ...]
    linear: torch.Tensor
    features: torch.Tensor
    feature_dim: int
    row_ids: torch.Tensor
    coord_ids: torch.Tensor


def _row_key(candidate: TransportCandidate) -> tuple[str, int]:
    return (candidate.coord_a[0], candidate.coord_a[1])


def _coordinate_keys(candidate: TransportCandidate) -> tuple[tuple[str, int, int, int], tuple[str, int, int, int]]:
    return (candidate.coord_a, candidate.coord_b)


def _require_two_folds(candidates: Sequence[TransportCandidate]) -> None:
    if not candidates:
        raise ValueError("PEX-AQCT requires at least one candidate")
    for candidate in candidates:
        if len(candidate.fold_linear) != 2:
            raise ValueError("PEX-AQCT exchange certificates require exactly two folds")


def tensorize_candidates(candidates: Sequence[TransportCandidate]) -> TensorizedCandidates:
    """Validate, sort by id, and materialize float64 tensors."""

    ordered = tuple(sorted(candidates, key=lambda item: item.id))
    _require_two_folds(ordered)
    validate_transport_candidates(ordered)
    feature_dim = len(ordered[0].fold_lowrank_features[0])
    linear = torch.tensor([candidate.fold_linear for candidate in ordered], dtype=torch.float64)
    features = torch.tensor([candidate.fold_lowrank_features for candidate in ordered], dtype=torch.float64)
    if features.shape != (len(ordered), 2, feature_dim):
        raise ValueError("candidate low-rank feature tensor has inconsistent shape")
    row_vocab = {key: idx for idx, key in enumerate(sorted({_row_key(candidate) for candidate in ordered}))}
    coord_vocab = {
        key: idx
        for idx, key in enumerate(
            sorted({coord for candidate in ordered for coord in _coordinate_keys(candidate)})
        )
    }
    row_ids = torch.tensor([row_vocab[_row_key(candidate)] for candidate in ordered], dtype=torch.long)
    coord_ids = torch.tensor(
        [[coord_vocab[coord] for coord in _coordinate_keys(candidate)] for candidate in ordered],
        dtype=torch.long,
    )
    return TensorizedCandidates(
        ids=tuple(candidate.id for candidate in ordered),
        candidates=ordered,
        linear=linear,
        features=features,
        feature_dim=feature_dim,
        row_ids=row_ids,
        coord_ids=coord_ids,
    )


def is_feasible_selection(candidates: Sequence[TransportCandidate], indices: Sequence[int]) -> bool:
    rows: set[tuple[str, int]] = set()
    coordinates: set[tuple[str, int, int, int]] = set()
    seen: set[int] = set()
    for index in indices:
        if index in seen:
            return False
        seen.add(index)
        candidate = candidates[index]
        row = _row_key(candidate)
        if row in rows:
            return False
        rows.add(row)
        for coord in _coordinate_keys(candidate):
            if coord in coordinates:
                return False
            coordinates.add(coord)
    return True


def _can_add(
    candidate: TransportCandidate,
    *,
    used_rows: set[tuple[str, int]],
    used_coordinates: set[tuple[str, int, int, int]],
) -> bool:
    if _row_key(candidate) in used_rows:
        return False
    return not any(coord in used_coordinates for coord in _coordinate_keys(candidate))


def linear_base_selection(
    candidates: Sequence[TransportCandidate],
    *,
    budget: int = DEFAULT_BUDGET_TRANSPORTS,
) -> dict[str, Any]:
    """Deterministic robust Linear greedy base solution."""

    tensorized = tensorize_candidates(candidates)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    selected: list[int] = []
    used_rows: set[tuple[str, int]] = set()
    used_coordinates: set[tuple[str, int, int, int]] = set()
    remaining = set(range(len(tensorized.candidates)))
    steps = []
    current = torch.zeros(2, dtype=torch.float64)
    while len(selected) < budget:
        feasible = [
            index
            for index in sorted(remaining, key=lambda item: tensorized.ids[item])
            if _can_add(tensorized.candidates[index], used_rows=used_rows, used_coordinates=used_coordinates)
        ]
        if not feasible:
            break
        scored = []
        for index in feasible:
            next_objectives = current + tensorized.linear[index]
            scored.append((float(torch.max(tensorized.linear[index])), tensorized.ids[index], index, next_objectives))
        _score, _id, chosen, next_objectives = min(scored, key=lambda item: (item[0], item[1]))
        selected.append(chosen)
        remaining.remove(chosen)
        current = next_objectives
        used_rows.add(_row_key(tensorized.candidates[chosen]))
        used_coordinates.update(_coordinate_keys(tensorized.candidates[chosen]))
        steps.append(
            {
                "id": tensorized.ids[chosen],
                "linear_fold_objectives": [float(value) for value in current.tolist()],
                "linear_robust_objective": float(torch.max(current)),
            }
        )
    if len(selected) != budget:
        raise ValueError("candidate pool cannot exhaust requested Linear base budget")
    return {
        "selected_indices": selected,
        "selected_ids": [tensorized.ids[index] for index in selected],
        "steps": steps,
        "exhausted_budget": True,
    }


def fold_objectives_from_indices(tensorized: TensorizedCandidates, indices: Sequence[int]) -> torch.Tensor:
    if not indices:
        return torch.zeros(2, dtype=torch.float64)
    selected = torch.tensor(list(indices), dtype=torch.long)
    linear_sum = tensorized.linear.index_select(0, selected).sum(dim=0)
    feature_sum = tensorized.features.index_select(0, selected).sum(dim=0)
    quadratic = feature_sum.square().sum(dim=1) / (2.0 * tensorized.feature_dim)
    return linear_sum + quadratic


def exchange_delta(
    tensorized: TensorizedCandidates,
    selected_indices: Sequence[int],
    out_index: int,
    in_index: int,
) -> torch.Tensor:
    """Exact float64 two-fold exchange delta under the PEX objective."""

    if out_index not in selected_indices:
        raise ValueError("out_index must be selected")
    if in_index in selected_indices:
        raise ValueError("in_index must be unselected")
    selected = torch.tensor(list(selected_indices), dtype=torch.long)
    feature_sum = tensorized.features.index_select(0, selected).sum(dim=0)
    old_norm = feature_sum.square().sum(dim=1)
    new_features = feature_sum - tensorized.features[out_index] + tensorized.features[in_index]
    new_norm = new_features.square().sum(dim=1)
    linear_delta = tensorized.linear[in_index] - tensorized.linear[out_index]
    return linear_delta + (new_norm - old_norm) / (2.0 * tensorized.feature_dim)


def direct_exchange_delta(
    tensorized: TensorizedCandidates,
    selected_indices: Sequence[int],
    out_index: int,
    in_index: int,
) -> torch.Tensor:
    before = fold_objectives_from_indices(tensorized, selected_indices)
    after_indices = [index for index in selected_indices if index != out_index]
    after_indices.append(in_index)
    after = fold_objectives_from_indices(tensorized, after_indices)
    return after - before


def is_feasible_exchange(
    candidates: Sequence[TransportCandidate],
    selected_indices: Sequence[int],
    out_index: int,
    in_index: int,
) -> bool:
    if out_index not in selected_indices or in_index in selected_indices:
        return False
    next_indices = [index for index in selected_indices if index != out_index]
    next_indices.append(in_index)
    return is_feasible_selection(candidates, next_indices)


def vectorized_exchange_deltas(
    tensorized: TensorizedCandidates,
    selected_indices: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return all B×N×2 exchange deltas and the matching feasibility mask.

    The expensive state terms are built once per greedy exchange step.  The
    formula is algebraically identical to ``exchange_delta``:

        g_j - g_i + (||V - v_i + v_j||² - ||V||²) / (2R).
    """

    selected = torch.tensor(list(selected_indices), dtype=torch.long)
    if selected.numel() == 0:
        raise ValueError("selected_indices must be nonempty")
    selected_mask = torch.zeros(len(tensorized.candidates), dtype=torch.bool)
    selected_mask[selected] = True
    feature_sum = tensorized.features.index_select(0, selected).sum(dim=0)
    out_features = tensorized.features.index_select(0, selected)
    out_linear = tensorized.linear.index_select(0, selected)
    linear_delta = tensorized.linear.unsqueeze(0) - out_linear.unsqueeze(1)
    feature_diff = tensorized.features.unsqueeze(0) - out_features.unsqueeze(1)
    diff_norm = feature_diff.square().sum(dim=-1)
    all_vdot = torch.einsum("nfr,fr->nf", tensorized.features, feature_sum)
    out_vdot = torch.einsum("bfr,fr->bf", out_features, feature_sum)
    quadratic_delta = (diff_norm + 2.0 * (all_vdot.unsqueeze(0) - out_vdot.unsqueeze(1))) / (
        2.0 * tensorized.feature_dim
    )
    deltas = linear_delta + quadratic_delta

    out_rows = tensorized.row_ids.index_select(0, selected)
    selected_rows = tensorized.row_ids.index_select(0, selected)
    row_used = torch.isin(tensorized.row_ids, selected_rows)
    row_ok = (~row_used).unsqueeze(0) | (tensorized.row_ids.unsqueeze(0) == out_rows.unsqueeze(1))

    selected_coords = tensorized.coord_ids.index_select(0, selected).reshape(-1)
    coord_used = torch.isin(tensorized.coord_ids.reshape(-1), selected_coords).reshape(-1, 2)
    out_coords = tensorized.coord_ids.index_select(0, selected)
    coord_matches_out = (
        tensorized.coord_ids.unsqueeze(0).unsqueeze(-1) == out_coords.unsqueeze(1).unsqueeze(2)
    ).any(dim=-1)
    coord_ok = ((~coord_used).unsqueeze(0) | coord_matches_out).all(dim=-1)
    feasible = row_ok & coord_ok & (~selected_mask).unsqueeze(0)
    return deltas, feasible


def best_certified_exchange(
    tensorized: TensorizedCandidates,
    selected_indices: Sequence[int],
    *,
    tolerance: float = PARETO_TOLERANCE,
) -> dict[str, Any] | None:
    selected = list(selected_indices)
    deltas, feasible = vectorized_exchange_deltas(tensorized, selected)
    max_delta = deltas.max(dim=-1).values
    certified = feasible & (max_delta < -float(tolerance))
    if not bool(certified.any()):
        return None
    masked = torch.where(certified, max_delta, torch.full_like(max_delta, float("inf")))
    best_value = torch.min(masked)
    tied = torch.nonzero(masked == best_value, as_tuple=False)
    best_out_position, best_in_index = min(
        ((int(row[0]), int(row[1])) for row in tied.tolist()),
        key=lambda pair: (tensorized.ids[selected[pair[0]]], tensorized.ids[pair[1]]),
    )
    out_index = selected[best_out_position]
    in_index = int(best_in_index)
    delta = deltas[best_out_position, in_index]
    return {
        "out_index": out_index,
        "in_index": in_index,
        "out_id": tensorized.ids[out_index],
        "in_id": tensorized.ids[in_index],
        "fold_delta": [float(value) for value in delta.tolist()],
        "max_delta": float(best_value),
    }


def apply_exchange(selected_indices: Sequence[int], out_index: int, in_index: int) -> list[int]:
    return [in_index if index == out_index else index for index in selected_indices]


def prefix_selection_ids(base_indices: Sequence[int], history: Sequence[Mapping[str, Any]], tensorized: TensorizedCandidates, radius: int) -> list[str]:
    selected = list(base_indices)
    for exchange in history[:radius]:
        selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
    return [tensorized.ids[index] for index in selected]


def pareto_certified_exchange_path(
    candidates: Sequence[TransportCandidate],
    *,
    budget: int = DEFAULT_BUDGET_TRANSPORTS,
    max_exchanges: int = DEFAULT_MAX_EXCHANGES,
    tolerance: float = PARETO_TOLERANCE,
    prefix_radii: Sequence[int] = PREFIX_RADII,
) -> dict[str, Any]:
    """Return Linear base, certified exchange path, and fixed radius prefixes."""

    tensorized = tensorize_candidates(candidates)
    base = linear_base_selection(tensorized.candidates, budget=budget)
    selected = list(base["selected_indices"])
    history: list[dict[str, Any]] = []
    current_objectives = fold_objectives_from_indices(tensorized, selected)
    for step in range(max_exchanges):
        exchange = best_certified_exchange(tensorized, selected, tolerance=tolerance)
        if exchange is None:
            break
        direct_delta = direct_exchange_delta(tensorized, selected, int(exchange["out_index"]), int(exchange["in_index"]))
        certificate_delta = torch.tensor(exchange["fold_delta"], dtype=torch.float64)
        if not torch.allclose(certificate_delta, direct_delta, atol=1e-10, rtol=0.0):
            raise RuntimeError("exchange certificate delta does not match direct recomputation")
        if not bool(torch.all(direct_delta < -float(tolerance))):
            raise RuntimeError("uncertified exchange passed certificate filter")
        next_selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
        next_objectives = fold_objectives_from_indices(tensorized, next_selected)
        if not bool(torch.all(next_objectives < current_objectives)):
            raise RuntimeError("accepted exchange did not strictly decrease every fold objective")
        history.append(
            {
                **exchange,
                "step": step,
                "objectives_before": [float(value) for value in current_objectives.tolist()],
                "objectives_after": [float(value) for value in next_objectives.tolist()],
                "direct_fold_delta": [float(value) for value in direct_delta.tolist()],
            }
        )
        selected = next_selected
        current_objectives = next_objectives
    prefixes = {}
    for radius in prefix_radii:
        applied = min(int(radius), len(history))
        ids = prefix_selection_ids(base["selected_indices"], history, tensorized, applied)
        objectives = fold_objectives_from_indices(
            tensorized,
            [tensorized.ids.index(item) for item in ids],
        )
        prefixes[str(radius)] = {
            "requested_radius": int(radius),
            "applied_exchanges": applied,
            "transport_ids": ids,
            "fold_objectives": [float(value) for value in objectives.tolist()],
            "robust_objective": float(torch.max(objectives)),
        }
    return {
        "protocol": "pareto_certified_exchange_aqct",
        "budget": budget,
        "max_exchanges": max_exchanges,
        "tolerance": tolerance,
        "linear_base": {
            "transport_ids": list(base["selected_ids"]),
            "fold_objectives": [float(value) for value in fold_objectives_from_indices(tensorized, base["selected_indices"]).tolist()],
            "steps": base["steps"],
        },
        "exchange_history": history,
        "final_transport_ids": [tensorized.ids[index] for index in selected],
        "final_fold_objectives": [float(value) for value in current_objectives.tolist()],
        "prefix_selections": prefixes,
        "stopped_reason": "max_exchanges" if len(history) == max_exchanges else "no_certified_exchange",
    }
