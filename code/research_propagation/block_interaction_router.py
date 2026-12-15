"""Candidate-free block interaction routing primitives.

This module turns block-output repair directions into a small quadratic
surrogate.  The linear term is the exact anchor-loss directional derivative;
fixed Fisher/Gram projections provide a positive curvature term that captures
cross-block interference when several blocks are acquired together.  The
surrogate is solved over block IDs only, so no W3 candidate or parent model is
materialised during routing.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Iterable, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class RouterSelection:
    """Auditable result of a fixed-cardinality quadratic selection."""

    blocks: tuple[int, ...]
    objective: float
    linear: float
    quadratic: float
    evaluated_subsets: int
    projections: int


def token_stratified_inner_product(
    delta: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    strata: int = 4,
) -> torch.Tensor:
    """Estimate ``<delta,cotangent>`` with equal residual-energy strata."""

    if strata < 1:
        raise ValueError("strata must be positive")
    d = torch.as_tensor(delta, dtype=torch.float32)
    g = torch.as_tensor(cotangent, dtype=torch.float32, device=d.device)
    if d.shape != g.shape or d.ndim < 2:
        raise ValueError("delta and cotangent must have equal rank >= 2")
    d = d.reshape(-1, d.shape[-1])
    g = g.reshape(-1, g.shape[-1])
    if d.shape[0] == 0 or not torch.isfinite(d).all() or not torch.isfinite(g).all():
        raise ValueError("finite non-empty tensors required")
    energy = d.square().mean(dim=-1)
    order = torch.argsort(energy, stable=True)
    ranks = torch.arange(energy.numel(), device=energy.device)
    bucket = torch.div(ranks * strata, energy.numel(), rounding_mode="floor")
    bucket = bucket.clamp_max(strata - 1)
    ids = torch.empty_like(bucket)
    ids[order] = bucket
    values = []
    for index in range(strata):
        mask = ids == index
        if bool(mask.any()):
            values.append((d[mask] * g[mask]).sum(dim=-1).mean())
    if not values:
        raise ValueError("no non-empty strata")
    return torch.stack(values).mean()


def _validate_surrogate(
    linear: Sequence[float] | np.ndarray | torch.Tensor,
    features: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(linear, dtype=np.float64).reshape(-1)
    f = np.asarray(features, dtype=np.float64)
    if a.ndim != 1 or f.ndim != 2 or f.shape[1] != a.size or f.shape[0] < 1:
        raise ValueError("linear/features shape mismatch")
    if not np.isfinite(a).all() or not np.isfinite(f).all():
        raise ValueError("linear/features must be finite")
    return a, f


def subset_surrogate(
    linear: Sequence[float] | np.ndarray | torch.Tensor,
    features: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
    blocks: Iterable[int],
    *,
    curvature_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Return ``objective, linear_term, curvature_term`` for a block set."""

    a, f = _validate_surrogate(linear, features)
    if curvature_weight < 0 or not math.isfinite(curvature_weight):
        raise ValueError("curvature_weight must be finite and non-negative")
    selected = tuple(int(i) for i in blocks)
    if len(set(selected)) != len(selected) or any(i < 0 or i >= a.size for i in selected):
        raise ValueError("invalid block IDs")
    if not selected:
        return 0.0, 0.0, 0.0
    linear_term = float(a[list(selected)].sum())
    summed = f[:, list(selected)].sum(axis=1)
    curvature = float(curvature_weight * 0.5 * np.mean(summed * summed))
    return linear_term + curvature, linear_term, curvature


def exact_quadratic_router(
    linear: Sequence[float] | np.ndarray | torch.Tensor,
    features: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
    *,
    budget: int,
    curvature_weight: float = 0.5,
    chunk_size: int = 65536,
) -> RouterSelection:
    """Solve the fixed-cardinality block surrogate by deterministic enumeration.

    The model has only a few dozen decoder blocks; enumerating 36 choose 6 is
    a CPU-only operation and is still orders of magnitude cheaper than creating
    six deployable candidates.  ``chunk_size`` bounds temporary memory.
    """

    a, f = _validate_surrogate(linear, features)
    if not 1 <= budget <= a.size:
        raise ValueError("budget must be in [1, number of blocks]")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    combinations = itertools.combinations(range(a.size), budget)
    best = None
    best_tuple = None
    evaluated = 0
    while True:
        chunk = list(itertools.islice(combinations, chunk_size))
        if not chunk:
            break
        indices = np.asarray(chunk, dtype=np.int64)
        linear_terms = a[indices].sum(axis=1)
        projected = f[:, indices].sum(axis=2)
        values = linear_terms + curvature_weight * 0.5 * np.mean(projected * projected, axis=0)
        position = int(np.argmin(values))
        candidate = tuple(int(x) for x in indices[position])
        value = float(values[position])
        if best is None or (value, candidate) < (best, best_tuple):
            best, best_tuple = value, candidate
        evaluated += len(chunk)
    objective, linear_term, curvature = subset_surrogate(
        a, f, best_tuple, curvature_weight=curvature_weight
    )
    return RouterSelection(
        blocks=best_tuple,
        objective=objective,
        linear=linear_term,
        quadratic=curvature,
        evaluated_subsets=evaluated,
        projections=f.shape[0],
    )


def selection_jaccard(left: Sequence[int], right: Sequence[int]) -> float:
    """Return Jaccard overlap, with the empty-set convention of one."""

    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def stable_prefix(
    prefix_selections: Sequence[Sequence[int]],
    *,
    min_projections: int,
    required_jaccard: float = 1.0,
    required_rounds: int = 2,
) -> int | None:
    """Find the first projection prefix whose selections are stable."""

    if min_projections < 1 or required_rounds < 1:
        raise ValueError("min_projections and required_rounds must be positive")
    if not 0 < required_jaccard <= 1:
        raise ValueError("required_jaccard must be in (0, 1]")
    if len(prefix_selections) < min_projections:
        return None
    for end in range(min_projections, len(prefix_selections) + 1):
        if end < required_rounds:
            continue
        window = prefix_selections[end - required_rounds : end]
        if all(
            selection_jaccard(window[i - 1], window[i]) >= required_jaccard
            for i in range(1, len(window))
        ):
            return end
    return None
