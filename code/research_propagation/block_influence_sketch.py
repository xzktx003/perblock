"""Block-level causal influence sketches for candidate-free W3 prescreening.

The sketch deliberately operates on decoder-block trajectories rather than on
individual qlinear modules.  Given a block displacement ``delta`` (the source
trajectory minus the deployed anchor trajectory) and the anchor loss
cotangent ``grad`` at the same block output, a fixed Rademacher projection
estimates the signed first-order influence without materialising a weight
gradient.  Token-energy strata are reweighted uniformly so that one long,
repetitive calibration segment cannot dominate the estimate.

This module contains only deterministic, tensor-level primitives.  The model
runner is responsible for obtaining the displacement/cotangent tensors and
for freezing the block ranking before reading held-out data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Sequence

import torch


@dataclass(frozen=True)
class BlockInfluence:
    """Aggregated signed influence and uncertainty for one block."""

    signed_gain: float
    confidence_radius: float
    residual_norm: float
    cotangent_norm: float
    alignment: float
    strata: int
    projections: int
    observations: int

    @property
    def conservative_gain(self) -> float:
        """Lower confidence bound for improvement (larger is better)."""

        return self.signed_gain - self.confidence_radius


def _as_token_matrix(value: torch.Tensor, *, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim < 2:
        raise ValueError(f"{name} must have at least two dimensions")
    tensor = tensor.reshape(-1, tensor.shape[-1])
    if tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return tensor


def deterministic_rademacher(
    *,
    projections: int,
    channels: int,
    hash_seed: int = 0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create a fixed ±1/sqrt(projections) projection matrix.

    A cryptographic hash is used instead of a mutable PRNG state.  This makes
    the projection reproducible across folds and records the estimator's
    identity in a protocol, while avoiding any seed-ablation claim.
    """

    if projections < 1 or channels < 1:
        raise ValueError("projections and channels must be positive")
    signs = torch.empty((projections, channels), dtype=torch.float32)
    for row in range(projections):
        for col in range(channels):
            digest = hashlib.blake2b(
                f"{hash_seed}:{row}:{col}".encode("ascii"), digest_size=1
            ).digest()[0]
            signs[row, col] = 1.0 if digest & 1 else -1.0
    # The estimator averages products across projection rows.  Keeping each
    # row at unit Rademacher scale (rather than dividing by sqrt(R)) makes
    # E[<r,delta><r,grad>] exactly equal to <delta,grad>.
    return signs.to(device=device)


def _stratum_ids(
    delta: torch.Tensor,
    *,
    strata: int,
) -> torch.Tensor:
    """Assign tokens to deterministic residual-energy quantile strata."""

    if strata < 1:
        raise ValueError("strata must be positive")
    energy = delta.square().mean(dim=-1)
    if strata == 1 or energy.numel() == 1:
        return torch.zeros(energy.shape[0], dtype=torch.long, device=energy.device)
    order = torch.argsort(energy, stable=True)
    ids = torch.empty_like(order)
    # Rank-based bins keep every stratum populated when possible and avoid a
    # data-dependent threshold that could become unstable at tied energies.
    ranks = torch.arange(energy.numel(), device=energy.device)
    ids[order] = torch.div(ranks * strata, energy.numel(), rounding_mode="floor")
    return ids.clamp_max(strata - 1)


def _projected_token_scores(
    delta: torch.Tensor,
    grad: torch.Tensor,
    projection: torch.Tensor,
) -> torch.Tensor:
    """Return per-projection, per-token signed inner products."""

    if delta.shape != grad.shape:
        raise ValueError(f"delta and grad shapes differ: {delta.shape} vs {grad.shape}")
    if projection.ndim != 2 or projection.shape[1] != delta.shape[1]:
        raise ValueError("projection must have shape [R, channels]")
    # (tokens, R) each.  The Rademacher normalization makes the average over
    # projections an unbiased inner-product estimator in expectation.
    d = delta @ projection.T
    g = grad @ projection.T
    return d.transpose(0, 1) * g.transpose(0, 1)


def block_influence_sketch(
    delta: torch.Tensor,
    grad: torch.Tensor,
    *,
    projections: int = 8,
    strata: int = 4,
    hash_seed: int = 0,
    confidence_weight: float = 1.0,
    eps: float = 1e-12,
) -> BlockInfluence:
    """Estimate a conservative block repair gain from output trajectories.

    ``delta`` is conventionally ``source_output - anchor_output`` and
    ``grad`` is ``d(anchor_loss)/d(anchor_output)``.  A positive returned
    ``signed_gain`` means that moving the anchor toward the source trajectory
    is predicted to reduce loss.  The estimate is a mean over projection rows
    and equally weighted residual-energy strata.  The confidence radius is a
    deterministic standard-error-like penalty across projection/stratum
    observations; it is a ranking uncertainty, not a statistical guarantee.
    """

    if confidence_weight < 0 or not math.isfinite(confidence_weight):
        raise ValueError("confidence_weight must be finite and non-negative")
    d = _as_token_matrix(delta, name="delta")
    g = _as_token_matrix(grad, name="grad")
    if d.shape != g.shape:
        raise ValueError(f"delta and grad shapes differ: {d.shape} vs {g.shape}")
    projection = deterministic_rademacher(
        projections=projections,
        channels=d.shape[1],
        hash_seed=hash_seed,
        device=d.device,
    )
    token_scores = _projected_token_scores(d, g, projection)
    ids = _stratum_ids(d, strata=strata)
    means = []
    observations = 0
    used_strata = 0
    for bucket in range(strata):
        mask = ids == bucket
        if not bool(mask.any()):
            continue
        values = token_scores[:, mask].mean(dim=1)
        means.append(values)
        observations += int(values.numel())
        used_strata += 1
    if not means:
        raise ValueError("no non-empty residual strata")
    matrix = torch.stack(means, dim=0)  # [strata, projections]
    signed_gain = -matrix.mean()
    # Penalise disagreement across both deterministic projections and strata.
    flat = matrix.reshape(-1)
    if flat.numel() > 1:
        standard_error = flat.std(unbiased=True) / math.sqrt(flat.numel())
    else:
        standard_error = torch.zeros((), device=d.device)
    residual_norm = d.square().mean().sqrt()
    cotangent_norm = g.square().mean().sqrt()
    alignment = -signed_gain / (residual_norm * cotangent_norm + eps)
    return BlockInfluence(
        signed_gain=float(signed_gain.detach().cpu()),
        confidence_radius=float((confidence_weight * standard_error).detach().cpu()),
        residual_norm=float(residual_norm.detach().cpu()),
        cotangent_norm=float(cotangent_norm.detach().cpu()),
        alignment=float(alignment.detach().cpu()),
        strata=used_strata,
        projections=projections,
        observations=observations,
    )


def rank_blocks(
    scores: Sequence[BlockInfluence],
    *,
    k: int,
) -> list[int]:
    """Stable conservative-gain ranking with deterministic block tie-breaks."""

    if k < 1 or k > len(scores):
        raise ValueError("k must be in [1, len(scores)]")
    return sorted(
        range(len(scores)),
        key=lambda index: (-scores[index].conservative_gain, index),
    )[:k]


def select_racing_pool(
    scores: Sequence[BlockInfluence],
    *,
    shortlist: int,
    uncertainty_slots: int,
) -> list[int]:
    """Select a first-pass shortlist plus high-uncertainty exploration slots."""

    if shortlist < 1 or shortlist > len(scores):
        raise ValueError("shortlist must be in [1, len(scores)]")
    if uncertainty_slots < 0 or uncertainty_slots > len(scores) - shortlist:
        raise ValueError("invalid uncertainty_slots")
    ordered = rank_blocks(scores, k=len(scores))
    chosen = ordered[:shortlist]
    uncertain = sorted(
        (i for i in range(len(scores)) if i not in chosen),
        key=lambda i: (-scores[i].confidence_radius, i),
    )[:uncertainty_slots]
    return sorted(set(chosen + uncertain))


def aggregate_block_scores(
    fold_scores: Iterable[Sequence[BlockInfluence]],
    *,
    confidence_weight: float = 1.0,
) -> list[BlockInfluence]:
    """Aggregate variable-length racing observations by block index."""

    rows = [list(row) for row in fold_scores]
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("fold score rows must be non-empty and equally sized")
    if confidence_weight < 0:
        raise ValueError("confidence_weight must be non-negative")
    output = []
    for index in range(len(rows[0])):
        current = [row[index] for row in rows]
        signed = torch.tensor([item.signed_gain for item in current], dtype=torch.float64)
        radius = torch.tensor([item.confidence_radius for item in current], dtype=torch.float64)
        mean = signed.mean()
        fold_se = (
            signed.std(unbiased=True) / math.sqrt(len(current))
            if len(current) > 1
            else torch.zeros((), dtype=torch.float64)
        )
        residual = sum(item.residual_norm for item in current) / len(current)
        cotangent = sum(item.cotangent_norm for item in current) / len(current)
        alignment = sum(item.alignment for item in current) / len(current)
        output.append(
            BlockInfluence(
                signed_gain=float(mean),
                confidence_radius=float(
                    confidence_weight * fold_se + sum(radius.tolist()) / len(current)
                ),
                residual_norm=residual,
                cotangent_norm=cotangent,
                alignment=alignment,
                strata=min(item.strata for item in current),
                projections=min(item.projections for item in current),
                observations=sum(item.observations for item in current),
            )
        )
    return output
