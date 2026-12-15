"""Quantizer-reachable candidate acquisition primitives.

The expensive candidate generator optimizes quantizer parameters ``phi`` using a
reconstruction loss R.  A useful candidate must also decrease a task-facing
consumer loss C.  Around the initial W3 point, let ``r = dR/dphi`` and
``c = dC/dphi``.  Under the ellipsoidal trust metric induced by per-parameter
radii, a unit reconstruction-descent step predicts consumer improvement

    max(0, <D c, D r>) / ||D r||,

where D contains the admissible parameter radii.  This quantity is zero when
the candidate optimizer cannot move the task loss through its actual trainable
variables, even if an unconstrained floating-point block repair is large.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import torch


@dataclass(frozen=True)
class ReachableAgreement:
    """First-order acquisition statistics in quantizer-parameter space."""

    consumer_norm: float
    reconstruction_norm: float
    inner_product: float
    cosine: float
    aligned_descent: float
    sign_aligned_descent: float
    conflict: bool
    parameter_numel: int


def _validate_triplets(
    consumer_gradients: Sequence[torch.Tensor | None],
    reconstruction_gradients: Sequence[torch.Tensor | None],
    radii: Sequence[float],
) -> None:
    if not consumer_gradients:
        raise ValueError("at least one quantizer parameter is required")
    if not (
        len(consumer_gradients) == len(reconstruction_gradients) == len(radii)
    ):
        raise ValueError("gradient and radius sequences must have equal length")
    for consumer, reconstruction, radius in zip(
        consumer_gradients, reconstruction_gradients, radii
    ):
        if radius < 0 or not math.isfinite(radius):
            raise ValueError("radii must be finite and non-negative")
        if consumer is not None and reconstruction is not None:
            if consumer.shape != reconstruction.shape:
                raise ValueError("consumer/reconstruction gradient shape mismatch")
        for gradient in (consumer, reconstruction):
            if gradient is not None and not torch.isfinite(gradient).all():
                raise ValueError("non-finite quantizer gradient")


def reachable_gradient_agreement(
    consumer_gradients: Sequence[torch.Tensor | None],
    reconstruction_gradients: Sequence[torch.Tensor | None],
    radii: Sequence[float],
    *,
    eps: float = 1e-12,
) -> ReachableAgreement:
    """Compute task/reconstruction agreement through trainable quantizer variables.

    ``radii`` define the diagonal trust geometry.  A radius of zero removes a
    parameter from the reachable subspace.  Missing gradients are treated as
    exact zeros, as required for parameters unused by a particular computation.
    The returned ``aligned_descent`` is the positive first-order task decrease
    produced by a unit, trust-normalized reconstruction-gradient step.
    """

    if eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and positive")
    _validate_triplets(consumer_gradients, reconstruction_gradients, radii)
    consumer_sq = reconstruction_sq = inner = sign_inner = 0.0
    numel = 0
    for consumer, reconstruction, radius in zip(
        consumer_gradients, reconstruction_gradients, radii
    ):
        shape_source = consumer if consumer is not None else reconstruction
        if shape_source is None:
            continue
        numel += shape_source.numel()
        if radius == 0 or consumer is None or reconstruction is None:
            if consumer is not None:
                consumer_sq += float(consumer.detach().float().square().sum()) * radius**2
            if reconstruction is not None:
                reconstruction_sq += (
                    float(reconstruction.detach().float().square().sum()) * radius**2
                )
            continue
        c = consumer.detach().float() * radius
        r = reconstruction.detach().float() * radius
        consumer_sq += float(c.square().sum())
        reconstruction_sq += float(r.square().sum())
        inner += float((c * r).sum())
        # AutoRound's default optimizer is SignSGD.  Its first reconstruction
        # descent step is -eta*sign(r); the task-loss decrease is therefore
        # eta*<c, sign(r)>.  Radius is applied once because it bounds the
        # coordinate update itself, rather than rescaling both cotangents.
        sign_inner += float((consumer.detach().float() * torch.sign(reconstruction.detach().float())).sum()) * radius
    consumer_norm = math.sqrt(max(consumer_sq, 0.0))
    reconstruction_norm = math.sqrt(max(reconstruction_sq, 0.0))
    denominator = consumer_norm * reconstruction_norm
    cosine = inner / denominator if denominator > eps else 0.0
    aligned_descent = max(inner, 0.0) / max(reconstruction_norm, eps)
    return ReachableAgreement(
        consumer_norm=consumer_norm,
        reconstruction_norm=reconstruction_norm,
        inner_product=inner,
        cosine=max(-1.0, min(1.0, cosine)),
        aligned_descent=aligned_descent,
        sign_aligned_descent=max(sign_inner, 0.0),
        conflict=inner < 0.0,
        parameter_numel=numel,
    )


def aggregate_probe_rows(
    rows: Iterable[dict],
    *,
    uncertainty_scale: float = 1.0,
    score_key: str = "aligned_descent",
) -> dict:
    """Aggregate repeated calibration probes without consulting validation/test.

    Ranking uses a one-standard-error upper confidence score.  This is a
    recall-oriented acquisition rule: noisy but potentially useful blocks are
    allowed into the small candidate pool, while its formula is frozen before
    any expensive candidate is trained.
    """

    rows = list(rows)
    if not rows:
        raise ValueError("at least one probe row is required")
    if uncertainty_scale < 0 or not math.isfinite(uncertainty_scale):
        raise ValueError("uncertainty_scale must be finite and non-negative")
    if score_key not in (
        "aligned_descent",
        "sign_aligned_descent",
        "truncated_reachable_improvement",
    ):
        raise ValueError("unsupported acquisition score key")
    if any(score_key not in row for row in rows):
        raise ValueError(f"probe row lacks {score_key}")
    values = [float(row[score_key]) for row in rows]
    if any(value < 0 or not math.isfinite(value) for value in values):
        raise ValueError("aligned descent values must be finite and non-negative")
    count = len(values)
    mean = sum(values) / count
    if count > 1:
        variance = sum((value - mean) ** 2 for value in values) / (count - 1)
        standard_error = math.sqrt(variance / count)
    else:
        standard_error = 0.0
    return {
        "probe_count": count,
        "acquisition_score_basis": score_key,
        "selected_score_mean": mean,
        "acquisition_score_standard_error": standard_error,
        "acquisition_score": mean + uncertainty_scale * standard_error,
        "aligned_descent_mean": sum(float(row["aligned_descent"]) for row in rows) / count,
        "sign_aligned_descent_mean": sum(
            float(row.get("sign_aligned_descent", 0.0)) for row in rows
        )
        / count,
        "truncated_reachable_improvement_mean": sum(
            float(row.get("truncated_reachable_improvement", 0.0)) for row in rows
        )
        / count,
        "consumer_norm_mean": sum(float(row["consumer_norm"]) for row in rows) / count,
        "reconstruction_norm_mean": sum(
            float(row["reconstruction_norm"]) for row in rows
        )
        / count,
        "cosine_mean": sum(float(row["cosine"]) for row in rows) / count,
        "conflict_rate": sum(bool(row["conflict"]) for row in rows) / count,
    }


def select_reachable_blocks(block_summaries: Sequence[dict], count: int) -> list[int]:
    """Freeze a deterministic top-K scope from calibration-only QRCA scores."""

    if count <= 0 or count > len(block_summaries):
        raise ValueError("count must be within the decoder depth")
    blocks = [int(row["block"]) for row in block_summaries]
    if sorted(blocks) != list(range(len(block_summaries))):
        raise ValueError("block summaries must cover each block exactly once")
    ranking = sorted(
        block_summaries,
        key=lambda row: (-float(row["acquisition_score"]), int(row["block"])),
    )
    return sorted(int(row["block"]) for row in ranking[:count])
