"""Gradient-cone projection for consumer-aligned quantizer optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


QDQ_SAMPLER_VERSION = "deterministic_hash_stratified_v2"


@dataclass(frozen=True)
class ProjectionOutput:
    """Projected gradient and diagnostics."""

    gradient: torch.Tensor
    cosine: float
    projected: bool
    primary_to_constraint_norm: float


@dataclass(frozen=True)
class ParameterProjectionOutput:
    """Projected gradient tuple for the deployable quantizer manifold."""

    gradients: tuple[torch.Tensor, ...]
    cosine: float
    projected: bool
    primary_to_constraint_norm: float


@dataclass(frozen=True)
class TrustRegionBounds:
    """Per-block bounds for rounding displacement and scale coefficients."""

    rounding_radius: float | None
    min_scale: float | None
    max_scale: float | None


@dataclass(frozen=True)
class CodeFlipProjectionOutput:
    """Diagnostics for projection onto a sampled discrete-code budget."""

    alpha: float
    candidate_flip_rate: float
    projected_flip_rate: float
    sampled_codes: int
    projected: bool


@dataclass(frozen=True)
class QdqDisplacementProjectionOutput:
    """Diagnostics for projection in deployable dequantized-weight geometry."""

    alpha: float
    candidate_ratio: float
    projected_ratio: float
    sampled_weights: int
    projected: bool


@dataclass(frozen=True)
class RiskCreditProjectionOutput:
    """Diagnostics for reconstruction-risk-credit trust projection."""

    alpha: float
    candidate_excess_ratio: float
    projected_excess_ratio: float
    candidate_debit_ratio: float
    candidate_credit_ratio: float
    sampled_weights: int
    projected: bool


@dataclass(frozen=True)
class DualCertificateProjectionOutput:
    """Diagnostics for the intersection of movement and risk certificates."""

    alpha: float
    candidate_displacement_ratio: float
    projected_displacement_ratio: float
    candidate_excess_ratio: float
    projected_excess_ratio: float
    candidate_debit_ratio: float
    candidate_credit_ratio: float
    sampled_weights: int
    projected: bool


def is_terminal_block(block_name: object, terminal_name: str) -> bool:
    """Match a single block or the endpoint of a comma-joined block window."""

    if not isinstance(block_name, str):
        return False
    return block_name.split(",")[-1].strip() == terminal_name.strip()


def project_consumer_gradient(
    primary: torch.Tensor,
    constraint: torch.Tensor,
    *,
    anchor_strength: float = 0.05,
    max_primary_ratio: float = 5.0,
    eps: float = 1e-12,
) -> ProjectionOutput:
    r"""Project a consumer gradient into the reconstruction descent half-space.

    ``primary`` minimizes the true consumer loss (terminal Band-RKL), while
    ``constraint`` minimizes hidden reconstruction error.  A descent update
    ``-g`` does not increase the constraint to first order when
    ``<g, constraint> >= 0``.  Conflicting primary gradients are projected onto
    that half-space, norm-clipped relative to the constraint, and given a small
    reconstruction anchor.  This changes gradient direction and therefore
    remains effective under SignSGD, unlike scalar loss weights.
    """

    if primary.shape != constraint.shape:
        raise ValueError(f"gradient shapes differ: {primary.shape} vs {constraint.shape}")
    if anchor_strength < 0:
        raise ValueError("anchor_strength must be non-negative")
    if max_primary_ratio <= 0:
        raise ValueError("max_primary_ratio must be positive")
    if not torch.isfinite(primary).all() or not torch.isfinite(constraint).all():
        raise ValueError("gradients contain NaN or Inf")

    primary = primary.float()
    constraint = constraint.float()
    primary_norm = primary.norm()
    constraint_norm = constraint.norm()
    if constraint_norm <= eps:
        return ProjectionOutput(primary, 0.0, False, float("inf"))

    ratio = primary_norm / constraint_norm.clamp_min(eps)
    if ratio > max_primary_ratio:
        primary = primary * (max_primary_ratio / ratio)
        primary_norm = primary.norm()
        ratio = primary_norm / constraint_norm.clamp_min(eps)

    dot = torch.sum(primary * constraint)
    cosine = dot / (primary_norm * constraint_norm).clamp_min(eps)
    projected = bool(dot < 0)
    if projected:
        primary = primary - dot / constraint.square().sum().clamp_min(eps) * constraint

    combined = primary + anchor_strength * constraint
    return ProjectionOutput(
        combined.to(dtype=constraint.dtype),
        float(cosine.detach().cpu()),
        projected,
        float(ratio.detach().cpu()),
    )


def value_preserving_surrogate(
    output: torch.Tensor,
    value: torch.Tensor,
    target_gradient: torch.Tensor,
) -> torch.Tensor:
    """Return ``value`` in the forward pass and ``target_gradient`` in backward."""

    if output.shape != target_gradient.shape:
        raise ValueError(
            f"output and target gradient shapes differ: {output.shape} vs {target_gradient.shape}"
        )
    surrogate = torch.sum(output.float() * target_gradient.detach().float())
    return value.detach() + surrogate - surrogate.detach()


def project_parameter_gradients(
    primary: tuple[torch.Tensor, ...],
    constraint: tuple[torch.Tensor, ...],
    *,
    anchor_strength: float = 0.05,
    max_primary_ratio: float = 5.0,
    eps: float = 1e-12,
) -> ParameterProjectionOutput:
    r"""Project gradients using the exact quantizer-parameter inner product.

    Unlike output-space surgery, this constraint is evaluated after the
    quantization Jacobian. Consequently ``<g, g_rec> >= 0`` directly controls
    the first-order reconstruction change of the rounding/clipping/scale
    update that the optimizer will apply.
    """

    if len(primary) != len(constraint) or not primary:
        raise ValueError("gradient tuples must be non-empty and have equal length")
    if anchor_strength < 0:
        raise ValueError("anchor_strength must be non-negative")
    if max_primary_ratio <= 0:
        raise ValueError("max_primary_ratio must be positive")
    for lhs, rhs in zip(primary, constraint):
        if lhs.shape != rhs.shape:
            raise ValueError(f"gradient shapes differ: {lhs.shape} vs {rhs.shape}")
        if not torch.isfinite(lhs).all() or not torch.isfinite(rhs).all():
            raise ValueError("gradients contain NaN or Inf")

    primary_sq = sum(tensor.float().square().sum() for tensor in primary)
    constraint_sq = sum(tensor.float().square().sum() for tensor in constraint)
    primary_norm = primary_sq.sqrt()
    constraint_norm = constraint_sq.sqrt()
    if constraint_norm <= eps:
        return ParameterProjectionOutput(primary, 0.0, False, float("inf"))

    ratio = primary_norm / constraint_norm.clamp_min(eps)
    scale = torch.ones_like(ratio)
    if ratio > max_primary_ratio:
        scale = max_primary_ratio / ratio
        ratio = torch.as_tensor(max_primary_ratio, device=ratio.device)
    scaled_primary = tuple(tensor * scale.to(tensor.dtype) for tensor in primary)
    scaled_primary_norm = primary_norm * scale
    dot = sum(
        (lhs.float() * rhs.float()).sum()
        for lhs, rhs in zip(scaled_primary, constraint)
    )
    cosine = dot / (scaled_primary_norm * constraint_norm).clamp_min(eps)
    projected = bool(dot < 0)
    coefficient = dot / constraint_sq.clamp_min(eps) if projected else torch.zeros_like(dot)
    # A fixed coefficient is not scale invariant: on real quantizers the
    # consumer gradient can be orders of magnitude smaller than reconstruction.
    # Express the anchor as a fraction of the (possibly norm-clipped) primary
    # norm so it cannot silently turn the method back into pure reconstruction.
    anchor_coefficient = anchor_strength * scaled_primary_norm / constraint_norm.clamp_min(eps)
    gradients = tuple(
        (
            lhs.float()
            - coefficient * rhs.float()
            + anchor_coefficient * rhs.float()
        ).to(rhs.dtype)
        for lhs, rhs in zip(scaled_primary, constraint)
    )
    return ParameterProjectionOutput(
        gradients,
        float(cosine.detach().cpu()),
        projected,
        float(ratio.detach().cpu()),
    )


def value_preserving_parameter_surrogate(
    parameters: tuple[torch.Tensor, ...],
    value: torch.Tensor,
    target_gradients: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Preserve a scalar loss value while assigning exact parameter gradients."""

    if len(parameters) != len(target_gradients) or not parameters:
        raise ValueError("parameters and gradients must be non-empty and have equal length")
    surrogate = value.new_zeros((), dtype=torch.float32)
    for parameter, gradient in zip(parameters, target_gradients):
        if parameter.shape != gradient.shape:
            raise ValueError(
                f"parameter and gradient shapes differ: {parameter.shape} vs {gradient.shape}"
            )
        surrogate = surrogate + torch.sum(parameter.float() * gradient.detach().float())
    return value.detach() + surrogate - surrogate.detach()


@torch.no_grad()
def enforce_quantizer_trust_region(
    rounding_parameters: list[torch.Tensor],
    scale_parameters: list[torch.Tensor],
    *,
    rounding_radius: float | None,
    min_scale: float | None,
    max_scale: float | None = 1.0,
) -> None:
    r"""Project quantizer parameters onto a deployment-preserving box.

    AutoRound adds each rounding parameter ``v`` before the integer rounding
    operation.  Constraining ``|v| <= r`` with ``r <= 0.5`` limits a weight to
    an adjacent-code decision relative to its continuously rescaled value.
    The scale floor simultaneously prevents a large rescaling step from
    bypassing that discrete trust region.
    """

    if rounding_radius is not None:
        if not 0 < rounding_radius <= 0.5:
            raise ValueError("rounding_radius must be in (0, 0.5]")
        for parameter in rounding_parameters:
            parameter.clamp_(-rounding_radius, rounding_radius)
    if min_scale is not None:
        if max_scale is None or not 0 < min_scale <= max_scale <= 2.0:
            raise ValueError("scale bounds must satisfy 0 < min_scale <= max_scale <= 2")
        for parameter in scale_parameters:
            parameter.clamp_(min_scale, max_scale)


def _select_code_coefficients(
    coefficient: torch.Tensor | float,
    *,
    group_indices: torch.Tensor,
    flat_indices: torch.Tensor,
    num_groups: int,
    num_values: int,
) -> torch.Tensor:
    """Select scalar, per-group, or per-weight coefficients for sampled codes."""

    tensor = torch.as_tensor(coefficient, device=flat_indices.device, dtype=torch.float32)
    if tensor.numel() == 1:
        return tensor.reshape(1).expand(flat_indices.numel())
    flattened = tensor.reshape(-1)
    if flattened.numel() == num_groups:
        return flattened[group_indices]
    if flattened.numel() == num_values:
        return flattened[flat_indices]
    raise ValueError(
        "coefficient must be scalar, per-group, or per-weight: "
        f"got {tuple(tensor.shape)} for {num_groups} groups and {num_values} values"
    )


def _sample_symmetric_quantizer(
    weight: torch.Tensor,
    rounding: torch.Tensor,
    scale: torch.Tensor,
    init_scale: torch.Tensor | float,
    sample_count: int,
    importance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return deterministic sampled weight and quantizer coordinates."""

    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if weight.ndim != 2 or rounding.shape != weight.shape:
        raise ValueError("weight and rounding must be equal-shape rank-2 tensors")
    if not torch.isfinite(weight).all() or not torch.isfinite(rounding).all():
        raise ValueError("weight or rounding contains NaN or Inf")
    if not torch.isfinite(scale).all():
        raise ValueError("scale contains NaN or Inf")
    if importance is not None:
        if importance.shape != weight.shape and not (
            importance.ndim == 1 and weight.numel() % importance.numel() == 0
        ):
            raise ValueError(
                "importance must match weight or be a periodic rank-1 channel vector"
            )
        if not torch.isfinite(importance).all() or torch.any(importance < 0):
            raise ValueError("importance must be finite and non-negative")

    num_groups, group_width = weight.shape
    num_values = weight.numel()
    selected_count = min(sample_count, num_values)
    if selected_count == num_values:
        flat_indices = torch.arange(num_values, device=weight.device)
    else:
        # One point per disjoint equal-mass stratum, with a deterministic hash
        # selecting the within-stratum offset. A fixed midpoint aliases badly
        # with group_size-periodic weight layouts (for example repeatedly
        # selecting the same column of every 128-value group).
        strata = torch.arange(selected_count, device=weight.device, dtype=torch.int64)
        starts = torch.div(strata * num_values, selected_count, rounding_mode="floor")
        ends = torch.div(
            (strata + 1) * num_values, selected_count, rounding_mode="floor"
        )
        widths = (ends - starts).clamp_min(1)
        hashed_offsets = torch.remainder(
            strata * 1_103_515_245 + 12_345,
            widths,
        )
        flat_indices = starts + hashed_offsets
    group_indices = torch.div(flat_indices, group_width, rounding_mode="floor")
    weight_selected = weight.reshape(-1)[flat_indices].float()
    rounding_selected = rounding.reshape(-1)[flat_indices].float()
    importance_selected = (
        torch.ones_like(weight_selected)
        if importance is None
        else (
            importance.reshape(-1)[
                torch.remainder(flat_indices, importance.numel())
                if importance.ndim == 1
                else flat_indices
            ].float()
        )
    )
    scale_selected = _select_code_coefficients(
        scale,
        group_indices=group_indices,
        flat_indices=flat_indices,
        num_groups=num_groups,
        num_values=num_values,
    )
    init_selected = _select_code_coefficients(
        init_scale,
        group_indices=group_indices,
        flat_indices=flat_indices,
        num_groups=num_groups,
        num_values=num_values,
    )
    if torch.any(init_selected.abs() <= torch.finfo(torch.float32).tiny):
        raise ValueError("init_scale contains zero")
    return (
        weight_selected,
        rounding_selected,
        scale_selected,
        init_selected,
        importance_selected,
        selected_count,
    )


@torch.no_grad()
def project_symmetric_code_flip_budget(
    weight: torch.Tensor,
    rounding: torch.Tensor,
    scale: torch.Tensor,
    *,
    init_scale: torch.Tensor | float,
    bits: int,
    max_flip_rate: float,
    sample_count: int = 4096,
    grid_steps: int = 16,
) -> CodeFlipProjectionOutput:
    r"""Project learned quantizer parameters onto an RTN code-flip budget.

    The anchor is the deployable symmetric RTN code obtained with rounding
    offset zero and scale coefficient one.  Candidate parameters are searched
    along the value-preserving segment

    ``v(alpha)=alpha*v`` and ``s(alpha)=1+alpha*(s-1)``.

    A deterministic, evenly spaced code sample makes the projection cheap
    enough to apply after every optimizer step.  Searching a finite grid rather
    than assuming monotonic flip counts is important because discrete rounding
    boundaries can be crossed in either direction as scale changes.
    """

    if bits < 2 or bits > 8:
        raise ValueError("bits must lie in [2, 8]")
    if not 0.0 <= max_flip_rate <= 1.0:
        raise ValueError("max_flip_rate must lie in [0, 1]")
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive")
    (
        weight_selected,
        rounding_selected,
        scale_selected,
        init_selected,
        _,
        selected_count,
    ) = _sample_symmetric_quantizer(
        weight, rounding, scale, init_scale, sample_count
    )

    maxq = 2 ** (bits - 1)

    def codes(alpha: float) -> torch.Tensor:
        coefficient = 1.0 + alpha * (scale_selected - 1.0)
        effective_scale = init_selected * coefficient
        if torch.any(effective_scale.abs() <= torch.finfo(torch.float32).tiny):
            raise ValueError("candidate effective scale contains zero")
        return torch.round(
            weight_selected / effective_scale + alpha * rounding_selected
        ).clamp(-maxq, maxq - 1)

    anchor_codes = codes(0.0)

    def flip_rate(alpha: float) -> float:
        return float((codes(alpha) != anchor_codes).float().mean().cpu())

    candidate_rate = flip_rate(1.0)
    chosen_alpha = 1.0
    chosen_rate = candidate_rate
    if candidate_rate > max_flip_rate:
        chosen_alpha = 0.0
        chosen_rate = 0.0
        for step in range(1, grid_steps + 1):
            alpha = step / grid_steps
            rate = flip_rate(alpha)
            if rate <= max_flip_rate and alpha >= chosen_alpha:
                chosen_alpha = alpha
                chosen_rate = rate
        rounding.mul_(chosen_alpha)
        scale.copy_(1.0 + chosen_alpha * (scale - 1.0))

    return CodeFlipProjectionOutput(
        alpha=chosen_alpha,
        candidate_flip_rate=candidate_rate,
        projected_flip_rate=chosen_rate,
        sampled_codes=selected_count,
        projected=chosen_alpha < 1.0,
    )


@torch.no_grad()
def project_symmetric_qdq_displacement_budget(
    weight: torch.Tensor,
    rounding: torch.Tensor,
    scale: torch.Tensor,
    *,
    init_scale: torch.Tensor | float,
    bits: int,
    max_displacement_ratio: float,
    sample_count: int = 4096,
    grid_steps: int = 16,
    importance: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> QdqDisplacementProjectionOutput:
    r"""Project updates using the geometry of the deployed QDQ weights.

    The constraint is

    ``||Q_phi(W)-Q_0(W)||_H^2 / ||W-Q_0(W)||_H^2 <= delta``.

    Unlike a code-flip count, this metric also prices scale transport when the
    integer code stays unchanged.  Normalizing by the RTN anchor error makes a
    single dimensionless budget transferable across layers with very different
    weight scales.  Because a block output perturbation obeys
    ``||X DeltaW^T||_F <= ||X||_2 ||DeltaW||_F``, the constraint directly
    controls the local term in a downstream propagation bound. With
    ``importance[j] = E[x_j^2]``, the diagonal metric is the exact expected
    response displacement when input channels are uncorrelated, and a
    diagonal-covariance approximation otherwise.
    """

    if bits < 2 or bits > 8:
        raise ValueError("bits must lie in [2, 8]")
    if max_displacement_ratio < 0:
        raise ValueError("max_displacement_ratio must be non-negative")
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive")
    (
        weight_selected,
        rounding_selected,
        scale_selected,
        init_selected,
        importance_selected,
        selected_count,
    ) = _sample_symmetric_quantizer(
        weight, rounding, scale, init_scale, sample_count, importance
    )
    maxq = 2 ** (bits - 1)

    invalid_ratio = float(torch.finfo(torch.float32).max)

    def qdq(alpha: float) -> torch.Tensor | None:
        # Build the reference independently of the learned candidate.  This is
        # algebraically identical for finite values and prevents 0 * NaN from
        # contaminating the always-feasible alpha=0 point.
        coefficient = (
            torch.ones_like(scale_selected)
            if alpha == 0.0
            else 1.0 + alpha * (scale_selected - 1.0)
        )
        effective_scale = init_selected * coefficient
        if (
            not torch.isfinite(effective_scale).all()
            or torch.any(effective_scale.abs() <= torch.finfo(torch.float32).tiny)
        ):
            return None
        codes = torch.round(
            weight_selected / effective_scale + alpha * rounding_selected
        ).clamp(-maxq, maxq - 1)
        deployed = codes * effective_scale
        return deployed if torch.isfinite(deployed).all() else None

    anchor = qdq(0.0)
    if anchor is None:
        raise ValueError("RTN anchor contains a zero or non-finite effective scale")
    anchor_error = (
        importance_selected * (weight_selected - anchor).square()
    ).mean().clamp_min(eps)

    def displacement_ratio(alpha: float) -> float:
        deployed = qdq(alpha)
        if deployed is None:
            # Invalid candidate states lie outside every finite trust region;
            # the grid search can still recover a legal interpolation.
            return invalid_ratio
        displacement = (
            importance_selected * (deployed - anchor).square()
        ).mean()
        ratio = float((displacement / anchor_error).cpu())
        return ratio if math.isfinite(ratio) else invalid_ratio

    candidate_ratio = displacement_ratio(1.0)
    chosen_alpha = 1.0
    chosen_ratio = candidate_ratio
    if candidate_ratio > max_displacement_ratio:
        chosen_alpha = 0.0
        chosen_ratio = 0.0
        for step in range(1, grid_steps + 1):
            alpha = step / grid_steps
            ratio = displacement_ratio(alpha)
            if ratio <= max_displacement_ratio and alpha >= chosen_alpha:
                chosen_alpha = alpha
                chosen_ratio = ratio
        if chosen_alpha == 0.0:
            rounding.zero_()
            scale.fill_(1.0)
        else:
            rounding.mul_(chosen_alpha)
            scale.copy_(1.0 + chosen_alpha * (scale - 1.0))

    return QdqDisplacementProjectionOutput(
        alpha=chosen_alpha,
        candidate_ratio=candidate_ratio,
        projected_ratio=chosen_ratio,
        sampled_weights=selected_count,
        projected=chosen_alpha < 1.0,
    )


@torch.no_grad()
def project_symmetric_risk_credit_budget(
    weight: torch.Tensor,
    rounding: torch.Tensor,
    scale: torch.Tensor,
    *,
    init_scale: torch.Tensor | float,
    bits: int,
    max_excess_ratio: float,
    credit_rate: float = 1.0,
    sample_count: int = 4096,
    grid_steps: int = 16,
    importance: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> RiskCreditProjectionOutput:
    r"""Project using reconstruction improvements as credit for risky moves.

    For the RTN anchor loss ``a_i`` and candidate loss ``c_i``, define the
    degradation debit and improvement credit

    ``R = sum h_i [c_i-a_i]_+`` and ``C = sum h_i [a_i-c_i]_+``.

    The feasible set is ``R - kappa C <= delta sum h_i a_i``.  Unlike a
    symmetric QDQ radius, this constraint does not penalize a code/scale move
    merely because it is large: reconstruction-improving moves create credit,
    while behavior-driven degradation must be paid for.  For
    ``0 <= kappa <= 1`` it certifies

    ``sum h_i c_i <= (1+delta) sum h_i a_i``.

    The terminal consumer objective still chooses the direction; this
    projection only rejects deployable quantizer updates whose reconstruction
    risk is not compensated by improvements elsewhere in the same layer.
    """

    if bits < 2 or bits > 8:
        raise ValueError("bits must lie in [2, 8]")
    if max_excess_ratio < 0:
        raise ValueError("max_excess_ratio must be non-negative")
    if not 0.0 <= credit_rate <= 1.0:
        raise ValueError("credit_rate must lie in [0, 1]")
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive")
    (
        weight_selected,
        rounding_selected,
        scale_selected,
        init_selected,
        importance_selected,
        selected_count,
    ) = _sample_symmetric_quantizer(
        weight, rounding, scale, init_scale, sample_count, importance
    )
    maxq = 2 ** (bits - 1)

    def qdq(alpha: float) -> torch.Tensor:
        coefficient = 1.0 + alpha * (scale_selected - 1.0)
        effective_scale = init_selected * coefficient
        if torch.any(effective_scale.abs() <= torch.finfo(torch.float32).tiny):
            raise ValueError("candidate effective scale contains zero")
        codes = torch.round(
            weight_selected / effective_scale + alpha * rounding_selected
        ).clamp(-maxq, maxq - 1)
        return codes * effective_scale

    anchor = qdq(0.0)
    anchor_losses = importance_selected * (weight_selected - anchor).square()
    anchor_error = anchor_losses.mean().clamp_min(eps)

    def risk(alpha: float) -> tuple[float, float, float]:
        candidate_losses = importance_selected * (weight_selected - qdq(alpha)).square()
        change = candidate_losses - anchor_losses
        debit = change.clamp_min(0.0).mean() / anchor_error
        credit = (-change).clamp_min(0.0).mean() / anchor_error
        excess = debit - credit_rate * credit
        return (
            float(excess.cpu()),
            float(debit.cpu()),
            float(credit.cpu()),
        )

    candidate_excess, candidate_debit, candidate_credit = risk(1.0)
    chosen_alpha = 1.0
    chosen_excess = candidate_excess
    if candidate_excess > max_excess_ratio:
        chosen_alpha = 0.0
        chosen_excess = 0.0
        for step in range(1, grid_steps + 1):
            alpha = step / grid_steps
            excess, _, _ = risk(alpha)
            if excess <= max_excess_ratio and alpha >= chosen_alpha:
                chosen_alpha = alpha
                chosen_excess = excess
        rounding.mul_(chosen_alpha)
        scale.copy_(1.0 + chosen_alpha * (scale - 1.0))

    return RiskCreditProjectionOutput(
        alpha=chosen_alpha,
        candidate_excess_ratio=candidate_excess,
        projected_excess_ratio=chosen_excess,
        candidate_debit_ratio=candidate_debit,
        candidate_credit_ratio=candidate_credit,
        sampled_weights=selected_count,
        projected=chosen_alpha < 1.0,
    )


@torch.no_grad()
def project_symmetric_dual_certificate_budget(
    weight: torch.Tensor,
    rounding: torch.Tensor,
    scale: torch.Tensor,
    *,
    init_scale: torch.Tensor | float,
    bits: int,
    max_displacement_ratio: float,
    max_excess_ratio: float,
    credit_rate: float = 1.0,
    sample_count: int = 4096,
    grid_steps: int = 16,
    importance: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> DualCertificateProjectionOutput:
    r"""Project onto deployment-movement and reconstruction-risk certificates.

    The QDQ radius limits behavioral drift from a reliable deployed anchor,
    while the risk-credit inequality limits reconstruction degradation.  A
    single grid search selects the largest alpha satisfying both constraints,
    which is stronger than sequential projections on a discontinuous code
    path: the returned point is explicitly checked against both certificates.
    """

    if bits < 2 or bits > 8:
        raise ValueError("bits must lie in [2, 8]")
    if max_displacement_ratio < 0 or max_excess_ratio < 0:
        raise ValueError("certificate budgets must be non-negative")
    if not 0.0 <= credit_rate <= 1.0:
        raise ValueError("credit_rate must lie in [0, 1]")
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive")
    (
        weight_selected,
        rounding_selected,
        scale_selected,
        init_selected,
        importance_selected,
        selected_count,
    ) = _sample_symmetric_quantizer(
        weight, rounding, scale, init_scale, sample_count, importance
    )
    maxq = 2 ** (bits - 1)

    def qdq(alpha: float) -> torch.Tensor:
        coefficient = 1.0 + alpha * (scale_selected - 1.0)
        effective_scale = init_selected * coefficient
        if torch.any(effective_scale.abs() <= torch.finfo(torch.float32).tiny):
            raise ValueError("candidate effective scale contains zero")
        codes = torch.round(
            weight_selected / effective_scale + alpha * rounding_selected
        ).clamp(-maxq, maxq - 1)
        return codes * effective_scale

    anchor = qdq(0.0)
    anchor_losses = importance_selected * (weight_selected - anchor).square()
    anchor_error = anchor_losses.mean().clamp_min(eps)

    def metrics(alpha: float) -> tuple[float, float, float, float]:
        candidate = qdq(alpha)
        displacement = (
            importance_selected * (candidate - anchor).square()
        ).mean() / anchor_error
        change = importance_selected * (weight_selected - candidate).square() - anchor_losses
        debit = change.clamp_min(0.0).mean() / anchor_error
        credit = (-change).clamp_min(0.0).mean() / anchor_error
        excess = debit - credit_rate * credit
        return tuple(float(value.cpu()) for value in (displacement, excess, debit, credit))

    candidate_displacement, candidate_excess, candidate_debit, candidate_credit = metrics(1.0)
    chosen_alpha = 1.0
    chosen_displacement = candidate_displacement
    chosen_excess = candidate_excess
    if (
        candidate_displacement > max_displacement_ratio
        or candidate_excess > max_excess_ratio
    ):
        chosen_alpha = 0.0
        chosen_displacement = 0.0
        chosen_excess = 0.0
        for step in range(1, grid_steps + 1):
            alpha = step / grid_steps
            displacement, excess, _, _ = metrics(alpha)
            if (
                displacement <= max_displacement_ratio
                and excess <= max_excess_ratio
                and alpha >= chosen_alpha
            ):
                chosen_alpha = alpha
                chosen_displacement = displacement
                chosen_excess = excess
        rounding.mul_(chosen_alpha)
        scale.copy_(1.0 + chosen_alpha * (scale - 1.0))

    return DualCertificateProjectionOutput(
        alpha=chosen_alpha,
        candidate_displacement_ratio=candidate_displacement,
        projected_displacement_ratio=chosen_displacement,
        candidate_excess_ratio=candidate_excess,
        projected_excess_ratio=chosen_excess,
        candidate_debit_ratio=candidate_debit,
        candidate_credit_ratio=candidate_credit,
        sampled_weights=selected_count,
        projected=chosen_alpha < 1.0,
    )


def resolve_layer_trust_bounds(
    block_name: str,
    terminal_name: str,
    *,
    rounding_radius: float | None,
    late_rounding_radius: float | None,
    min_scale: float | None,
    late_min_scale: float | None,
    max_scale: float | None,
    depth_power: float,
) -> TrustRegionBounds:
    """Allocate a global code budget toward progressively tighter late blocks."""

    if depth_power <= 0:
        raise ValueError("depth_power must be positive")
    try:
        block_index = int(block_name.split(",")[-1].strip().rsplit(".", 1)[-1])
        terminal_index = int(terminal_name.rsplit(".", 1)[-1])
    except (AttributeError, ValueError) as error:
        raise ValueError(f"cannot parse block indices: {block_name}, {terminal_name}") from error
    if terminal_index <= 0 or not 0 <= block_index <= terminal_index:
        raise ValueError("block index must lie between zero and the terminal index")
    progress = (block_index / terminal_index) ** depth_power

    def interpolate(start: float | None, end: float | None) -> float | None:
        if start is None:
            return None
        target = start if end is None else end
        return start + (target - start) * progress

    return TrustRegionBounds(
        rounding_radius=interpolate(rounding_radius, late_rounding_radius),
        min_scale=interpolate(min_scale, late_min_scale),
        max_scale=max_scale,
    )
