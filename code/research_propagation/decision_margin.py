"""Decision-boundary preservation losses for quantizer-only distillation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def teacher_margin_hinge(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    *,
    margin_cap: float = 4.0,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Penalize failure to retain the FP teacher's top-1 log-probability gap.

    The competing quantized token is the highest-probability token other than
    the teacher top-1.  Inverse-gap weighting emphasizes fragile teacher
    decisions without ignoring confident decisions.  Teacher-derived targets
    and weights are detached; gradients flow only through ``quant_probs``.
    """

    if ref_probs.shape != quant_probs.shape:
        raise ValueError(
            f"probability shape mismatch: {tuple(ref_probs.shape)} != {tuple(quant_probs.shape)}"
        )
    if ref_probs.ndim < 2 or ref_probs.shape[-1] < 2:
        raise ValueError("probability tensors must have a vocabulary dimension of at least two")
    if margin_cap <= 0.0:
        raise ValueError("margin_cap must be positive")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    ref_top_values, ref_top_indices = torch.topk(ref_probs.detach(), k=2, dim=-1)
    teacher_index = ref_top_indices[..., 0:1]
    teacher_margin = (
        torch.log(ref_top_values[..., 0].clamp_min(eps))
        - torch.log(ref_top_values[..., 1].clamp_min(eps))
    ).clamp(max=margin_cap)

    quant_top_values, quant_top_indices = torch.topk(quant_probs, k=2, dim=-1)
    quant_teacher = quant_probs.gather(-1, teacher_index).squeeze(-1).clamp_min(eps)
    top_is_teacher = quant_top_indices[..., 0].eq(teacher_index.squeeze(-1))
    quant_competitor = torch.where(
        top_is_teacher,
        quant_top_values[..., 1],
        quant_top_values[..., 0],
    ).clamp_min(eps)
    quant_margin = torch.log(quant_teacher) - torch.log(quant_competitor)

    fragility_weight = (1.0 / (1.0 + teacher_margin)).detach()
    violation = F.relu(teacher_margin.detach() - quant_margin)
    return (fragility_weight * violation).sum() / fragility_weight.sum().clamp_min(eps)
