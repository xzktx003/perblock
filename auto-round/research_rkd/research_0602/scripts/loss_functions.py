"""Distribution losses for research_0602 (stable RKL variants + BBH-focused RCA)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _band_distributions(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build renormalized (K+1)-band distributions aligned to FP top-K + tail."""
    k = min(topk, ref_probs.shape[-1])
    ref_top, ref_idx = torch.topk(ref_probs, k=k, dim=-1)
    quant_top = torch.gather(quant_probs, dim=-1, index=ref_idx)
    ref_tail = torch.clamp_min(1.0 - ref_top.sum(dim=-1, keepdim=True), 0.0)
    quant_tail = torch.clamp_min(1.0 - quant_top.sum(dim=-1, keepdim=True), 0.0)
    p_band = torch.cat([ref_top, ref_tail], dim=-1)
    q_band = torch.cat([quant_top, quant_tail], dim=-1)
    p_band = p_band / torch.clamp_min(p_band.sum(dim=-1, keepdim=True), 1e-30)
    q_band = q_band / torch.clamp_min(q_band.sum(dim=-1, keepdim=True), 1e-30)
    return p_band, q_band


def truncated_renormalized_rkl(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    eps: float = 1e-10,
) -> torch.Tensor:
    """KL(q||p) on renormalized top-K + tail band."""
    p_band, q_band = _band_distributions(ref_probs, quant_probs, topk)
    p_safe = torch.clamp_min(p_band, eps)
    q_safe = torch.clamp_min(q_band, eps)
    rkl = (q_safe * (torch.log(q_safe) - torch.log(p_safe))).sum(dim=-1)
    return rkl.mean()


def capped_hallucination_penalty(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    rel_p_floor: float = 1e-3,
    log_cap: float = 4.0,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Penalize q_i > p_i with capped log-ratio; p floor relative to FP peak."""
    k = min(topk, ref_probs.shape[-1])
    _, top_idx = torch.topk(ref_probs, k=k, dim=-1)
    q_top = torch.gather(quant_probs, dim=-1, index=top_idx)
    p_top = torch.gather(ref_probs, dim=-1, index=top_idx)
    p_peak = ref_probs.max(dim=-1, keepdim=True).values
    p_safe = torch.maximum(p_top, rel_p_floor * p_peak)
    q_safe = torch.clamp_min(q_top, eps)
    log_ratio = torch.log(q_safe) - torch.log(torch.clamp_min(p_safe, eps))
    capped = torch.clamp(log_ratio, min=0.0, max=log_cap)
    mask = (q_top > p_top).to(capped.dtype)
    penalty = (q_top * capped * mask).sum(dim=-1)
    return penalty.mean()


def band_overlap(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Overlap area on K+1 band (same support as T-RKL)."""
    p_band, q_band = _band_distributions(ref_probs, quant_probs, topk)
    overlap = torch.minimum(p_band, q_band).sum(dim=-1)
    return overlap


def reasoning_chain_auxiliary(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    late_weight: float = 0.5,
) -> torch.Tensor:
    """Position- and entropy-weighted (1 - overlap) for long-reasoning sensitivity."""
    p_band, q_band = _band_distributions(ref_probs, quant_probs, topk)
    overlap = torch.minimum(p_band, q_band).sum(dim=-1)
    n_pos = overlap.shape[0]
    if n_pos <= 1:
        pos_w = torch.ones_like(overlap)
    else:
        t = torch.arange(n_pos, device=overlap.device, dtype=overlap.dtype)
        pos_w = (1.0 - late_weight) + late_weight * (t / (n_pos - 1))
    entropy = -(p_band * torch.log(torch.clamp_min(p_band, 1e-30))).sum(dim=-1)
    ent_w = entropy / torch.clamp_min(entropy.mean(), 1e-30)
    loss = ((1.0 - overlap) * pos_w * ent_w).sum() / torch.clamp_min(pos_w.sum(), 1e-30)
    return loss


def js_divergence_band(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Jensen-Shannon on band distributions."""
    p_band, q_band = _band_distributions(ref_probs, quant_probs, topk)
    m = 0.5 * (p_band + q_band)
    p_safe = torch.clamp_min(p_band, eps)
    q_safe = torch.clamp_min(q_band, eps)
    m_safe = torch.clamp_min(m, eps)
    kl_pm = (p_safe * (torch.log(p_safe) - torch.log(m_safe))).sum(dim=-1)
    kl_qm = (q_safe * (torch.log(q_safe) - torch.log(m_safe))).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm)).mean()


def compute_distribution_pair(
    ref_hidden: torch.Tensor,
    quant_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    norm_fn,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ref_h = norm_fn(ref_hidden)
    quant_h = norm_fn(quant_hidden)
    ref_logits = F.linear(ref_h.to(lm_head_weight.dtype), lm_head_weight, lm_head_bias)
    quant_logits = F.linear(quant_h.to(lm_head_weight.dtype), lm_head_weight, lm_head_bias)
    tau = max(temperature, 1e-6)
    ref_probs = torch.softmax(ref_logits.to(torch.float32) / tau, dim=-1)
    quant_probs = torch.softmax(quant_logits.to(torch.float32) / tau, dim=-1)
    return ref_probs, quant_probs
