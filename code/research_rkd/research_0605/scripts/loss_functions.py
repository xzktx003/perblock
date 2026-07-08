"""Proper band-RKL losses for research_0605 (per-block distillation via norm+head)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _band_distributions(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP-ranked top-K + tail bucket, each renormalized to sum=1."""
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


def _apply_relative_p_floor(p_band: torch.Tensor, rel_p_floor: float) -> torch.Tensor:
    if rel_p_floor <= 0.0:
        return p_band
    p_peak = p_band.max(dim=-1, keepdim=True).values
    p_safe = torch.maximum(p_band, rel_p_floor * p_peak)
    return p_safe / torch.clamp_min(p_safe.sum(dim=-1, keepdim=True), 1e-30)


def band_rkl(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    eps: float = 1e-10,
    rel_p_floor: float = 0.0,
) -> torch.Tensor:
    """KL(q||p) on renormalized (K+1)-band; always >= 0 on the simplex."""
    p_band, q_band = _band_distributions(ref_probs, quant_probs, topk)
    p_band = _apply_relative_p_floor(p_band, rel_p_floor)
    p_safe = torch.clamp_min(p_band, eps)
    q_safe = torch.clamp_min(q_band, eps)
    rkl = (q_safe * (torch.log(q_safe) - torch.log(p_safe))).sum(dim=-1)
    return rkl.mean()


def naive_rkl(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    clip_min: float = 1e-8,
) -> torch.Tensor:
    """0601 reproduction: unrenormalized top-K sum q log(q/p); can go negative."""
    k = min(topk, ref_probs.shape[-1])
    _, top_idx = torch.topk(ref_probs, k=k, dim=-1)
    q_top = torch.gather(quant_probs, dim=-1, index=top_idx)
    p_top = torch.gather(ref_probs, dim=-1, index=top_idx)
    q_safe = torch.clamp_min(q_top, clip_min)
    p_safe = torch.clamp_min(p_top, clip_min)
    rkl = q_safe * (torch.log(q_safe) - torch.log(p_safe))
    return rkl.sum(dim=-1).mean()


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
