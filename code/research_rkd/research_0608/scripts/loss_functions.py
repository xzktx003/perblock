"""Band-RKL + forward-KL joint losses for research_0608."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_BASE_PATH = Path(__file__).resolve().parents[1].parent / "research_0605" / "scripts" / "loss_functions.py"
_spec = importlib.util.spec_from_file_location("loss_functions_0605", _BASE_PATH)
_base = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_base)

_apply_relative_p_floor = _base._apply_relative_p_floor
_band_distributions = _base._band_distributions
band_rkl = _base.band_rkl
compute_distribution_pair = _base.compute_distribution_pair
naive_rkl = _base.naive_rkl

import torch

__all__ = [
    "band_rkl",
    "naive_rkl",
    "compute_distribution_pair",
    "forward_kl_band",
    "full_kl_qp",
    "band_rkl_kl_joint",
]


def forward_kl_band(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    eps: float = 1e-10,
    rel_p_floor: float = 0.0,
) -> torch.Tensor:
    """KL(p||q) on FP-ranked (K+1)-band; mode-covering complement to band-RKL."""
    p_band, q_band = _band_distributions(ref_probs, quant_probs, topk)
    p_band = _apply_relative_p_floor(p_band, rel_p_floor)
    p_safe = torch.clamp_min(p_band, eps)
    q_safe = torch.clamp_min(q_band, eps)
    fkl = (p_safe * (torch.log(p_safe) - torch.log(q_safe))).sum(dim=-1)
    return fkl.mean()


def full_kl_qp(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    eps: float = 1e-10,
) -> torch.Tensor:
    """KL(q||p) on full vocabulary (proper simplex)."""
    p_safe = torch.clamp_min(ref_probs, eps)
    q_safe = torch.clamp_min(quant_probs, eps)
    return (q_safe * (torch.log(q_safe) - torch.log(p_safe))).sum(dim=-1).mean()


def band_rkl_kl_joint(
    ref_probs: torch.Tensor,
    quant_probs: torch.Tensor,
    topk: int,
    lambda_fwd_kl: float = 0.05,
    lambda_full_kl: float = 0.0,
    eps: float = 1e-10,
    rel_p_floor: float = 0.0,
) -> torch.Tensor:
    """L = KL(q||p)_band + λ_fwd·KL(p||q)_band [+ λ_full·KL(q||p)_full]."""
    rkl = band_rkl(ref_probs, quant_probs, topk, eps=eps, rel_p_floor=rel_p_floor)
    fkl = forward_kl_band(ref_probs, quant_probs, topk, eps=eps, rel_p_floor=rel_p_floor)
    loss = rkl + lambda_fwd_kl * fkl
    if lambda_full_kl > 0.0:
        loss = loss + lambda_full_kl * full_kl_qp(ref_probs, quant_probs, eps=eps)
    return loss
