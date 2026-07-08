"""Hidden-state alignment losses for LOQ middle layers (research_0609)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

_PROBE_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _select_hidden(
    output_q: torch.Tensor,
    current_output: torch.Tensor,
    indices: torch.Tensor,
    attention_mask,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if attention_mask:
        mask = [attention_mask[i] for i in indices]
        mask = torch.cat(mask, dim=0).to(device).unsqueeze(-1)
        ref = (current_output * mask).to(torch.float32)
        quant = (output_q * mask).to(torch.float32)
    else:
        ref = current_output.to(torch.float32)
        quant = output_q.to(torch.float32)
    return ref, quant


def hidden_mse(ref: torch.Tensor, quant: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(quant, ref)


def hidden_cosine(ref: torch.Tensor, quant: torch.Tensor) -> torch.Tensor:
    ref_flat = ref.reshape(-1, ref.shape[-1])
    quant_flat = quant.reshape(-1, quant.shape[-1])
    cos = F.cosine_similarity(ref_flat, quant_flat, dim=-1)
    return (1.0 - cos).mean()


def hidden_mse_cos(
    ref: torch.Tensor,
    quant: torch.Tensor,
    gamma: float = 0.1,
) -> torch.Tensor:
    return hidden_mse(ref, quant) + gamma * hidden_cosine(ref, quant)


def hidden_huber(
    ref: torch.Tensor,
    quant: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    return F.huber_loss(quant, ref, delta=delta)


def hidden_norm_mse(ref: torch.Tensor, quant: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-token RMS normalization before MSE — align shape not absolute scale."""
    ref_norm = ref / (ref.norm(dim=-1, keepdim=True) + eps)
    quant_norm = quant / (quant.norm(dim=-1, keepdim=True) + eps)
    return F.mse_loss(quant_norm, ref_norm)


def _get_probe_matrix(hidden_dim: int, probe_dim: int, seed: int, device) -> torch.Tensor:
    key = (hidden_dim, probe_dim, seed)
    if key not in _PROBE_CACHE:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        mat = torch.randn(probe_dim, hidden_dim, generator=gen)
        mat = mat / mat.norm(dim=-1, keepdim=True)
        _PROBE_CACHE[key] = mat
    return _PROBE_CACHE[key].to(device)


def hidden_linear_probe(
    ref: torch.Tensor,
    quant: torch.Tensor,
    probe_dim: int = 256,
    seed: int = 42,
) -> torch.Tensor:
    hidden_dim = ref.shape[-1]
    probe = _get_probe_matrix(hidden_dim, probe_dim, seed, ref.device)
    ref_proj = ref @ probe.T
    quant_proj = quant @ probe.T
    return F.mse_loss(quant_proj, ref_proj)


HIDDEN_OBJECTIVES = {
    "H0_mse": "mse",
    "mse": "mse",
    "H1_mse_cos": "mse_cos",
    "mse_cos": "mse_cos",
    "H2_cosine": "cosine",
    "cosine": "cosine",
    "H3_huber": "huber",
    "huber": "huber",
    "H4_norm_mse": "norm_mse",
    "norm_mse": "norm_mse",
    "H6_linear_probe": "linear_probe",
    "linear_probe": "linear_probe",
}


def compute_hidden_loss(
    objective: str,
    output_q: torch.Tensor,
    current_output: torch.Tensor,
    indices: torch.Tensor,
    attention_mask,
    device,
    *,
    gamma_cos: float = 0.1,
    huber_delta: float = 1.0,
    probe_dim: int = 256,
    probe_seed: int = 42,
) -> torch.Tensor:
    kind = HIDDEN_OBJECTIVES.get(objective, objective)
    ref, quant = _select_hidden(output_q, current_output, indices, attention_mask, device)

    if kind == "mse":
        return hidden_mse(ref, quant)
    if kind == "mse_cos":
        return hidden_mse_cos(ref, quant, gamma=gamma_cos)
    if kind == "cosine":
        return hidden_cosine(ref, quant)
    if kind == "huber":
        return hidden_huber(ref, quant, delta=huber_delta)
    if kind == "norm_mse":
        return hidden_norm_mse(ref, quant)
    if kind == "linear_probe":
        return hidden_linear_probe(ref, quant, probe_dim=probe_dim, seed=probe_seed)
    raise ValueError(f"unknown hidden objective: {objective}")
