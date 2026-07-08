"""Hidden losses for RLAS: recurrence-position + delta-path alignment."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[3]
RESEARCH_0609 = WORKSPACE / "research_rkd" / "research_0609" / "scripts"
if str(RESEARCH_0609) not in sys.path:
    sys.path.insert(0, str(RESEARCH_0609))

from hidden_losses import (  # noqa: E402
    _select_hidden,
    compute_hidden_loss as _base_compute_hidden_loss,
    hidden_cosine,
    hidden_huber,
    hidden_norm_mse,
)


def _reshape_sequences(
    ref: torch.Tensor,
    quant: torch.Tensor,
    *,
    seqlen: int | None,
    attention_mask,
    indices,
    device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if seqlen and ref.dim() == 2 and ref.shape[0] % seqlen == 0:
        batch = ref.shape[0] // seqlen
        ref = ref.view(batch, seqlen, -1)
        quant = quant.view(batch, seqlen, -1)
        if attention_mask:
            mask = [attention_mask[i] for i in indices]
            mask = torch.cat(mask, dim=0).to(device)
            if mask.dim() == 1:
                mask = mask.view(batch, seqlen)
            elif mask.numel() == batch * seqlen:
                mask = mask.view(batch, seqlen)
            else:
                mask = mask.float()
        else:
            mask = torch.ones(batch, seqlen, device=ref.device, dtype=ref.dtype)
        return ref, quant, mask

    if ref.dim() == 2:
        ref = ref.unsqueeze(0)
        quant = quant.unsqueeze(0)
    mask = None
    if attention_mask:
        mask = [attention_mask[i] for i in indices]
        mask = torch.cat(mask, dim=0).to(device).unsqueeze(-1)
        if mask.shape[0] == ref.shape[0] * ref.shape[1]:
            mask = mask.view(ref.shape[0], ref.shape[1])
    return ref, quant, mask


def _weighted_norm_cos_tokens(
    ref: torch.Tensor,
    quant: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    gamma: float,
    eps: float,
) -> torch.Tensor:
    ref_n = ref / (ref.norm(dim=-1, keepdim=True) + eps)
    quant_n = quant / (quant.norm(dim=-1, keepdim=True) + eps)
    mse_t = ((quant_n - ref_n) ** 2).mean(dim=-1)
    cos_t = 1.0 - F.cosine_similarity(
        ref.reshape(-1, ref.shape[-1]),
        quant.reshape(-1, quant.shape[-1]),
        dim=-1,
    ).view(ref.shape[0], ref.shape[1])
    per_t = mse_t + gamma * cos_t
    w = weights.view(1, -1).expand_as(per_t)
    if mask is not None:
        m = mask.to(per_t.dtype)
        denom = (w * m).sum().clamp_min(1.0)
        return (w * m * per_t).sum() / denom
    return (w * per_t).mean()


def hidden_recurrence_norm_cos(
    ref: torch.Tensor,
    quant: torch.Tensor,
    *,
    gamma: float = 0.1,
    power: float = 2.0,
    eps: float = 1e-6,
    seqlen: int | None = None,
    attention_mask=None,
    indices=None,
    device=None,
) -> torch.Tensor:
    """Position-weighted norm+cos on h, plus delta-path term (GatedDeltaNet recurrence)."""
    ref, quant, mask = _reshape_sequences(
        ref, quant, seqlen=seqlen, attention_mask=attention_mask, indices=indices, device=device
    )
    _batch, seq_len, _hidden = ref.shape
    pos = torch.arange(seq_len, device=ref.device, dtype=ref.dtype)
    w_h = ((pos + 1) / seq_len) ** power
    w_h = w_h / w_h.sum()
    loss_h = _weighted_norm_cos_tokens(ref, quant, w_h, mask, gamma=gamma, eps=eps)

    if seq_len < 2:
        return loss_h

    d_ref = ref[:, 1:, :] - ref[:, :-1, :]
    d_quant = quant[:, 1:, :] - quant[:, :-1, :]
    pos_d = torch.arange(seq_len - 1, device=ref.device, dtype=ref.dtype)
    w_d = ((pos_d + 2) / seq_len) ** power
    w_d = w_d / w_d.sum()
    mask_d = mask[:, 1:] * mask[:, :-1] if mask is not None else None
    loss_d = _weighted_norm_cos_tokens(d_ref, d_quant, w_d, mask_d, gamma=gamma, eps=eps)
    return 0.5 * loss_h + 0.5 * loss_d


def hidden_chain_exit_norm_cos(ref, quant, *, gamma: float = 0.1, eps: float = 1e-6):
    """Norm + cosine at chain exit — direction/scale without pile tail position bias."""
    ref_n = ref / (ref.norm(dim=-1, keepdim=True) + eps)
    quant_n = quant / (quant.norm(dim=-1, keepdim=True) + eps)
    mse = F.mse_loss(quant_n, ref_n)
    cos = hidden_cosine(ref, quant)
    return mse + gamma * cos


def compute_hidden_loss(objective, output_q, current_output, indices, attention_mask, device, **kwargs):
    if objective == "chain_exit_norm_cos":
        ref, quant = _select_hidden(output_q, current_output, indices, attention_mask, device)
        return hidden_chain_exit_norm_cos(ref, quant, gamma=kwargs.get("gamma_cos", 0.1))
    if objective == "recurrence_norm_cos":
        ref, quant = _select_hidden(output_q, current_output, indices, attention_mask, device)
        return hidden_recurrence_norm_cos(
            ref,
            quant,
            gamma=kwargs.get("gamma_cos", 0.1),
            power=kwargs.get("recurrence_power", 2.0),
            seqlen=kwargs.get("seqlen"),
            attention_mask=attention_mask,
            indices=indices,
            device=device,
        )
    base_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k in ("gamma_cos", "huber_delta", "probe_dim", "probe_seed")
    }
    return _base_compute_hidden_loss(
        objective, output_q, current_output, indices, attention_mask, device, **base_kwargs
    )


__all__ = ["compute_hidden_loss", "hidden_recurrence_norm_cos", "hidden_norm_mse"]
