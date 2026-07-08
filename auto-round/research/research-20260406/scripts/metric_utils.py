#!/usr/bin/env python3
"""GEP (Gradient-Entropy Product) metric utilities.

Computes the GEP score for a token sequence:
    GEP(x) = log(1 + S) * H_norm
where
    S   = sum_l ||grad_l||^2      (total gradient strength)
    H   = -sum_l p_l log(p_l)     (layer entropy, p_l = s_l / S)
    H_norm = H / log(L)           (normalized to [0,1])
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _locate_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Return the list of decoder-layer modules."""
    candidates = [
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "gpt_neox", None), "layers", None),
    ]
    for layers in candidates:
        if layers is not None and len(layers) > 0:
            return list(layers)
    raise RuntimeError("Cannot locate decoder layers.")


def compute_gep(
    model: nn.Module,
    input_ids: torch.Tensor,
    decoder_layers: list[nn.Module] | None = None,
    loss_slice: tuple[int, int] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute GEP for *input_ids* (shape ``[1, T]``).

    Parameters
    ----------
    model : nn.Module
        Causal-LM with a ``.forward(input_ids, labels)`` that returns ``.loss``.
    input_ids : Tensor [1, T]
        Token ids (already on the correct device).
    decoder_layers : list[nn.Module] | None
        Pre-resolved decoder layers (avoids repeated lookup).
    loss_slice : (start, end) | None
        If given, only compute loss on ``labels[start:end]``
        (useful for chunk-level scoring).

    Returns
    -------
    gep : float
        The GEP score.
    info : dict
        Detailed per-layer metrics.
    """
    if decoder_layers is None:
        decoder_layers = _locate_decoder_layers(model)

    L = len(decoder_layers)
    grad_norms_sq: list[float] = [0.0] * L
    hooks = []

    def _make_hook(idx: int):
        def hook_fn(_module, _grad_input, grad_output):
            g = grad_output[0]  # (batch, seq, hidden)
            if g is not None:
                grad_norms_sq[idx] = float(g.float().pow(2).sum().item())
        return hook_fn

    for i, layer in enumerate(decoder_layers):
        hooks.append(layer.register_full_backward_hook(_make_hook(i)))

    try:
        model.zero_grad()
        labels = input_ids.clone()
        if loss_slice is not None:
            mask = torch.full_like(labels, -100)
            mask[:, loss_slice[0]:loss_slice[1]] = labels[:, loss_slice[0]:loss_slice[1]]
            labels = mask
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    S = sum(grad_norms_sq)
    loss_val = float(loss.item())

    if S < 1e-30 or L < 2:
        return 0.0, {"gep": 0.0, "total_strength": S, "log_strength": 0.0,
                      "layer_entropy": 0.0, "normalized_entropy": 0.0,
                      "loss": loss_val, "layer_strengths": grad_norms_sq}

    p = [s / S for s in grad_norms_sq]
    H = -sum(pi * math.log(pi + 1e-30) for pi in p)
    H_norm = H / math.log(L)
    log_S = math.log(1.0 + S)
    gep = log_S * H_norm

    return gep, {
        "gep": gep,
        "total_strength": S,
        "log_strength": log_S,
        "layer_entropy": H,
        "normalized_entropy": H_norm,
        "loss": loss_val,
        "layer_strengths": grad_norms_sq,
    }


def compute_mean_logprob(
    model: nn.Module,
    input_ids: torch.Tensor,
    start: int = 0,
) -> float:
    """Return mean token log-probability from position *start* onward."""
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits  # (1, T, V)
    log_probs = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:]
    token_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    if start > 0:
        token_lp = token_lp[:, start - 1:]
    return float(token_lp.mean().item())
