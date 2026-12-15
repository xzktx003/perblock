"""Differentiable option scores and sparse-action margin diagnostics.

These are local response estimates, not finite-step safety certificates.
Tokenization must come from the evaluation harness's context/continuation pair.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def continuation_score(logits, input_ids, context_tokens, *, choice_characters=None):
    """Score one unpadded causal sequence, excluding all context targets.

    ``choice_characters`` is len(original choice), excluding the harness-added
    delimiter. ARC acc_norm divides by this length, not continuation tokens.
    """
    if input_ids.ndim != 1 or logits.ndim != 2 or logits.shape[0] != len(input_ids):
        raise ValueError('expected matching unbatched sequence logits and input ids')
    if not 1 <= context_tokens < len(input_ids):
        raise ValueError('nonempty context and continuation required')
    if choice_characters is not None and choice_characters <= 0:
        raise ValueError('positive choice character count required')
    selected = logits[context_tokens - 1:-1].float()
    targets = input_ids[context_tokens:]
    score = -F.cross_entropy(selected, targets, reduction='sum')
    return score if choice_characters is None else score / choice_characters


def anchor_margin_responses(scores, option_responses):
    """Return anchor-vs-every-competitor margins and directional derivatives.

    scores: [options]; option_responses: [options, actions]. Anchor identity is
    frozen from scores. An exact anchor tie is rejected, not declared safe.
    """
    if scores.ndim != 1 or scores.numel() < 2:
        raise ValueError('at least two option scores required')
    if option_responses.ndim != 2 or option_responses.shape[0] != scores.numel():
        raise ValueError('option response shape mismatch')
    if not torch.isfinite(scores).all() or not torch.isfinite(option_responses).all():
        raise ValueError('finite scores and responses required')
    winner = int(scores.detach().argmax())
    competitors = [j for j in range(len(scores)) if j != winner]
    margins = scores[winner] - scores[competitors]
    if not (margins > 0).all():
        raise ValueError('anchor tie has no strictly positive margin')
    return winner, competitors, margins, option_responses[winner] - option_responses[competitors]


def sparse_linear_response(inputs, output_gradient, displacement):
    """Contract d(score)/d(output) with the actual dequantized sparse ΔW X.

    A single score backward can collect this for every layer without applying
    any candidate qweight. ΔW must include the quantizer's real dtype rounding.
    """
    if inputs.shape[:-1] != output_gradient.shape[:-1]:
        raise ValueError('input and gradient batch dimensions differ')
    if displacement.layout != torch.sparse_coo or displacement.ndim != 2:
        raise ValueError('sparse COO displacement required')
    if displacement.shape != (output_gradient.shape[-1], inputs.shape[-1]):
        raise ValueError('displacement shape mismatch')
    x = inputs.detach().reshape(-1, inputs.shape[-1]).float()
    g = output_gradient.detach().reshape(-1, output_gradient.shape[-1]).float()
    response = torch.sparse.mm(displacement.detach().float().coalesce(), x.t()).t()
    return (g.double() * response.double()).sum()
