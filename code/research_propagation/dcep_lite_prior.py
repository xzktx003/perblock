"""CPU-only DCEP-Lite block prior.

DCEP-Lite is a cheap, candidate-free prefilter for deciding which decoder
blocks are worth materialising later.  It scores legal one-code W3/G128 moves
directly on the anchor code grid.  The core signal is not ordinary signed
saliency: a coordinate can contribute only when a discrete neighbouring code is
reachable, and its contribution is weighted by both boundary slack and an
activation/cotangent block-response approximation.

Positive scores mean "predicted task-loss decrease if this block is allowed to
move toward its source/response-preferred adjacent code".  The functions are
pure CPU tensor transforms: they do not read held-out data, write checkpoints,
or instantiate AutoRound wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch


@dataclass(frozen=True)
class DceLiteScore:
    """Auditable score for one block."""

    block: int
    score: float
    signed_event_gain: float
    event_gain_upper_bound: float
    displacement_gain: float
    reachable_events: int
    blocked_events: int
    potential_events: int
    total_codes: int
    mean_boundary_factor: float
    max_boundary_factor: float
    cost: Mapping[str, Any]
    modules: tuple[Mapping[str, Any], ...]


def signed_w3_range(bits: int = 3, *, signed: bool = False) -> tuple[int, int]:
    """Return the legal stored code range for W-bit codes.

    Packed AutoGPTQ/AutoRound W3 checkpoints store symmetric values in the
    unsigned integer container ``0..7`` (the zero-point is carried separately),
    so the deployment-facing default is unsigned storage.  Signed ``-4..3``
    coordinates remain available for callers that have already recentered the
    code grid.
    """

    if isinstance(bits, bool) or bits < 1:
        raise ValueError("bits must be a positive integer")
    if signed:
        limit = 2 ** (bits - 1)
        return -limit, limit - 1
    return 0, 2**bits - 1


def _finite_tensor(value: Any, *, name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=dtype, device="cpu")
    if tensor.numel() == 0 or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite and non-empty")
    return tensor


def _code_tensor(value: Any, *, name: str = "codes") -> torch.Tensor:
    tensor = torch.as_tensor(value, device="cpu")
    if tensor.ndim != 2 or tensor.numel() == 0:
        raise ValueError(f"{name} must be a non-empty rank-2 tensor")
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise ValueError(f"{name} must use an integer dtype")
    return tensor.to(torch.int64)


def _validate_codes(codes: torch.Tensor, *, code_min: int, code_max: int) -> None:
    if code_min >= code_max:
        raise ValueError("code_min must be smaller than code_max")
    if bool((codes < code_min).any() or (codes > code_max).any()):
        raise ValueError(f"codes outside legal range [{code_min}, {code_max}]")


def expand_group_scale(
    scale: Any,
    *,
    codes: Any,
    group_size: int = 128,
    name: str = "scale",
) -> torch.Tensor:
    """Broadcast scalar/per-group scales to the full code grid.

    Accepted layouts are scalar, ``codes.shape``, ``[out_features, groups]``,
    ``[groups, out_features]``, or a one-dimensional group vector.
    """

    if isinstance(group_size, bool) or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    code_grid = _code_tensor(codes)
    out_features, in_features = code_grid.shape
    groups = math.ceil(in_features / group_size)
    tensor = _finite_tensor(scale, name=name)
    if tensor.numel() == 1:
        expanded = torch.full(code_grid.shape, float(tensor.item()), dtype=torch.float32)
    elif tuple(tensor.shape) == tuple(code_grid.shape):
        expanded = tensor.float()
    elif tensor.shape == (out_features, groups):
        expanded = tensor.float().repeat_interleave(group_size, dim=1)[:, :in_features]
    elif tensor.shape == (groups, out_features):
        expanded = tensor.float().t().contiguous().repeat_interleave(group_size, dim=1)[:, :in_features]
    elif tensor.ndim == 1 and tensor.numel() == groups:
        expanded = tensor.float().reshape(1, groups).repeat(out_features, 1)
        expanded = expanded.repeat_interleave(group_size, dim=1)[:, :in_features]
    else:
        raise ValueError(f"{name} shape {tuple(tensor.shape)} cannot broadcast to codes {tuple(code_grid.shape)}")
    if not torch.isfinite(expanded).all() or bool((expanded == 0).any()):
        raise ValueError(f"{name} must be finite and nonzero after broadcasting")
    return expanded


def response_from_summaries(
    activation_summary: Any,
    gradient_summary: Any,
    scale_grid: torch.Tensor,
) -> torch.Tensor:
    """Approximate ``d loss / d (+1 code)`` from activation and cotangent summaries."""

    if scale_grid.ndim != 2:
        raise ValueError("scale_grid must be rank-2")
    out_features, in_features = scale_grid.shape
    activation = _finite_tensor(activation_summary, name="activation_summary")
    gradient = _finite_tensor(gradient_summary, name="gradient_summary")
    if activation.ndim == 0:
        activation = activation.reshape(1).repeat(in_features)
    if gradient.ndim == 0:
        gradient = gradient.reshape(1).repeat(out_features)
    if activation.ndim != 1 or activation.numel() != in_features:
        raise ValueError("activation_summary must be scalar or have length equal to input features")
    if gradient.ndim != 1 or gradient.numel() != out_features:
        raise ValueError("gradient_summary must be scalar or have length equal to output features")
    # A +1 code changes the dequantized weight by one scale unit.  A diagonal
    # first-order block response therefore uses the outer product of output
    # cotangent and input activation summaries, multiplied by that scale.
    return gradient.reshape(out_features, 1).float() * activation.reshape(1, in_features).float() * scale_grid.float()


def displacement_gain(block_displacement: Any | None, block_cotangent: Any | None) -> float:
    """Return ``-<FP-anchor displacement, anchor cotangent>`` when provided."""

    if block_displacement is None and block_cotangent is None:
        return 0.0
    if block_displacement is None or block_cotangent is None:
        raise ValueError("block_displacement and block_cotangent must be provided together")
    displacement = _finite_tensor(block_displacement, name="block_displacement")
    cotangent = _finite_tensor(block_cotangent, name="block_cotangent")
    if displacement.shape != cotangent.shape:
        raise ValueError("block_displacement and block_cotangent shapes differ")
    return -float((displacement.float() * cotangent.float()).sum().item())


def score_module_boundary_response(
    *,
    codes: Any,
    scale: Any,
    activation_summary: Any,
    gradient_summary: Any,
    source_anchor_weight_delta: Any | None = None,
    response_per_code: Any | None = None,
    bits: int = 3,
    signed_codes: bool = False,
    group_size: int = 128,
    module_name: str = "",
) -> dict[str, Any]:
    """Score one quantized module on the legal adjacent-code event grid.

    Formula for coordinate ``i,j``:

    ``r_ij = d loss / d(+1 code)`` from activation/cotangent summaries.
    ``s_ij`` is either the source-directed adjacent-code sign
    ``sign(delta_w / scale)`` or, without a source delta, the task-descent sign
    ``-sign(r_ij)``.  Only legal neighbours ``code+s`` are reachable.  The
    contribution is ``-s*r * need/slack`` where ``slack`` is the remaining
    integer distance to the boundary in the chosen direction.
    """

    code_min, code_max = signed_w3_range(bits, signed=signed_codes)
    code_grid = _code_tensor(codes)
    _validate_codes(code_grid, code_min=code_min, code_max=code_max)
    scale_grid = expand_group_scale(scale, codes=code_grid, group_size=group_size)
    if response_per_code is None:
        response = response_from_summaries(activation_summary, gradient_summary, scale_grid)
    else:
        response = _finite_tensor(response_per_code, name="response_per_code")
        if response.shape != code_grid.shape:
            raise ValueError("response_per_code shape must match codes")
        response = response.float()

    if source_anchor_weight_delta is None:
        direction = -torch.sign(response).to(torch.int64)
        normalized_need = (response != 0).float()
        direction_basis = "task_response_descent"
    else:
        delta = _finite_tensor(source_anchor_weight_delta, name="source_anchor_weight_delta")
        if delta.shape != code_grid.shape:
            raise ValueError("source_anchor_weight_delta shape must match codes")
        target_code_delta = delta.float() / scale_grid.float()
        direction = torch.sign(target_code_delta).to(torch.int64)
        normalized_need = target_code_delta.abs().clamp(max=1.0)
        direction_basis = "source_anchor_weight_delta"

    positive_slack = (code_max - code_grid).clamp_min(0)
    negative_slack = (code_grid - code_min).clamp_min(0)
    desired_slack = torch.where(direction > 0, positive_slack, negative_slack)
    potential = direction != 0
    legal = potential & (desired_slack > 0)
    boundary_factor = torch.zeros_like(response, dtype=torch.float32)
    boundary_factor[legal] = normalized_need[legal].float() / desired_slack[legal].float()
    event_gain = -direction.float() * response.float() * boundary_factor
    signed_gain = float(event_gain[legal].sum().item())
    upper_bound = float((response.float().abs() * boundary_factor).sum().item())
    reachable = int(legal.sum().item())
    potential_events = int(potential.sum().item())
    blocked = potential_events - reachable
    active_factor = boundary_factor[legal]
    return {
        "module": module_name,
        "shape": list(code_grid.shape),
        "direction_basis": direction_basis,
        "score": signed_gain,
        "signed_event_gain": signed_gain,
        "event_gain_upper_bound": upper_bound,
        "reachable_events": reachable,
        "blocked_events": blocked,
        "potential_events": potential_events,
        "total_codes": int(code_grid.numel()),
        "positive_reachable_events": int((legal & (direction > 0)).sum().item()),
        "negative_reachable_events": int((legal & (direction < 0)).sum().item()),
        "mean_boundary_factor": float(active_factor.mean().item()) if reachable else 0.0,
        "max_boundary_factor": float(active_factor.max().item()) if reachable else 0.0,
        "response_l1_reachable": float(response.float().abs()[legal].sum().item()) if reachable else 0.0,
        "scale_abs_mean": float(scale_grid.float().abs().mean().item()),
    }


def score_block(
    block: int,
    modules: Sequence[Mapping[str, Any]],
    *,
    bits: int = 3,
    signed_codes: bool = False,
    group_size: int = 128,
    block_displacement: Any | None = None,
    block_cotangent: Any | None = None,
    displacement_weight: float = 0.0,
) -> DceLiteScore:
    """Aggregate module-level boundary-response scores into one block score."""

    if isinstance(block, bool) or int(block) < 0:
        raise ValueError("block must be a non-negative integer")
    if not modules:
        raise ValueError("modules must be non-empty")
    if not math.isfinite(displacement_weight) or displacement_weight < 0:
        raise ValueError("displacement_weight must be finite and non-negative")
    rows = []
    for index, module in enumerate(modules):
        rows.append(
            score_module_boundary_response(
                codes=module["codes"],
                scale=module["scale"],
                activation_summary=module["activation_summary"],
                gradient_summary=module["gradient_summary"],
                source_anchor_weight_delta=module.get("source_anchor_weight_delta"),
                response_per_code=module.get("response_per_code"),
                bits=bits,
                signed_codes=signed_codes,
                group_size=group_size,
                module_name=str(module.get("module", f"module_{index}")),
            )
        )
    event_gain = float(sum(float(row["signed_event_gain"]) for row in rows))
    upper_bound = float(sum(float(row["event_gain_upper_bound"]) for row in rows))
    disp_gain = displacement_gain(block_displacement, block_cotangent)
    total_reachable = sum(int(row["reachable_events"]) for row in rows)
    total_potential = sum(int(row["potential_events"]) for row in rows)
    total_codes = sum(int(row["total_codes"]) for row in rows)
    active_factors = [
        (float(row["mean_boundary_factor"]), int(row["reachable_events"]), float(row["max_boundary_factor"]))
        for row in rows
        if int(row["reachable_events"]) > 0
    ]
    weighted_mean_factor = (
        sum(mean * count for mean, count, _max in active_factors) / max(total_reachable, 1)
        if active_factors
        else 0.0
    )
    max_factor = max((_max for _mean, _count, _max in active_factors), default=0.0)
    return DceLiteScore(
        block=int(block),
        score=event_gain + displacement_weight * disp_gain,
        signed_event_gain=event_gain,
        event_gain_upper_bound=upper_bound,
        displacement_gain=disp_gain,
        reachable_events=total_reachable,
        blocked_events=total_potential - total_reachable,
        potential_events=total_potential,
        total_codes=total_codes,
        mean_boundary_factor=float(weighted_mean_factor),
        max_boundary_factor=float(max_factor),
        cost={
            "candidate_checkpoints_written": 0,
            "autoround_wrappers_instantiated": 0,
            "vjp_calls": 0,
            "heldout_reads": 0,
            "scored_modules": len(rows),
            "scored_codes": total_codes,
        },
        modules=tuple(rows),
    )


def rank_blocks(
    block_inputs: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    top_k: int,
    bits: int = 3,
    signed_codes: bool = False,
    group_size: int = 128,
) -> dict[str, Any]:
    """Score and return a deterministic top-k block shortlist."""

    if isinstance(top_k, bool) or not 1 <= top_k <= len(block_inputs):
        raise ValueError("top_k must be in [1, number of blocks]")
    scores = [
        score_block(
            int(block),
            modules,
            bits=bits,
            signed_codes=signed_codes,
            group_size=group_size,
        )
        for block, modules in block_inputs.items()
    ]
    ranked = sorted(scores, key=lambda row: (-row.score, row.block))
    return {
        "method": "DCEP-Lite-boundary-response-prior",
        "top_k": int(top_k),
        "selected_blocks": [row.block for row in ranked[:top_k]],
        "scores": [row.__dict__ for row in ranked],
        "cost": {
            "candidate_checkpoints_written": 0,
            "autoround_wrappers_instantiated": 0,
            "vjp_calls": 0,
            "heldout_reads": 0,
            "scored_blocks": len(scores),
            "scored_modules": sum(int(row.cost["scored_modules"]) for row in scores),
            "scored_codes": sum(int(row.cost["scored_codes"]) for row in scores),
        },
    }
