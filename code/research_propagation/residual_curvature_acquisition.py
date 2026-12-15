"""Residual-curvature causal acquisition (RC2A) for pre-generation screening.

RC2A scores a block before expensive candidate-block generation from train-only
fold signatures:

    score_f = first_order_gain_f
              + residual_weight * residual_alignment_f
              - curvature_weight * max(curvature_price_f, 0)

The fold scores are aggregated into a mean and standard error, then converted
to a conservative interval ``[LCB, UCB]`` after adding the supplied measurement
uncertainty.  A block is acquired only when its UCB can still beat the current
incumbent LCB.  This differs from a plain top-k proxy because the selection is
interval- and incumbent-aware: a high raw score can be rejected if downstream
curvature makes the repair unsafe, while an aligned residual can promote a
block when the estimated update is both reachable and statistically plausible.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence


FoldLike = Mapping[str, Any]


@dataclass(frozen=True)
class RC2AConfig:
    """Weights and interval settings for RC2A acquisition."""

    residual_weight: float = 0.35
    curvature_weight: float = 1.0
    uncertainty_weight: float = 1.0
    confidence_z: float = 1.96
    incumbent_margin: float = 0.0
    max_candidates: int | None = None


def _finite_float(row: FoldLike, key: str) -> float:
    if key not in row:
        raise ValueError(f"fold row is missing required key: {key}")
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _finite_nonnegative(row: FoldLike, key: str) -> float:
    value = _finite_float(row, key)
    if value < 0.0:
        raise ValueError(f"{key} must be non-negative")
    return value


def _validate_config(config: RC2AConfig) -> None:
    for key in (
        "residual_weight",
        "curvature_weight",
        "uncertainty_weight",
        "confidence_z",
        "incumbent_margin",
    ):
        value = float(getattr(config, key))
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if config.curvature_weight < 0.0:
        raise ValueError("curvature_weight must be non-negative")
    if config.uncertainty_weight < 0.0:
        raise ValueError("uncertainty_weight must be non-negative")
    if config.confidence_z < 0.0:
        raise ValueError("confidence_z must be non-negative")
    if config.max_candidates is not None and config.max_candidates < 0:
        raise ValueError("max_candidates must be non-negative or None")


def _standard_error(values: Sequence[float], uncertainties: Sequence[float], config: RC2AConfig) -> float:
    count = len(values)
    if count == 0:
        raise ValueError("cannot aggregate an empty fold list")
    mean = sum(values) / count
    if count == 1:
        sample_component = 0.0
    else:
        sample_var = sum((value - mean) ** 2 for value in values) / (count - 1)
        sample_component = sample_var / count
    uncertainty_component = 0.0
    if uncertainties:
        uncertainty_component = sum(value * value for value in uncertainties) / (count * count)
    se = math.sqrt(max(0.0, sample_component + config.uncertainty_weight * uncertainty_component))
    if not math.isfinite(se):
        raise ValueError("non-finite standard error")
    return se


def _fold_score(row: FoldLike, config: RC2AConfig) -> dict[str, float]:
    first_order_gain = _finite_float(row, "first_order_gain")
    residual_alignment = _finite_float(row, "residual_alignment")
    curvature_price = _finite_nonnegative(row, "curvature_price")
    uncertainty = _finite_nonnegative(row, "uncertainty")
    curvature_penalty = config.curvature_weight * curvature_price
    residual_bonus = config.residual_weight * residual_alignment
    score = first_order_gain + residual_bonus - curvature_penalty
    if not math.isfinite(score):
        raise ValueError("non-finite RC2A fold score")
    return {
        "first_order_gain": first_order_gain,
        "residual_alignment": residual_alignment,
        "residual_bonus": residual_bonus,
        "curvature_price": curvature_price,
        "curvature_penalty": curvature_penalty,
        "uncertainty": uncertainty,
        "score": score,
    }


def aggregate_block_scores(
    fold_rows: Iterable[FoldLike],
    *,
    config: RC2AConfig | None = None,
    incumbent_lcb: float | None = None,
) -> list[dict[str, Any]]:
    """Aggregate fold-level RC2A signatures into JSON-serializable block rows.

    Required row keys are ``block``, ``residual_alignment``,
    ``first_order_gain``, ``curvature_price``, and ``uncertainty``.  A ``fold``
    key is optional and is kept only for audit readability.
    """

    cfg = config or RC2AConfig()
    _validate_config(cfg)
    if incumbent_lcb is not None and not math.isfinite(float(incumbent_lcb)):
        raise ValueError("incumbent_lcb must be finite when supplied")

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen = False
    for row in fold_rows:
        seen = True
        if "block" not in row:
            raise ValueError("fold row is missing required key: block")
        block = int(row["block"])
        if block < 0:
            raise ValueError("block must be non-negative")
        scored = _fold_score(row, cfg)
        scored["fold"] = row.get("fold", len(grouped[block]))
        grouped[block].append(scored)
    if not seen:
        raise ValueError("at least one fold row is required")

    threshold = None if incumbent_lcb is None else float(incumbent_lcb) + cfg.incumbent_margin
    result: list[dict[str, Any]] = []
    for block in sorted(grouped):
        folds = grouped[block]
        scores = [float(fold["score"]) for fold in folds]
        uncertainties = [float(fold["uncertainty"]) for fold in folds]
        mean_score = sum(scores) / len(scores)
        standard_error = _standard_error(scores, uncertainties, cfg)
        radius = cfg.confidence_z * standard_error
        lcb = mean_score - radius
        ucb = mean_score + radius
        acquire = True if threshold is None else ucb > threshold
        row = {
            "block": block,
            "fold_count": len(folds),
            "score_mean": mean_score,
            "score_standard_error": standard_error,
            "score_lcb": lcb,
            "score_ucb": ucb,
            "residual_alignment_mean": sum(float(f["residual_alignment"]) for f in folds) / len(folds),
            "first_order_gain_mean": sum(float(f["first_order_gain"]) for f in folds) / len(folds),
            "curvature_price_mean": sum(float(f["curvature_price"]) for f in folds) / len(folds),
            "curvature_penalty_mean": sum(float(f["curvature_penalty"]) for f in folds) / len(folds),
            "uncertainty_mean": sum(uncertainties) / len(uncertainties),
            "acquire": acquire,
            "folds": folds,
        }
        if not _is_json_finite(row):
            raise ValueError(f"non-finite aggregate row for block {block}")
        result.append(row)
    return result


def select_shortlist(
    fold_rows: Iterable[FoldLike],
    *,
    config: RC2AConfig | None = None,
    incumbent_lcb: float | None = None,
) -> dict[str, Any]:
    """Return an RC2A acquisition shortlist and safe early-stop decision."""

    cfg = config or RC2AConfig()
    rows = aggregate_block_scores(fold_rows, config=cfg, incumbent_lcb=incumbent_lcb)
    plausible = [row for row in rows if row["acquire"]]
    ordered = sorted(plausible, key=lambda row: (-float(row["score_lcb"]), -float(row["score_mean"]), int(row["block"])))
    if cfg.max_candidates is not None:
        ordered = ordered[: cfg.max_candidates]

    threshold = None if incumbent_lcb is None else float(incumbent_lcb) + cfg.incumbent_margin
    remaining = [row for row in rows if int(row["block"]) not in {int(item["block"]) for item in ordered}]
    max_remaining_ucb = max((float(row["score_ucb"]) for row in remaining), default=None)
    if threshold is None:
        stop = False
        reason = "no_incumbent_lcb"
    elif max_remaining_ucb is None:
        stop = True
        reason = "no_remaining_blocks"
    elif max_remaining_ucb <= threshold:
        stop = True
        reason = "remaining_ucb_not_above_incumbent"
    else:
        stop = False
        reason = "remaining_ucb_still_plausible"

    payload = {
        "method": "rc2a_residual_curvature_causal_acquisition_v0",
        "formula": (
            "first_order_gain + residual_weight*residual_alignment "
            "- curvature_weight*max(curvature_price,0); shortlist ordered by LCB"
        ),
        "config": {
            "residual_weight": cfg.residual_weight,
            "curvature_weight": cfg.curvature_weight,
            "uncertainty_weight": cfg.uncertainty_weight,
            "confidence_z": cfg.confidence_z,
            "incumbent_margin": cfg.incumbent_margin,
            "max_candidates": cfg.max_candidates,
        },
        "incumbent_lcb": incumbent_lcb,
        "incumbent_threshold": threshold,
        "shortlist_blocks": [int(row["block"]) for row in ordered],
        "shortlist": ordered,
        "all_blocks": rows,
        "early_stop": {
            "stop": stop,
            "reason": reason,
            "threshold": threshold,
            "max_remaining_ucb": max_remaining_ucb,
        },
        "json_serializable": True,
    }
    if not _is_json_finite(payload):
        raise ValueError("non-finite RC2A selection payload")
    return payload


def _is_json_finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list) or isinstance(value, tuple):
        return all(_is_json_finite(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json_finite(item) for key, item in value.items())
    return False
