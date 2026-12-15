"""Anytime-confidence CPC shortlist selection for lazy TCAP.

AC-CPC is a train-only acquisition policy.  It freezes an ordered block queue
before any exact TCAP candidate is materialised, then lets the caller evaluate
that queue sequentially and stop only when the remaining train-proxy UCB cannot
beat the best observed exact lower bound up to a finite resolution margin.

The selector consumes the same clean DCEP-Sketch probe schema as CPC-LazyTCAP.
It deliberately refuses held-out/test, quality, C4, lm_eval, and post-selection
fields.  When the anytime certificate is inconclusive, the policy falls back to
the pre-registered fixed hard budget instead of silently expanding to all
blocks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

from research_propagation.select_confidence_bounded_lazy_tcap import (
    _depth_bin,
    _finite,
    _rank,
    _validate_train_probe,
)


EPS = 1e-12
UTILITY_UNIT = "train_rank_proxy_utility"
CALIBRATED_UTILITY_UNIT = "train_nll_gain"
ALLOWED_TOP_LEVEL_KEYS = {
    "anchor",
    "audit",
    "bits",
    "block_linear_displacement_gain",
    "controls",
    "cost",
    "cotangent_norm",
    "cuda",
    "dataset",
    "group_size",
    "input_audit",
    "method",
    "module_sample_audit",
    "probed_blocks",
    "protocol",
    "provenance_cleaned_for_selector",
    "rank_by",
    "residual_norm",
    "sample_size_per_qlinear",
    "scores",
    "segments",
    "selected_blocks",
    "selected_count",
    "selection_inputs_allowed",
    "seqlen",
    "source",
    "status",
    "timing",
    "top_k",
    "top_k_blocks",
}
ALLOWED_SCORE_ROW_KEYS = {
    "block",
    "cost",
    "lower_confidence_bound",
    "modules",
    "population_size",
    "sample_size",
    "sampled_potential_events",
    "sampled_reachable_events",
    "score",
    "standard_error",
    "upper_confidence_bound",
}
FORBIDDEN_FIELD_TOKENS = (
    "accuracy",
    "c4",
    "heldout_metric",
    "history",
    "historical",
    "lm_eval",
    "ppl",
    "quality",
    "test_metric",
    "validation_metric",
    "wiki",
    "wikitext",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise(values: Mapping[int, float]) -> dict[int, float]:
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= EPS:
        return {block: 0.5 for block in values}
    return {block: (value - lo) / (hi - lo) for block, value in values.items()}


def _weighted_mean(views: list[dict[int, float]], weights: list[float]) -> dict[int, float]:
    total = sum(weights)
    if total <= 0:
        raise ValueError("objective weights must contain a positive value")
    blocks = views[0].keys()
    return {
        block: sum(weight * view[block] for view, weight in zip(views, weights)) / total
        for block in blocks
    }


def _array_view(probe: Mapping[str, Any], name: str, blocks: list[int], *, absolute: bool = False) -> dict[int, float]:
    depth = max(blocks) + 1
    raw = probe.get(name)
    if not isinstance(raw, list) or len(raw) < depth:
        raise ValueError(f"probe must contain {name} for every block")
    result = {}
    for block in blocks:
        value = _finite(raw[block], name=f"{name}[{block}]")
        result[block] = abs(value) if absolute else value
    return result


def _validate_allowed_probe_schema(probe: Mapping[str, Any]) -> None:
    for key in probe:
        lowered = str(key).lower()
        if any(token in lowered for token in FORBIDDEN_FIELD_TOKENS):
            raise ValueError(f"AC-CPC probe contains forbidden metric field: {key}")
    extra = set(probe) - ALLOWED_TOP_LEVEL_KEYS
    if extra:
        raise ValueError(f"AC-CPC probe contains non-allowlisted fields: {sorted(extra)}")
    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty score rows")
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"scores[{index}] must be an object")
        for key in row:
            lowered = str(key).lower()
            if any(token in lowered for token in FORBIDDEN_FIELD_TOKENS):
                raise ValueError(f"scores[{index}] contains forbidden metric field: {key}")
        row_extra = set(row) - ALLOWED_SCORE_ROW_KEYS
        if row_extra:
            raise ValueError(f"scores[{index}] contains non-allowlisted fields: {sorted(row_extra)}")


def _certification_enabled(calibration: Mapping[str, Any] | None) -> bool:
    return (
        isinstance(calibration, Mapping)
        and calibration.get("status") == "calibrated"
        and calibration.get("utility_unit") in {UTILITY_UNIT, CALIBRATED_UTILITY_UNIT}
    )


def _observed_lcb(value: Any, *, block: int) -> float:
    if not isinstance(value, Mapping):
        raise ValueError("observed exact gains must provide calibrated utility_lcb; plain gains are not LCBs")
    if "utility_lcb" not in value:
        raise ValueError("observed exact gains must provide calibrated utility_lcb; plain gain is not an LCB")
    return _finite(value["utility_lcb"], name=f"observed_exact_gains[{block}].utility_lcb")


def should_stop_anytime(
    observed_exact_gains: Mapping[int, Any],
    remaining_ucb: Mapping[int, float],
    *,
    delta_resolution: float = 0.0,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the pre-registered AC-CPC stopping decision.

    Stop exactly when

    ``max_remaining_UCB <= max(0, best_observed_LCB - delta_resolution)``.

    If there is no observed exact gain, the policy must continue.  If no
    remaining candidate exists, it stops because the fixed fallback budget has
    been exhausted.
    """

    if delta_resolution < 0 or not math.isfinite(delta_resolution):
        raise ValueError("delta_resolution must be finite and non-negative")
    if not _certification_enabled(calibration):
        return {
            "stop": False,
            "reason": "uncalibrated_utility",
            "fallback_to_fixed_k": False,
            "threshold": None,
            "max_remaining_ucb": None,
            "best_observed_lcb": None,
            "calibration": dict(calibration or {"status": "uncalibrated", "utility_unit": UTILITY_UNIT}),
        }
    if not observed_exact_gains:
        return {
            "stop": False,
            "reason": "no_observed_exact_gain",
            "fallback_to_fixed_k": False,
            "threshold": None,
            "max_remaining_ucb": None,
            "best_observed_lcb": None,
            "calibration": dict(calibration),
        }

    observed_lcb = {
        int(block): _observed_lcb(value, block=int(block))
        for block, value in observed_exact_gains.items()
    }
    best_observed_lcb = max(observed_lcb.values())
    threshold = max(0.0, best_observed_lcb - delta_resolution)

    if not remaining_ucb:
        return {
            "stop": True,
            "reason": "no_remaining_candidate",
            "fallback_to_fixed_k": False,
            "threshold": threshold,
            "max_remaining_ucb": None,
            "best_observed_lcb": best_observed_lcb,
            "calibration": dict(calibration),
        }

    finite_remaining = {
        int(block): _finite(value, name=f"remaining_ucb[{block}]")
        for block, value in remaining_ucb.items()
    }
    max_remaining_ucb = max(finite_remaining.values())
    stop = max_remaining_ucb <= threshold
    return {
        "stop": stop,
        "reason": "ucb_certified" if stop else "remaining_ucb_still_plausible",
        "fallback_to_fixed_k": False,
        "threshold": threshold,
        "max_remaining_ucb": max_remaining_ucb,
        "best_observed_lcb": best_observed_lcb,
        "calibration": dict(calibration),
    }


def simulate_anytime_schedule(
    ordered_queue: list[int],
    proxy_ucb: Mapping[int, float],
    observed_exact_gains: Mapping[int, Any],
    *,
    soft_max_generate: int,
    hard_max_generate: int,
    delta_resolution: float = 0.0,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate AC-CPC acquisition with fixed-budget fallback.

    ``observed_exact_gains`` may contain gains for a prefix of the acquisition
    queue.  The function never infers quality from held-out data; it only
    evaluates the stopping rule against caller-supplied exact observations.
    """

    if soft_max_generate <= 0 or hard_max_generate < soft_max_generate:
        raise ValueError("require hard_max_generate >= soft_max_generate > 0")
    if len(set(ordered_queue)) != len(ordered_queue):
        raise ValueError("ordered_queue contains duplicate blocks")
    observed_blocks = {int(block) for block in observed_exact_gains}
    unknown_blocks = observed_blocks - set(ordered_queue)
    if unknown_blocks:
        raise ValueError(f"observed blocks not in queue: {sorted(unknown_blocks)}")
    prefix_limit = min(hard_max_generate, len(ordered_queue))
    observed_count = len(observed_blocks)
    if observed_blocks != set(ordered_queue[:observed_count]):
        raise ValueError("observed blocks must be an ordered_queue prefix")
    if observed_count >= prefix_limit and prefix_limit < len(ordered_queue):
        return {
            "decision": {
                "stop": False,
                "reason": "hard_budget_exhausted_fallback_to_fixed_k",
                "fallback_to_fixed_k": True,
                "threshold": None,
                "max_remaining_ucb": None,
                "best_observed_lcb": None,
                "calibration": dict(calibration or {"status": "uncalibrated", "utility_unit": UTILITY_UNIT}),
            },
            "evaluated_blocks": ordered_queue[:observed_count],
            "remaining_blocks": [],
            "soft_budget_exhausted": observed_count >= min(soft_max_generate, len(ordered_queue)),
            "hard_budget_exhausted": True,
        }
    remaining = {
        block: _finite(proxy_ucb[block], name=f"proxy_ucb[{block}]")
        for block in ordered_queue[:prefix_limit]
        if block not in observed_blocks
    }
    decision = should_stop_anytime(
        observed_exact_gains,
        remaining,
        delta_resolution=delta_resolution,
        calibration=calibration,
    )
    return {
        "decision": decision,
        "evaluated_blocks": ordered_queue[:observed_count],
        "remaining_blocks": [block for block in ordered_queue[:prefix_limit] if block not in observed_blocks],
        "soft_budget_exhausted": observed_count >= min(soft_max_generate, len(ordered_queue)),
        "hard_budget_exhausted": observed_count >= prefix_limit,
    }


def select(
    probe: Mapping[str, Any],
    *,
    exact_k: int = 4,
    soft_max_generate: int = 4,
    hard_max_generate: int = 8,
    confidence_z: float = 1.96,
    uncertainty_penalty: float = 0.25,
    delta_resolution: float = 0.0,
    depth_strata: int = 4,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze a train-only AC-CPC acquisition queue and fixed fallback budget."""

    _validate_allowed_probe_schema(probe)
    _validate_train_probe(probe)
    if exact_k <= 0 or soft_max_generate < exact_k or hard_max_generate < soft_max_generate:
        raise ValueError("require hard_max_generate >= soft_max_generate >= exact_k > 0")
    if confidence_z <= 0 or uncertainty_penalty < 0 or delta_resolution < 0:
        raise ValueError("confidence_z must be positive; penalties must be non-negative")
    if depth_strata <= 0:
        raise ValueError("depth_strata must be positive")

    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty score rows")
    by_block: dict[int, dict[str, float]] = {}
    for row in rows:
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate block {block}")
        score = _finite(row["score"], name=f"score[{block}]")
        se = _finite(row["standard_error"], name=f"standard_error[{block}]")
        if se < 0:
            raise ValueError(f"standard_error[{block}] must be non-negative")
        by_block[block] = {
            "score": score,
            "se": se,
            "ucb": score + confidence_z * se,
            "lcb": score - confidence_z * se,
        }

    blocks = sorted(by_block)
    depth = max(blocks) + 1
    if blocks != list(range(depth)):
        raise ValueError("AC-CPC selector expects contiguous decoder block scores")
    if exact_k > len(blocks):
        raise ValueError("exact_k exceeds scored block count")
    hard_max_generate = min(hard_max_generate, len(blocks))
    soft_max_generate = min(soft_max_generate, hard_max_generate)
    if soft_max_generate < exact_k:
        raise ValueError("soft_max_generate falls below exact_k after depth clipping")

    score = {block: by_block[block]["score"] for block in blocks}
    se = {block: by_block[block]["se"] for block in blocks}
    ucb = {block: by_block[block]["ucb"] for block in blocks}
    lcb = {block: by_block[block]["lcb"] for block in blocks}
    response = _array_view(probe, "block_linear_displacement_gain", blocks, absolute=True)
    residual = _array_view(probe, "residual_norm", blocks, absolute=True)
    cotangent = _array_view(probe, "cotangent_norm", blocks, absolute=True)
    riub = {block: residual[block] * cotangent[block] for block in blocks}

    rank_lcb = _rank(lcb)
    rank_ucb = _rank(ucb)
    rank_score = _rank(score)
    rank_se = _rank(se)
    rank_response = _rank(response)
    rank_residual = _rank(residual)
    rank_cotangent = _rank(cotangent)
    rank_riub = _rank(riub)
    rank_stability = _rank({block: 1.0 / (1.0 + residual[block]) for block in blocks})
    rank_views = {
        "score_rank": rank_score,
        "standard_error_rank": rank_se,
        "train_ucb_rank": rank_ucb,
        "train_lcb_rank": rank_lcb,
        "response_rank": rank_response,
        "residual_rank": rank_residual,
        "cotangent_rank": rank_cotangent,
        "riub_rank": rank_riub,
        "stability_rank": rank_stability,
    }
    rank_point = _weighted_mean(
        [rank_ucb, rank_lcb, rank_response, rank_residual, rank_riub, rank_stability],
        [0.30, 0.20, 0.15, 0.15, 0.15, 0.05],
    )

    se_norm = _normalise(se)
    calibration_payload = dict(calibration or {
        "status": "uncalibrated",
        "utility_unit": UTILITY_UNIT,
        "source": "train-only normalized rank proxy",
        "certification_enabled": False,
        "note": (
            "proxy UCB/LCB are acquisition utilities, not raw exact gains; "
            "anytime certification requires caller-supplied calibrated utility_lcb in the same unit"
        ),
    })
    if _certification_enabled(calibration_payload):
        feature_order = calibration_payload.get("feature_order")
        coefficients = calibration_payload.get("coefficients")
        radius = _finite(calibration_payload.get("conformal_radius"), name="conformal_radius")
        if radius < 0 or not isinstance(feature_order, list) or not isinstance(coefficients, list):
            raise ValueError("calibration must provide non-negative conformal_radius, feature_order, and coefficients")
        if len(coefficients) != len(feature_order) + 1:
            raise ValueError("calibration coefficient count must equal feature count plus intercept")
        if len(set(feature_order)) != len(feature_order) or not set(feature_order).issubset(rank_views):
            raise ValueError("calibration feature_order does not match AC-CPC train views")
        point = {
            block: float(coefficients[0])
            + sum(
                float(coefficients[index + 1]) * rank_views[name][block]
                for index, name in enumerate(feature_order)
            )
            for block in blocks
        }
        width = {block: radius for block in blocks}
        calibration_payload["certification_enabled"] = True
    else:
        point = rank_point
        width = {block: min(1.0, uncertainty_penalty * (0.25 + se_norm[block])) for block in blocks}
    proxy_lcb = {block: point[block] - width[block] for block in blocks}
    proxy_ucb = {block: point[block] + width[block] for block in blocks}

    ordered: list[int] = []
    remaining = set(blocks)
    covered_bins: set[int] = set()
    trace: list[dict[str, Any]] = []
    for step in range(len(blocks)):
        candidates = sorted(remaining)
        if step < min(depth_strata, hard_max_generate):
            uncovered = [
                block for block in candidates if _depth_bin(block, depth, depth_strata) not in covered_bins
            ]
            if uncovered:
                candidates = uncovered
        block = max(
            candidates,
            key=lambda item: (proxy_ucb[item], proxy_lcb[item], point[item], -item),
        )
        remaining.remove(block)
        ordered.append(block)
        bin_id = _depth_bin(block, depth, depth_strata)
        covered_bins.add(bin_id)
        trace.append(
            {
                "step": step + 1,
                "block": block,
                "depth_bin": bin_id,
                "proxy_point": point[block],
                "proxy_lcb": proxy_lcb[block],
                "proxy_ucb": proxy_ucb[block],
                "uncertainty_width": width[block],
                "within_soft_budget": step < soft_max_generate,
                "within_hard_budget": step < hard_max_generate,
            }
        )

    freeze_blocks = ordered[:hard_max_generate]
    fallback = simulate_anytime_schedule(
        ordered,
        proxy_ucb,
        {},
        soft_max_generate=soft_max_generate,
        hard_max_generate=hard_max_generate,
        delta_resolution=delta_resolution,
        calibration=calibration_payload,
    )
    return {
        "method": "Anytime-Confidence CPC Lazy TCAP (AC-CPC-LazyTCAP)",
        "selected_blocks": freeze_blocks,
        "soft_generate_blocks": ordered[:soft_max_generate],
        "ordered_acquisition_queue": ordered,
        "exact_k": exact_k,
        "soft_max_generate": soft_max_generate,
        "hard_max_generate": hard_max_generate,
        "shortlist_budget": len(freeze_blocks),
        "confidence_z": confidence_z,
        "uncertainty_penalty": uncertainty_penalty,
        "delta_resolution": delta_resolution,
        "calibration": calibration_payload,
        "objective_formula": {
            "point": (
                "calibrated ridge prediction in train_nll_gain units"
                if _certification_enabled(calibration_payload)
                else (
                "0.30*rank(UCB)+0.20*rank(LCB)+0.15*rank(abs(response))+"
                "0.15*rank(residual_norm)+0.15*rank(residual_norm*cotangent_norm)+"
                "0.05*rank(1/(1+residual_norm))"
                )
            ),
            "interval": (
                "calibrated point +/- split-conformal train_nll_gain radius"
                if _certification_enabled(calibration_payload)
                else "proxy_LCB/proxy_UCB = point +/- uncertainty_penalty*(0.25+normalized_train_SE)"
            ),
            "queue": "depth-stratified optimistic acquisition by proxy_UCB then proxy_LCB",
            "stop": "stop iff max_remaining_UCB <= max(0, best_observed_LCB - delta_resolution)",
            "fallback": "if inconclusive at hard_max_generate, fall back to the fixed CPC hard-budget prefix",
        },
        "rank_views": {
            "lcb": rank_lcb,
            "ucb": rank_ucb,
            "context_response": rank_response,
            "local_error": rank_residual,
            "riub_proxy": rank_riub,
        },
        "intervals": {
            str(block): {
                "score": score[block],
                "standard_error": se[block],
                "train_score_lcb": lcb[block],
                "train_score_ucb": ucb[block],
                "proxy_point": point[block],
                "proxy_lcb": proxy_lcb[block],
                "proxy_ucb": proxy_ucb[block],
                "uncertainty_width": width[block],
            }
            for block in blocks
        },
        "acquisition_trace": trace,
        "freeze_manifest_fields": {
            "selection_split": "train",
            "selected_blocks": freeze_blocks,
            "ordered_acquisition_queue": ordered,
            "soft_max_generate": soft_max_generate,
            "hard_max_generate": hard_max_generate,
            "stop_rule": "max_remaining_UCB <= max(0, best_observed_LCB - delta_resolution)",
            "fallback_policy": "fixed_hard_budget_prefix",
            "calibration": calibration_payload,
        },
        "empty_observation_stop_simulation": fallback,
        "selection_split": probe.get("input_audit", {}).get("selection_split", "train"),
        "heldout_or_test_read": False,
        "candidate_exists_at_freeze": False,
        "quality_metrics_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=4)
    parser.add_argument("--soft-max-generate", type=int, default=4)
    parser.add_argument("--hard-max-generate", type=int, default=8)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--uncertainty-penalty", type=float, default=0.25)
    parser.add_argument("--delta-resolution", type=float, default=0.0)
    parser.add_argument("--depth-strata", type=int, default=4)
    parser.add_argument("--calibration", type=Path, default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    calibration = None
    if args.calibration is not None:
        calibration_path = args.calibration.resolve()
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    result = select(
        probe,
        exact_k=args.exact_k,
        soft_max_generate=args.soft_max_generate,
        hard_max_generate=args.hard_max_generate,
        confidence_z=args.confidence_z,
        uncertainty_penalty=args.uncertainty_penalty,
        delta_resolution=args.delta_resolution,
        depth_strata=args.depth_strata,
        calibration=calibration,
    )
    result.update(
        {
            "source_probe": str(probe_path),
            "source_probe_sha256": sha256(probe_path),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_blocks": result["selected_blocks"],
                "soft_generate_blocks": result["soft_generate_blocks"],
                "shortlist_budget": result["shortlist_budget"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
