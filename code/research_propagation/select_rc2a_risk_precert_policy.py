"""Train-only risk precertificate for candidate-free RC2A acquisition.

The selector moves one decision in front of expensive candidate construction:
it combines the RC2A benefit interval with a structural risk proxy built from
curvature price, fold dispersion, and residual alignment.  Blocks whose
risk-adjusted upper benefit cannot beat the incumbent are marked as
``precertificate_rejected`` before any exact candidate is materialised.

This is deliberately a *conditional* precertificate, not a CIRS or held-out
quality guarantee.  The theorem contract recorded in the output states the
assumption required for the rejection to be safe: the structural risk proxy
must upper-bound the unobserved CIRS failure penalty in the same score units.
The exact validation/CIRS gate remains authoritative after the queue is
frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.residual_curvature_acquisition import (  # noqa: E402
    RC2AConfig,
    aggregate_block_scores,
)
from research_propagation.select_rc2a_candidate_blocks import (  # noqa: E402
    _load,
    _sha256,
    build_fold_rows,
)
from research_propagation.select_risk_budgeted_coverage_acquisition import (  # noqa: E402
    _assert_train_only as _assert_strict_train_only,
)


METHOD = "RAUBA-RCCA-risk-precertificate-v1"
EPS = 1e-12


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_scale(values: Sequence[float]) -> float:
    positive = sorted(abs(value) for value in values if math.isfinite(value) and abs(value) > EPS)
    return positive[len(positive) // 2] if positive else 1.0


def _normalised(values: Sequence[float]) -> list[float]:
    scale = _positive_scale(values)
    return [max(0.0, abs(value)) / scale for value in values]


def _selector_rows(
    payload: Mapping[str, Any],
    *,
    confidence_z: float,
    residual_weight: float,
    curvature_weight: float,
) -> tuple[list[dict[str, Any]], int, dict[str, float]]:
    """Return aggregate RC2A rows from a raw train probe or existing selector."""

    # Both raw probes and already-aggregated selector JSON are untrusted
    # inputs.  In particular, ``all_blocks`` must not become a bypass around
    # the train-only audit simply because the expensive fold aggregation has
    # already happened upstream.
    _assert_strict_train_only(dict(payload))

    if isinstance(payload.get("all_blocks"), list) and payload["all_blocks"]:
        rows = [dict(row) for row in payload["all_blocks"]]
        depth = max(int(row["block"]) for row in rows) + 1
        return rows, depth, dict(payload.get("feature_scales", {}))

    fold_rows, scales, depth, _fold_count = build_fold_rows(dict(payload))
    aggregate = aggregate_block_scores(
        fold_rows,
        config=RC2AConfig(
            residual_weight=residual_weight,
            curvature_weight=curvature_weight,
            uncertainty_weight=1.0,
            confidence_z=confidence_z,
            incumbent_margin=0.0,
            max_candidates=None,
        ),
        incumbent_lcb=None,
    )
    return aggregate, depth, scales


def _risk_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    risk_weight: float,
    cost_penalty: float,
    candidate_cost_seconds: float,
) -> list[dict[str, Any]]:
    if risk_weight < 0.0 or not math.isfinite(risk_weight):
        raise ValueError("risk_weight must be finite and non-negative")
    if cost_penalty < 0.0 or not math.isfinite(cost_penalty):
        raise ValueError("cost_penalty must be finite and non-negative")
    if candidate_cost_seconds <= 0.0 or not math.isfinite(candidate_cost_seconds):
        raise ValueError("candidate_cost_seconds must be finite and positive")

    curvature = [max(_finite(row.get("curvature_price_mean", 0.0), "curvature_price_mean"), 0.0) for row in rows]
    dispersion = [max(_finite(row.get("score_standard_error", 0.0), "score_standard_error"), 0.0) for row in rows]
    alignment = [abs(_finite(row.get("residual_alignment_mean", 0.0), "residual_alignment_mean")) for row in rows]
    curvature_ratio = [value / (align + EPS) for value, align in zip(curvature, alignment)]
    curvature_n = _normalised(curvature_ratio)
    dispersion_n = _normalised(dispersion)
    rows_out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        block = int(row["block"])
        score_mean = _finite(row.get("score_mean", 0.0), f"score_mean[{block}]")
        score_lcb = _finite(row.get("score_lcb", score_mean), f"score_lcb[{block}]")
        score_ucb = _finite(row.get("score_ucb", score_mean), f"score_ucb[{block}]")
        # The proxy is dimensionless and intentionally conservative: high
        # curvature-to-alignment ratio and fold dispersion both increase risk.
        risk_proxy = 0.5 * curvature_n[index] + 0.5 * dispersion_n[index]
        risk_adjusted_lcb = score_lcb - risk_weight * risk_proxy
        risk_adjusted_ucb = score_ucb - risk_weight * risk_proxy
        net_ucb = risk_adjusted_ucb - cost_penalty * candidate_cost_seconds
        rows_out.append(
            {
                **dict(row),
                "block": block,
                "risk_curvature_ratio": curvature_ratio[index],
                "risk_curvature_normalized": curvature_n[index],
                "risk_dispersion_normalized": dispersion_n[index],
                "risk_proxy": risk_proxy,
                "risk_adjusted_lcb": risk_adjusted_lcb,
                "risk_adjusted_ucb": risk_adjusted_ucb,
                "net_benefit_ucb": net_ucb,
                "precertificate_rejected": net_ucb <= 0.0,
            }
        )
    return rows_out


def dominance_stop(
    accepted_lcb: float,
    remaining_net_ucb: Mapping[int, float],
    *,
    cost_penalty: float = 0.0,
    candidate_cost_seconds: float = 1.0,
) -> dict[str, Any]:
    """Check whether every unobserved candidate is dominated by the incumbent."""

    accepted_lcb = _finite(accepted_lcb, "accepted_lcb")
    cost_penalty = _finite(cost_penalty, "cost_penalty")
    candidate_cost_seconds = _finite(candidate_cost_seconds, "candidate_cost_seconds")
    if cost_penalty < 0.0 or candidate_cost_seconds <= 0.0:
        raise ValueError("cost penalty must be non-negative and candidate cost positive")
    values = {int(block): _finite(value, f"remaining_net_ucb[{block}]") for block, value in remaining_net_ucb.items()}
    threshold = accepted_lcb - cost_penalty * candidate_cost_seconds
    max_remaining = max(values.values(), default=None)
    stop = max_remaining is None or max_remaining <= threshold
    return {
        "stop": stop,
        "reason": "all_remaining_dominated" if stop else "remaining_candidate_not_dominated",
        "accepted_lcb": accepted_lcb,
        "threshold": threshold,
        "max_remaining_net_ucb": max_remaining,
        "remaining_blocks": sorted(values),
        "conditional_on_proxy_upper_bound": True,
    }


def select(
    payload: Mapping[str, Any],
    *,
    soft_budget: int,
    hard_budget: int,
    confidence_z: float = 1.0,
    residual_weight: float = 1.0,
    curvature_weight: float = 2.0,
    risk_weight: float = 1.0,
    cost_penalty: float = 0.0,
    candidate_cost_seconds: float = 1.0,
) -> dict[str, Any]:
    """Freeze an ordered queue and a candidate-free structural risk screen."""

    if soft_budget <= 0 or hard_budget < soft_budget:
        raise ValueError("require hard_budget >= soft_budget > 0")
    if confidence_z < 0.0 or not math.isfinite(confidence_z):
        raise ValueError("confidence_z must be finite and non-negative")
    rows, depth, scales = _selector_rows(
        payload,
        confidence_z=confidence_z,
        residual_weight=residual_weight,
        curvature_weight=curvature_weight,
    )
    if hard_budget > depth:
        raise ValueError("hard_budget cannot exceed depth")
    scored = _risk_rows(
        rows,
        risk_weight=risk_weight,
        cost_penalty=cost_penalty,
        candidate_cost_seconds=candidate_cost_seconds,
    )
    # Exploitation uses risk-adjusted lower benefit.  The reserve keeps the
    # highest risk-adjusted upper benefit, so an *eligible* block can be
    # explored even if its LCB is inconclusive.  A precertificate-rejected
    # block is intentionally removed before queue construction: putting it in
    # the queue would still materialise the candidate and would defeat the
    # candidate-free screening claim.  All ties are resolved by block index.
    eligible_scored = [row for row in scored if not bool(row["precertificate_rejected"])]
    exploitation = sorted(
        eligible_scored,
        key=lambda row: (-float(row["risk_adjusted_lcb"]), -float(row["score_mean"]), int(row["block"])),
    )
    reserve = sorted(
        eligible_scored,
        key=lambda row: (-float(row["net_benefit_ucb"]), -float(row["risk_adjusted_lcb"]), int(row["block"])),
    )
    initial = [int(row["block"]) for row in exploitation[:soft_budget]]
    queue = list(initial)
    for row in reserve:
        block = int(row["block"])
        if block not in queue:
            queue.append(block)
        if len(queue) >= hard_budget:
            break
    # A short queue is a valid safe outcome: every omitted block was screened
    # out and the deployment incumbent (the anchor) remains the fallback.
    rejected = [int(row["block"]) for row in scored if bool(row["precertificate_rejected"])]
    eligible = list(queue)
    intervals = {
        str(row["block"]): {
            "proxy_mean": float(row["score_mean"]),
            "proxy_lcb": float(row["score_lcb"]),
            "proxy_ucb": float(row["score_ucb"]),
            "risk_adjusted_lcb": float(row["risk_adjusted_lcb"]),
            "risk_adjusted_ucb": float(row["risk_adjusted_ucb"]),
            "expected_candidate_cost_seconds": float(candidate_cost_seconds),
        }
        for row in scored
    }
    trace: list[dict[str, Any]] = []
    for step, block in enumerate(queue, start=1):
        row = next(item for item in scored if int(item["block"]) == block)
        trace.append(
            {
                "step": step,
                "block": block,
                "risk_adjusted_lcb": row["risk_adjusted_lcb"],
                "net_benefit_ucb": row["net_benefit_ucb"],
                "precertificate_rejected": row["precertificate_rejected"],
                "reason": "risk_adjusted_exploitation" if step <= soft_budget else "risk_adjusted_reserve",
            }
        )
    return {
        "method": METHOD,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "intervals": intervals,
        "depth": depth,
        "soft_max_generate": int(soft_budget),
        "hard_max_generate": int(hard_budget),
        "ordered_acquisition_queue": queue,
        "candidate_budget": len(queue),
        "initial_exploitation_blocks": initial,
        "reserved_exploration_blocks": [block for block in queue if block not in initial],
        "precertificate_rejected_blocks": sorted(rejected),
        "eligible_queue_blocks": eligible,
        "intervals": {
            str(int(row["block"])): {
                "proxy_mean": _finite(row.get("score_mean", 0.0), "score_mean"),
                "proxy_lcb": _finite(row.get("score_lcb", row.get("score_mean", 0.0)), "score_lcb"),
                "proxy_ucb": _finite(row.get("score_ucb", row.get("score_mean", 0.0)), "score_ucb"),
                "risk_adjusted_lcb": row["risk_adjusted_lcb"],
                "risk_adjusted_ucb": row["risk_adjusted_ucb"],
                "net_benefit_ucb": row["net_benefit_ucb"],
                "precertificate_rejected": row["precertificate_rejected"],
                "expected_candidate_cost_seconds": candidate_cost_seconds,
            }
            for row in scored
        },
        "screening": {
            "available_block_count": len(scored),
            "screened_out_block_count": len(rejected),
            "eligible_block_count": len(eligible),
            "anchor_fallback_if_queue_empty": not bool(queue),
        },
        "risk_rows": scored,
        "coverage_trace": trace,
        "feature_scales": scales,
        "risk_config": {
            "confidence_z": confidence_z,
            "residual_weight": residual_weight,
            "curvature_weight": curvature_weight,
            "risk_weight": risk_weight,
            "cost_penalty": cost_penalty,
            "candidate_cost_seconds": candidate_cost_seconds,
        },
        "adaptive_stop": {
            "rule": "accepted risk-adjusted LCB dominates every remaining risk-adjusted net UCB",
            "conditional_proxy": True,
            "quality_metrics_used": False,
            "heldout_or_test_used": False,
        },
        "theorem_contract": {
            "objective": "risk-adjusted train proxy benefit minus candidate acquisition cost",
            "conditional_rejection": (
                "precertificate_rejected is safe only if the structural risk proxy upper-bounds "
                "the unobserved CIRS failure penalty in the same score units"
            ),
            "non_guarantee": "not a held-out PPL, lm_eval, or unconditional CIRS guarantee",
            "fallback": "the frozen anchor remains the safe deployment incumbent if no exact candidate passes CIRS",
        },
        "interpretation": (
            "Train-only risk precertificate. Exact validation/CIRS remains authoritative after freeze; "
            "quality and held-out metrics are never read by this selector."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-budget", type=int, default=2)
    parser.add_argument("--hard-budget", type=int, default=3)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--residual-weight", type=float, default=1.0)
    parser.add_argument("--curvature-weight", type=float, default=2.0)
    parser.add_argument("--risk-weight", type=float, default=1.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument("--candidate-cost-seconds", type=float, default=1.0)
    args = parser.parse_args()
    probe = _load(args.probe)
    payload = select(
        probe,
        soft_budget=args.soft_budget,
        hard_budget=args.hard_budget,
        confidence_z=args.confidence_z,
        residual_weight=args.residual_weight,
        curvature_weight=args.curvature_weight,
        risk_weight=args.risk_weight,
        cost_penalty=args.cost_penalty,
        candidate_cost_seconds=args.candidate_cost_seconds,
    )
    payload["input_probe"] = str(args.probe.resolve())
    payload["input_probe_sha256"] = _sha256(args.probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"queue": payload["ordered_acquisition_queue"], "precertificate_rejected": payload["precertificate_rejected_blocks"]}))


if __name__ == "__main__":
    main()
