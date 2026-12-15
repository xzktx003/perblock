"""Anchor-calibrated FS-CBA without an exact train candidate probe.

The RC2A propagation signature is cheap relative to constructing a train-fold
candidate model, but its score is in model-dependent proxy units.  AC-FS-CBA
uses the first independent validation candidate as a scale anchor, fits a
non-negative proxy-to-NLL calibration, and then applies an assumption-
conditional split-conformal finite-queue upper bound to the remaining frozen
queue.  The exact train candidate probe is deliberately absent from this
protocol.

The signed-mean proxy gate is a separately auditable structural assumption;
``conservative_ucb`` is provided as an assumption-free sensitivity control.
This is an acquisition certificate, not a claim that a validation candidate
is a held-out quality measurement or that conformal coverage extends to
unobserved blocks without the gate assumption.  Final test/C4/lm-eval
evaluation must be run only after the certificate and accepted logical block
set are frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_propagation.select_fs_cba_policy import (
    _assert_train_selector,
    _assert_validation_probe,
    _finite,
    _higher_quantile,
    _mean_se,
    _sha256,
    _validation_rows,
)


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _validation_cache_written(probe: Mapping[str, Any]) -> bool:
    if probe.get("materialized_candidate_model") not in (None, ""):
        return True
    audit = probe.get("audit", {})
    blocks = audit.get("materialized_blocks", []) if isinstance(audit, Mapping) else []
    return isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)) and bool(blocks)


def _fit_anchor_calibration(
    selector: Mapping[str, Any],
    validation_rows: Mapping[int, Sequence[Mapping[str, Any]]],
    observed: Sequence[int],
) -> tuple[dict[str, float | str], list[float]]:
    """Fit a non-negative affine proxy-to-gain map and return fold residuals.

    With one observed block the fit is intentionally through-origin: the
    block's fold gains calibrate the scale, while the fold residuals provide a
    conservative conformal radius.  With two or more blocks, a non-negative
    affine fit is used.  No exact train candidate or held-out metric enters
    this calibration.
    """

    intervals = selector["intervals"]
    pairs: list[tuple[float, float]] = []
    for block in observed:
        proxy = _finite(intervals[str(block)]["proxy_mean"], f"proxy_mean[{block}]")
        for row in validation_rows[block]:
            pairs.append((proxy, _finite(row["nll_gain"], f"nll_gain[{block}]")))
    if not pairs:
        raise ValueError("anchor calibration requires at least one validation fold")

    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    unique_x = {round(value, 15) for value in xs}
    if len(unique_x) >= 2:
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        variance_x = sum((value - mean_x) ** 2 for value in xs)
        covariance = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
        slope = max(covariance / variance_x, 0.0) if variance_x > 1e-15 else 0.0
        intercept = mean_y - slope * mean_x
    else:
        proxy = xs[0]
        slope = max(sum(ys) / len(ys) / proxy, 0.0) if proxy > 1e-12 else 0.0
        intercept = 0.0 if proxy > 1e-12 else sum(ys) / len(ys)

    residuals = [abs(y - (slope * x + intercept)) for x, y in pairs]
    calibration = {
        "slope": float(slope),
        "intercept": float(intercept),
        "residual_radius": float(max(residuals, default=0.0)),
        "source": "validation_anchor_foldwise_proxy_to_nll_affine_fit",
        "anchor_blocks": ",".join(str(int(block)) for block in observed),
        "pair_count": float(len(pairs)),
    }
    return calibration, residuals


def build_certificate(
    train_selector: Mapping[str, Any],
    validation_probe: Mapping[str, Any],
    *,
    alpha: float = 0.10,
    confidence_z: float = 1.0,
    min_validation_gain: float = 0.0,
    safety_margin_cap: float = 0.0,
    cost_per_candidate_seconds: float = 1.0,
    cost_penalty: float = 0.0,
    max_relative_ppl_degradation: float | None = None,
    observed_blocks: Sequence[int] | None = None,
    proxy_gate_mode: str = "signed_mean",
    calibration_folds: Sequence[int] | None = None,
    decision_folds: Sequence[int] | None = None,
    familywise_test_budget: int | None = None,
) -> dict[str, Any]:
    _assert_train_selector(train_selector)
    _assert_validation_probe(validation_probe)
    alpha = _finite(alpha, "alpha")
    confidence_z = _finite(confidence_z, "confidence_z")
    min_validation_gain = _finite(min_validation_gain, "min_validation_gain")
    safety_margin_cap = _finite(safety_margin_cap, "safety_margin_cap")
    cost_per_candidate_seconds = _finite(cost_per_candidate_seconds, "cost_per_candidate_seconds")
    cost_penalty = _finite(cost_penalty, "cost_penalty")
    if not 0.0 < alpha < 1.0 or confidence_z < 0.0:
        raise ValueError("require 0 < alpha < 1 and confidence_z >= 0")
    if cost_per_candidate_seconds <= 0.0 or cost_penalty < 0.0:
        raise ValueError("cost parameters must be non-negative with positive candidate cost")
    if proxy_gate_mode not in {"signed_mean", "conservative_ucb"}:
        raise ValueError("proxy_gate_mode must be 'signed_mean' or 'conservative_ucb'")
    if familywise_test_budget is not None:
        if isinstance(familywise_test_budget, bool) or int(familywise_test_budget) <= 0:
            raise ValueError("familywise_test_budget must be a positive integer")
        familywise_test_budget = int(familywise_test_budget)
    if max_relative_ppl_degradation is not None:
        max_relative_ppl_degradation = _finite(
            max_relative_ppl_degradation, "max_relative_ppl_degradation"
        )
        if max_relative_ppl_degradation < 0.0:
            raise ValueError("max_relative_ppl_degradation must be non-negative")
        cost_penalty = math.log1p(max_relative_ppl_degradation) / cost_per_candidate_seconds

    queue = [int(block) for block in train_selector["ordered_acquisition_queue"]]
    rows = _validation_rows(validation_probe)
    if observed_blocks is None:
        observed = [block for block in queue if block in rows]
    else:
        observed = [int(block) for block in observed_blocks]
    if not observed or observed != queue[: len(observed)]:
        raise ValueError("observed validation blocks must be a non-empty frozen queue prefix")
    if any(block not in rows for block in observed):
        raise ValueError("validation probe is missing an observed queue block")

    if (calibration_folds is None) != (decision_folds is None):
        raise ValueError("calibration_folds and decision_folds must be provided together")
    calibration_mode = "reuse_observed_folds"
    calibration_rows = rows
    decision_rows = rows
    if calibration_folds is not None and decision_folds is not None:
        calibration_set = {int(fold) for fold in calibration_folds}
        decision_set = {int(fold) for fold in decision_folds}
        if not calibration_set or not decision_set:
            raise ValueError("cross-fold calibration and decision sets must be non-empty")
        if calibration_set & decision_set:
            raise ValueError("cross-fold calibration and decision sets must be disjoint")
        calibration_rows = {}
        decision_rows = {}
        for block in observed:
            block_rows = rows[block]
            if any("fold" not in row for row in block_rows):
                raise ValueError("cross-fold certificate requires explicit validation fold indices")
            available_folds = {int(row["fold"]) for row in block_rows}
            if not calibration_set <= available_folds or not decision_set <= available_folds:
                raise ValueError(
                    f"cross-fold certificate lacks calibration or decision rows for block {block}"
                )
            calibration_rows[block] = [
                row for row in block_rows if int(row["fold"]) in calibration_set
            ]
            decision_rows[block] = [
                row for row in block_rows if int(row["fold"]) in decision_set
            ]
            if not calibration_rows[block] or not decision_rows[block]:
                raise ValueError(
                    f"cross-fold certificate lacks calibration or decision rows for block {block}"
                )
        calibration_mode = "fixed_cross_fold"

    calibration, residuals = _fit_anchor_calibration(
        train_selector, calibration_rows, observed
    )
    # A certificate can be evaluated repeatedly for several unobserved queue
    # items (for example, one temporary active queue per pre-candidate skip).
    # When the caller supplies the planned number of such tests, spend the
    # familywise alpha over that fixed budget instead of silently reusing the
    # shorter temporary queue length.  The default preserves the historical
    # active-queue behavior for standalone callers.
    alpha_budget = (
        max(1, len(queue))
        if familywise_test_budget is None
        else familywise_test_budget
    )
    alpha_spending_scope = (
        "active_queue" if familywise_test_budget is None else "explicit_test_budget"
    )
    conformal_probability = 1.0 - alpha / alpha_budget
    conformal_radius = _higher_quantile(residuals, conformal_probability)
    intervals = train_selector["intervals"]
    accepted: list[int] = []
    rejected: list[int] = []
    observed_summaries: list[dict[str, Any]] = []
    for block in observed:
        gains = [
            _finite(row["nll_gain"], f"nll_gain[{block}]")
            for row in decision_rows[block]
        ]
        mean, standard_error = _mean_se(gains)
        lcb = mean - confidence_z * standard_error
        optional = [
            _finite(row[key], key)
            for row in decision_rows[block]
            for key in ("margin_violation_regression", "confident_flip_increase")
            if key in row
        ]
        optional_safety = max(optional) if optional else None
        passed = bool(lcb > min_validation_gain and (optional_safety is None or optional_safety <= safety_margin_cap))
        (accepted if passed else rejected).append(block)
        observed_summaries.append(
            {
                "block": block,
                "fold_count": len(gains),
                "validation_mean_gain": mean,
                "validation_standard_error": standard_error,
                "validation_lcb": lcb,
                "proxy_mean": _finite(intervals[str(block)]["proxy_mean"], "proxy_mean"),
                "proxy_calibrated_mean": float(calibration["slope"])
                * _finite(intervals[str(block)]["proxy_mean"], "proxy_mean")
                + float(calibration["intercept"]),
                "optional_safety_regression": optional_safety,
                "accepted": passed,
            }
        )

    unobserved = queue[len(observed) :]
    bounds: list[dict[str, Any]] = []
    for block in unobserved:
        interval = intervals[str(block)]
        proxy_mean = _finite(interval["proxy_mean"], f"proxy_mean[{block}]")
        proxy_ucb = _finite(interval["proxy_ucb"], f"proxy_ucb[{block}]")
        # RC2A's score is a signed expected-benefit proxy.  The default
        # signed-mean gate is an explicit structural assumption: a non-positive
        # proxy mean is treated as dominated by leaving the anchor unchanged.
        # The conservative mode keeps the entire proxy UCB (clipped only at
        # zero), and is useful as an assumption-free sensitivity control.
        signed_gate_applied = proxy_gate_mode == "signed_mean" and proxy_mean <= 0.0
        if proxy_gate_mode == "signed_mean":
            proxy_upper_for_benefit = 0.0 if signed_gate_applied else proxy_ucb
        else:
            proxy_upper_for_benefit = max(proxy_ucb, 0.0)
        benefit_upper = (
            float(calibration["slope"]) * proxy_upper_for_benefit
            + float(calibration["intercept"])
            + conformal_radius
        )
        net_upper = benefit_upper - cost_penalty * cost_per_candidate_seconds
        bounds.append(
            {
                "block": block,
                "proxy_mean": proxy_mean,
                "proxy_ucb": proxy_ucb,
                "proxy_upper_for_benefit": proxy_upper_for_benefit,
                "signed_proxy_gate_applied": signed_gate_applied,
                "proxy_gate_mode": proxy_gate_mode,
                "benefit_upper_bound": benefit_upper,
                "expected_candidate_cost_seconds": cost_per_candidate_seconds,
                "net_benefit_upper_bound": net_upper,
                "excluded_by_certificate": net_upper <= min_validation_gain,
                "familywise_test_budget": alpha_budget,
                "alpha_spending_scope": alpha_spending_scope,
            }
        )
    max_net = max((float(row["net_benefit_upper_bound"]) for row in bounds), default=None)
    max_benefit = max((float(row["benefit_upper_bound"]) for row in bounds), default=None)
    all_excluded = all(bool(row["excluded_by_certificate"]) for row in bounds)
    all_excluded_without_cost = all(
        float(row["benefit_upper_bound"]) <= min_validation_gain for row in bounds
    )
    stop = bool(accepted and (not unobserved or all_excluded))
    statistical_stop = bool(accepted and (not unobserved or all_excluded_without_cost))
    if stop and not unobserved:
        reason = "validation_acceptance_and_queue_exhausted"
    elif stop:
        reason = "validation_acceptance_and_all_remaining_blocks_excluded"
    elif not accepted:
        reason = "no_validation_candidate_passed_risk_gate"
    else:
        reason = "remaining_block_upper_bound_not_excluded"
    cache_written = _validation_cache_written(validation_probe)
    return {
        "method": "RAUBA-FS-CBA-anchor-calibrated-v1",
        "selection_split": "train_proxy_then_validation_anchor",
        "calibration_mode": calibration_mode,
        "calibration_folds": (
            None if calibration_folds is None else [int(fold) for fold in calibration_folds]
        ),
        "decision_folds": (
            None if decision_folds is None else [int(fold) for fold in decision_folds]
        ),
        "train_selector_used": True,
        "exact_train_candidate_probe_used": False,
        "validation_probe_used": True,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "validation_cache_checkpoint_written": cache_written,
        "final_candidate_checkpoint_written": False,
        "selection_frozen_before_validation": True,
        "frozen_queue": queue,
        "observed_validation_blocks": observed,
        "accepted_blocks": accepted,
        "rejected_blocks": rejected,
        "observed_summaries": observed_summaries,
        "remaining_block_bounds": bounds,
        "familywise_test_budget": alpha_budget,
        "alpha_spending_scope": alpha_spending_scope,
        "certificate": {
            "stop": stop,
            "reason": reason,
            "threshold": min_validation_gain,
            "max_unobserved_net_benefit_upper_bound": max_net,
            "max_unobserved_benefit_upper_bound": max_benefit,
            "all_remaining_blocks_excluded": all_excluded,
            "statistical_stop_without_cost_penalty": statistical_stop,
            "stop_depends_on_cost_penalty": stop != statistical_stop,
            "familywise_alpha": alpha,
            "familywise_test_budget": alpha_budget,
            "alpha_spending_scope": alpha_spending_scope,
            "conformal_probability": conformal_probability,
            "conformal_radius": conformal_radius,
            "confidence_z": confidence_z,
            "safety_margin_cap": safety_margin_cap,
            "calibration_source": "validation_anchor_foldwise_proxy_to_nll_affine_fit",
            "calibration_mode": calibration_mode,
            "calibration_folds": (
                None
                if calibration_folds is None
                else [int(fold) for fold in calibration_folds]
            ),
            "decision_folds": (
                None
                if decision_folds is None
                else [int(fold) for fold in decision_folds]
            ),
            "signed_nonpositive_proxy_gate": proxy_gate_mode == "signed_mean",
            "proxy_gate_mode": proxy_gate_mode,
            "signed_gate_is_assumption_conditional": proxy_gate_mode == "signed_mean",
            "proxy_calibration": calibration,
        },
        "cost_model": {
            "expected_candidate_cost_seconds": cost_per_candidate_seconds,
            "cost_penalty": cost_penalty,
            "max_relative_ppl_degradation": max_relative_ppl_degradation,
            "observed_candidate_count": len(observed),
            "charged_validation_preparation_seconds": len(observed) * cost_per_candidate_seconds,
            "validation_cache_checkpoint_written": cache_written,
        },
        "interpretation": (
            "The exact train candidate probe is intentionally omitted. The first independent validation "
            "candidate calibrates proxy units; final held-out quality remains unopened until this certificate "
            "and the accepted logical block set are frozen."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-selector", type=Path, required=True)
    parser.add_argument("--validation-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observed-blocks", default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--min-validation-gain", type=float, default=0.0)
    parser.add_argument("--safety-margin-cap", type=float, default=0.0)
    parser.add_argument("--cost-per-candidate-seconds", type=float, default=1.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument("--max-relative-ppl-degradation", type=float, default=None)
    parser.add_argument(
        "--proxy-gate-mode",
        choices=("signed_mean", "conservative_ucb"),
        default="signed_mean",
        help="signed_mean is the default assumption-conditional gate; conservative_ucb is the sensitivity control",
    )
    args = parser.parse_args()
    observed = None
    if args.observed_blocks is not None:
        try:
            observed = [int(token.strip()) for token in args.observed_blocks.split(",") if token.strip()]
        except ValueError as exc:
            raise SystemExit("--observed-blocks must be comma-separated integers") from exc
    payload = build_certificate(
        _load(args.train_selector),
        _load(args.validation_probe),
        alpha=args.alpha,
        confidence_z=args.confidence_z,
        min_validation_gain=args.min_validation_gain,
        safety_margin_cap=args.safety_margin_cap,
        cost_per_candidate_seconds=args.cost_per_candidate_seconds,
        cost_penalty=args.cost_penalty,
        max_relative_ppl_degradation=args.max_relative_ppl_degradation,
        observed_blocks=observed,
        proxy_gate_mode=args.proxy_gate_mode,
    )
    payload["train_selector"] = str(args.train_selector.resolve())
    payload["train_selector_sha256"] = _sha256(args.train_selector)
    payload["validation_probe"] = str(args.validation_probe.resolve())
    payload["validation_probe_sha256"] = _sha256(args.validation_probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "stop": payload["certificate"]["stop"],
                "reason": payload["certificate"]["reason"],
                "accepted_blocks": payload["accepted_blocks"],
                "observed_validation_blocks": payload["observed_validation_blocks"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
