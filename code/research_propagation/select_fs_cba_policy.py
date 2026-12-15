"""Freeze a fold-split conformal benefit--cost acquisition certificate.

FS-CBA is the validation-aware successor of RC2A-ACE.  A train-only
selector supplies an ordered queue and a proxy upper bound for every block.
Only the queue prefix that has actually been materialised is allowed to read
an *independent validation-fold* probe.  The observed validation gains are
used to calibrate a finite-sample split-conformal residual radius.  The
remaining queue is stopped only when (a) at least one observed candidate
passes the validation lower-confidence gate and (b) every unobserved block
has a conservative benefit--cost upper bound below the acceptance threshold.

The module deliberately does not read final PPL, lm-eval, test, or candidate
checkpoint metrics.  It emits a JSON certificate that can be audited before
the final held-out evaluation is opened.  A hard cap is retained only as a
fail-safe for an uncertified run; it is not the stopping reason when a
certificate is obtained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_train_selector(selector: Mapping[str, Any]) -> None:
    if selector.get("selection_split") != "train":
        raise ValueError("FS-CBA requires a train-only selector")
    if selector.get("quality_metrics_read") is not False:
        raise ValueError("train selector consumed quality metrics")
    if selector.get("heldout_or_test_read") is not False:
        raise ValueError("train selector consumed held-out/test input")
    if selector.get("candidate_checkpoint_written") is not False:
        raise ValueError("train selector wrote a candidate checkpoint")
    queue = selector.get("ordered_acquisition_queue")
    if not isinstance(queue, list) or not queue:
        raise ValueError("train selector has no acquisition queue")
    try:
        queue = [int(block) for block in queue]
    except (TypeError, ValueError) as exc:
        raise ValueError("train selector queue must contain integers") from exc
    if queue != list(dict.fromkeys(queue)):
        raise ValueError("train selector queue contains duplicate blocks")
    intervals = selector.get("intervals")
    if not isinstance(intervals, Mapping):
        raise ValueError("train selector has no proxy intervals")
    for block in queue:
        row = intervals.get(str(block))
        if not isinstance(row, Mapping):
            raise ValueError(f"missing train proxy interval for block {block}")
        for field in ("proxy_mean", "proxy_ucb"):
            if field not in row or not math.isfinite(float(row[field])):
                raise ValueError(f"non-finite train proxy {field} for block {block}")


def _assert_validation_probe(probe: Mapping[str, Any]) -> None:
    """Require an explicit validation task and forbid final/test leakage."""

    dataset = str(probe.get("dataset", "")).lower()
    if "validation" not in dataset:
        raise ValueError("FS-CBA validation probe must use a validation split")
    if "test" in dataset or probe.get("quality_metrics_read") is not False:
        raise ValueError("FS-CBA validation probe contains forbidden test/quality input")
    if probe.get("heldout_or_test_read") is not False:
        raise ValueError("FS-CBA validation probe reports a test read")
    # FS-CBA may cache projected tensors/model weights during the validation
    # probe so the accepted prefix can be reused without a second optimizer
    # pass.  This is an acquisition cache, not a final quality decision; the
    # caller must still prove that no quality/test metric was read.
    if probe.get("materialized_candidate_model") not in (None, ""):
        audit = probe.get("audit", {})
        if not isinstance(audit, Mapping) or audit.get("deployable_candidate_training_steps") != 0:
            raise ValueError("validation candidate cache contains deployable training steps")
    records = probe.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("validation probe must contain fold records")


def _assert_train_probe(probe: Mapping[str, Any]) -> None:
    dataset = str(probe.get("dataset", "")).lower()
    if "validation" in dataset or "test" in dataset or ":train" not in dataset:
        raise ValueError("FS-CBA calibration probe must use a train split")
    if probe.get("quality_metrics_read") is not False:
        raise ValueError("FS-CBA calibration probe consumed quality metrics")
    if probe.get("heldout_or_test_read") is not False:
        raise ValueError("FS-CBA calibration probe consumed held-out/test input")
    summary = probe.get("summary")
    if not isinstance(summary, list) or not summary:
        raise ValueError("FS-CBA calibration probe must contain block summaries")


def _train_summary(probe: Mapping[str, Any]) -> dict[int, dict[str, float]]:
    _assert_train_probe(probe)
    result: dict[int, dict[str, float]] = {}
    for row in probe["summary"]:
        if not isinstance(row, Mapping):
            raise ValueError("train summary row must be an object")
        block = int(row["block"])
        mean = _finite(row["mean_nll_gain"], f"train mean_nll_gain[{block}]")
        standard_error = _finite(
            row.get("nll_gain_standard_error", 0.0),
            f"train nll_gain_standard_error[{block}]",
        )
        if standard_error < 0.0:
            raise ValueError("train standard error must be non-negative")
        result[block] = {"mean": mean, "standard_error": standard_error}
    return result


def _fit_proxy_calibration(
    selector: Mapping[str, Any],
    train_summary: Mapping[int, Mapping[str, float]],
) -> dict[str, float | str]:
    """Calibrate RC2A proxy units to train NLL units without held-out data.

    Exact train probes normally cover only the acquired prefix.  A monotone
    affine fit transfers that calibration to the unobserved queue, while the
    observed residuals become an additional conservative uncertainty radius.
    With one point (or a degenerate proxy) the fit falls back to a positive
    ratio and never invents a negative uncertainty.
    """

    intervals = selector["intervals"]
    pairs = [
        (_finite(intervals[str(block)]["proxy_mean"], "proxy_mean"), _finite(row["mean"], "train mean"))
        for block, row in train_summary.items()
    ]
    if not pairs:
        return {"slope": 1.0, "intercept": 0.0, "residual_radius": 0.0, "source": "identity"}
    mean_x = sum(x for x, _ in pairs) / len(pairs)
    mean_y = sum(y for _, y in pairs) / len(pairs)
    variance_x = sum((x - mean_x) ** 2 for x, _ in pairs)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    if variance_x > 1e-15 and len(pairs) >= 2:
        slope = max(covariance / variance_x, 0.0)
        intercept = mean_y - slope * mean_x
    else:
        denominator = mean_x if abs(mean_x) > 1e-12 else 1.0
        slope = max(mean_y / denominator, 0.0)
        intercept = 0.0
    residual_radius = max(
        (abs(y - (slope * x + intercept)) for x, y in pairs),
        default=0.0,
    )
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "residual_radius": float(residual_radius),
        "source": "observed_train_exact_to_rc2a_proxy_affine_fit",
    }


def _validation_rows(probe: Mapping[str, Any]) -> dict[int, list[dict[str, Any]]]:
    rows: dict[int, list[dict[str, Any]]] = {}
    records = probe.get("records")
    assert isinstance(records, list)
    for record in records:
        blocks = record.get("blocks", [])
        if not isinstance(blocks, list):
            raise ValueError("validation record blocks must be a list")
        for row in blocks:
            if not isinstance(row, Mapping):
                raise ValueError("validation block row must be an object")
            block = int(row["block"])
            gain = _finite(row["nll_gain"], f"validation nll_gain[{block}]")
            rows.setdefault(block, []).append({**row, "nll_gain": gain})
    if not rows:
        raise ValueError("validation probe contains no block rows")
    return rows


def _validation_cache_written(probe: Mapping[str, Any]) -> bool:
    """Report whether validation-time candidate tensors were materialized.

    A validation cache is allowed because it is built before the final quality
    stage and carries no test/quality metrics.  It is nevertheless a real
    checkpoint-like artifact and must not be hidden behind the historical
    ``candidate_checkpoint_written`` flag.
    """

    if probe.get("materialized_candidate_model") not in (None, ""):
        return True
    audit = probe.get("audit", {})
    if isinstance(audit, Mapping):
        blocks = audit.get("materialized_blocks", [])
        if isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)):
            return bool(blocks)
    return False


def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("cannot summarize an empty fold sequence")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(max(variance, 0.0) / len(values))


def _higher_quantile(values: Sequence[float], probability: float) -> float:
    """Small dependency-free finite-sample conformal quantile."""

    if not values:
        raise ValueError("conformal calibration requires at least one residual")
    if not 0.0 < probability <= 1.0:
        raise ValueError("quantile probability must lie in (0, 1]")
    ordered = sorted(_finite(value, "conformal residual") for value in values)
    # ``higher`` interpolation is conservative for an upper prediction bound.
    index = max(0, min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def _optional_safety_margin(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """Return the worst observed optional safety regression, if supplied."""

    values: list[float] = []
    for row in rows:
        for key in ("margin_violation_regression", "confident_flip_increase"):
            if key in row:
                values.append(_finite(row[key], key))
    return max(values) if values else None


def build_certificate(
    train_selector: Mapping[str, Any],
    validation_probe: Mapping[str, Any],
    *,
    train_probe: Mapping[str, Any] | None = None,
    alpha: float = 0.10,
    confidence_z: float = 1.0,
    min_validation_gain: float = 0.0,
    safety_margin_cap: float = 0.0,
    cost_per_candidate_seconds: float = 1.0,
    cost_penalty: float = 0.0,
    max_relative_ppl_degradation: float | None = None,
    observed_blocks: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build a frozen FS-CBA certificate from train and validation artifacts.

    ``observed_blocks`` is intentionally explicit.  The caller must provide
    the queue prefix that was materialised *after* the train selector was
    hashed.  This prevents a validation artifact from silently expanding the
    search set after the freeze boundary.
    """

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
    if max_relative_ppl_degradation is not None:
        max_relative_ppl_degradation = _finite(
            max_relative_ppl_degradation, "max_relative_ppl_degradation"
        )
        if max_relative_ppl_degradation < 0.0:
            raise ValueError("max_relative_ppl_degradation must be non-negative")
        # NLL is log perplexity.  The target tolerance is fixed before
        # validation is opened, so the conversion cannot tune itself to the
        # observed candidate outcomes.
        cost_penalty = math.log1p(max_relative_ppl_degradation) / cost_per_candidate_seconds

    queue = [int(block) for block in train_selector["ordered_acquisition_queue"]]
    validation_rows = _validation_rows(validation_probe)
    if observed_blocks is None:
        observed = [block for block in queue if block in validation_rows]
    else:
        observed = [int(block) for block in observed_blocks]
    if not observed:
        raise ValueError("FS-CBA requires at least one observed validation block")
    if observed != queue[: len(observed)]:
        raise ValueError("observed validation blocks must be a prefix of the frozen queue")
    if any(block not in validation_rows for block in observed):
        raise ValueError("validation probe is missing an observed queue block")

    intervals = train_selector["intervals"]
    calibrated_train = _train_summary(train_probe) if train_probe is not None else None
    proxy_calibration = (
        _fit_proxy_calibration(train_selector, calibrated_train)
        if calibrated_train is not None
        else {"slope": 1.0, "intercept": 0.0, "residual_radius": 0.0, "source": "selector_proxy_identity"}
    )
    if calibrated_train is not None:
        missing_observed = [block for block in observed if block not in calibrated_train]
        if missing_observed:
            raise ValueError(f"train calibration probe is missing observed blocks: {missing_observed}")
    observed_summaries: list[dict[str, Any]] = []
    residuals: list[float] = []
    accepted: list[int] = []
    rejected: list[int] = []
    for block in observed:
        rows = validation_rows[block]
        gains = [float(row["nll_gain"]) for row in rows]
        mean, standard_error = _mean_se(gains)
        lcb = mean - confidence_z * standard_error
        if calibrated_train is not None and block in calibrated_train:
            train_mean = calibrated_train[block]["mean"]
            train_standard_error = calibrated_train[block]["standard_error"]
            proxy_mean = train_mean
        else:
            raw_proxy = _finite(intervals[str(block)]["proxy_mean"], "proxy_mean")
            train_mean = float(proxy_calibration["slope"]) * raw_proxy + float(proxy_calibration["intercept"])
            train_standard_error = float(proxy_calibration["residual_radius"])
            proxy_mean = train_mean
        residuals.append(abs(mean - train_mean))
        optional_safety = _optional_safety_margin(rows)
        safety_ok = optional_safety is None or optional_safety <= safety_margin_cap
        passed = bool(lcb > min_validation_gain and safety_ok)
        (accepted if passed else rejected).append(block)
        observed_summaries.append(
            {
                "block": block,
                "fold_count": len(gains),
                "validation_mean_gain": mean,
                "validation_standard_error": standard_error,
                "validation_lcb": lcb,
                "train_proxy_mean": proxy_mean,
                "train_proxy_standard_error": train_standard_error,
                "absolute_proxy_residual": abs(mean - train_mean),
                "optional_safety_regression": optional_safety,
                "accepted": passed,
            }
        )

    # Split-conformal calibration uses only the observed prefix.  Bonferroni
    # over the finite queue keeps the upper prediction bound auditable.
    conformal_probability = 1.0 - alpha / max(1, len(queue))
    conformal_radius = _higher_quantile(residuals, conformal_probability)
    unobserved = queue[len(observed) :]
    unobserved_bounds: list[dict[str, Any]] = []
    for block in unobserved:
        interval = intervals[str(block)]
        if calibrated_train is not None and block in calibrated_train:
            train_mean = calibrated_train[block]["mean"]
            train_standard_error = calibrated_train[block]["standard_error"]
            proxy_ucb = train_mean + confidence_z * train_standard_error
            calibration_source = "train_exact_fold_mean_plus_confidence_radius"
        else:
            raw_proxy = _finite(interval["proxy_mean"], "proxy_mean")
            train_mean = float(proxy_calibration["slope"]) * raw_proxy + float(proxy_calibration["intercept"])
            train_standard_error = float(proxy_calibration["residual_radius"])
            proxy_ucb = train_mean + confidence_z * train_standard_error
            calibration_source = "affine_train_exact_to_rc2a_proxy_transfer"
        benefit_upper = proxy_ucb + conformal_radius + float(proxy_calibration["residual_radius"])
        net_upper = benefit_upper - cost_penalty * cost_per_candidate_seconds
        unobserved_bounds.append(
            {
                "block": block,
                "train_proxy_ucb": proxy_ucb,
                "train_proxy_mean": train_mean,
                "train_proxy_standard_error": train_standard_error,
                "conformal_radius": conformal_radius,
                "benefit_upper_bound": benefit_upper,
                "expected_candidate_cost_seconds": cost_per_candidate_seconds,
                "net_benefit_upper_bound": net_upper,
                "excluded_by_certificate": net_upper <= min_validation_gain,
                "calibration_source": calibration_source,
            }
        )
    max_unobserved_upper = max(
        (float(row["net_benefit_upper_bound"]) for row in unobserved_bounds),
        default=None,
    )
    max_unobserved_benefit_upper = max(
        (float(row["benefit_upper_bound"]) for row in unobserved_bounds),
        default=None,
    )
    all_unobserved_excluded = all(
        bool(row["excluded_by_certificate"]) for row in unobserved_bounds
    )
    all_unobserved_excluded_without_cost = all(
        float(row["benefit_upper_bound"]) <= min_validation_gain
        for row in unobserved_bounds
    )
    certificate_stop = bool(accepted and unobserved and all_unobserved_excluded)
    statistical_stop_without_cost = bool(
        accepted and unobserved and all_unobserved_excluded_without_cost
    )
    if certificate_stop:
        reason = "validation_acceptance_and_all_remaining_blocks_excluded"
    elif not accepted:
        reason = "no_validation_candidate_passed_risk_gate"
    elif not unobserved:
        reason = "queue_exhausted_without_remaining_block_certificate"
    else:
        reason = "remaining_block_upper_bound_not_excluded"
    validation_cache_written = _validation_cache_written(validation_probe)
    return {
        "method": "RAUBA-FS-CBA-fold-split-conformal-benefit-cost-v1",
        "selection_split": "train_then_validation",
        "train_selector_used": True,
        "validation_probe_used": True,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        # This field describes the certificate/final decision stage.  A
        # validation cache, if present, is reported separately below so the
        # audit cannot mistake cached tensors for an absent checkpoint.
        "candidate_checkpoint_written": False,
        "validation_cache_checkpoint_written": validation_cache_written,
        "final_candidate_checkpoint_written": False,
        "selection_frozen_before_validation": True,
        "frozen_queue": queue,
        "observed_validation_blocks": observed,
        "accepted_blocks": accepted,
        "rejected_blocks": rejected,
        "observed_summaries": observed_summaries,
        "remaining_block_bounds": unobserved_bounds,
        "certificate": {
            "stop": certificate_stop,
            "reason": reason,
            "threshold": min_validation_gain,
            "max_unobserved_net_benefit_upper_bound": max_unobserved_upper,
            "max_unobserved_benefit_upper_bound": max_unobserved_benefit_upper,
            "all_remaining_blocks_excluded": all_unobserved_excluded,
            "statistical_stop_without_cost_penalty": statistical_stop_without_cost,
            "stop_depends_on_cost_penalty": certificate_stop != statistical_stop_without_cost,
            "familywise_alpha": alpha,
            "conformal_probability": conformal_probability,
            "conformal_radius": conformal_radius,
            "confidence_z": confidence_z,
            "safety_margin_cap": safety_margin_cap,
            "calibration_source": (
                "train_exact_probe_plus_proxy_transfer"
                if calibrated_train is not None
                else "selector_proxy_fallback"
            ),
            "proxy_calibration": proxy_calibration,
        },
        "cost_model": {
            "expected_candidate_cost_seconds": cost_per_candidate_seconds,
            "cost_penalty": cost_penalty,
            "max_relative_ppl_degradation": max_relative_ppl_degradation,
            "observed_candidate_count": len(observed),
            "charged_validation_preparation_seconds": len(observed) * cost_per_candidate_seconds,
            "validation_cache_checkpoint_written": validation_cache_written,
        },
        "interpretation": (
            "Validation-fold acceptance and a finite-queue upper prediction bound are both required. "
            "If stop is false, the method is an explicit non-certifying result and must not be "
            "reported as an automatic budget decision."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-selector", type=Path, required=True)
    parser.add_argument(
        "--train-probe",
        type=Path,
        default=None,
        help="Optional exact train-fold probe used to calibrate proxy units before validation.",
    )
    parser.add_argument("--validation-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observed-blocks", default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--min-validation-gain", type=float, default=0.0)
    parser.add_argument("--safety-margin-cap", type=float, default=0.0)
    parser.add_argument("--cost-per-candidate-seconds", type=float, default=1.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument(
        "--max-relative-ppl-degradation",
        type=float,
        default=None,
        help="Fixed pre-validation PPL tolerance; converted to log-PPL benefit/second.",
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
        train_probe=_load(args.train_probe) if args.train_probe is not None else None,
        alpha=args.alpha,
        confidence_z=args.confidence_z,
        min_validation_gain=args.min_validation_gain,
        safety_margin_cap=args.safety_margin_cap,
        cost_per_candidate_seconds=args.cost_per_candidate_seconds,
        cost_penalty=args.cost_penalty,
        max_relative_ppl_degradation=args.max_relative_ppl_degradation,
        observed_blocks=observed,
    )
    payload["train_selector"] = str(args.train_selector.resolve())
    payload["train_selector_sha256"] = _sha256(args.train_selector)
    if args.train_probe is not None:
        payload["train_probe"] = str(args.train_probe.resolve())
        payload["train_probe_sha256"] = _sha256(args.train_probe)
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
