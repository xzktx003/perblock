"""Train-only cross-model conformal screening for candidate acquisition.

This module is a deliberately conservative extension of the RCCA/ACE policy.
It predicts a block's *train NLL gain* from raw structural signatures using
labels from other models only, obtains an out-of-model residual distribution,
and applies a finite-sample cross-fitted residual radius.  A block is
eligible for candidate construction only when its conformal lower gain bound
beats the registered acquisition-cost threshold.

The result is a candidate-free screen, not a held-out quality guarantee.  The
coverage statement is conditional on exchangeability of target blocks with the
non-target calibration models; with too few source models the selector
abstains rather than silently presenting an uncertified queue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from research_propagation.select_meta_calibrated_fs_cba import (
    _calibration_examples_from_bank,
    _fit_ridge,
    _model_normalized_vectors,
    _predict,
    _raw_feature_rows,
)


METHOD = "RAUBA-cross-model-conformal-RCCA-v1"
EPS = 1e-12


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_train_only_base_selector(selector: Mapping[str, Any]) -> None:
    if selector.get("selection_split") != "train":
        raise ValueError("base selector must use the train split")
    if selector.get("quality_metrics_read") is not False:
        raise ValueError("base selector consumed quality metrics")
    if selector.get("heldout_or_test_read") is not False:
        raise ValueError("base selector consumed held-out/test data")
    if selector.get("candidate_checkpoint_written") is not False:
        raise ValueError("base selector wrote a candidate checkpoint")
    if not isinstance(selector.get("ordered_acquisition_queue"), list):
        raise ValueError("base selector must contain ordered_acquisition_queue")


def split_conformal_quantile(residuals: Sequence[float], alpha: float) -> float:
    """Return the finite-sample conformal order-statistic residual quantile.

    For ``n`` calibration residuals this uses the order statistic at
    ``ceil((n+1)(1-alpha))`` (capped at ``n``), rather than an in-sample
    maximum or a model-dependent standard-error heuristic.
    """

    if not residuals:
        raise ValueError("at least one residual is required")
    alpha = _finite(alpha, "alpha")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    values = sorted(_finite(value, "residual") for value in residuals)
    rank = min(len(values), max(1, math.ceil((len(values) + 1) * (1.0 - alpha))))
    return float(values[rank - 1])


def _leave_one_model_out(
    examples: Sequence[Mapping[str, Any]],
    *,
    ridge: float,
) -> tuple[list[float], list[float], list[str]]:
    groups = sorted({str(example["model_id"]) for example in examples})
    if len(groups) < 2:
        raise ValueError("at least two non-target calibration models are required")
    predictions: list[float] = []
    labels: list[float] = []
    held_out_models: list[str] = []
    for held_out in groups:
        train = [example for example in examples if str(example["model_id"]) != held_out]
        test = [example for example in examples if str(example["model_id"]) == held_out]
        if len(train) < 2 or not test:
            raise ValueError(f"insufficient leave-one-model-out rows for {held_out}")
        coefficients = _fit_ridge(train, ridge)
        predictions.extend(_predict(coefficients, example["features"]) for example in test)
        labels.extend(_finite(example["label"], f"label[{held_out}]") for example in test)
        held_out_models.append(held_out)
    return predictions, labels, held_out_models


def _fit_oof_calibration(
    examples: Sequence[Mapping[str, Any]],
    *,
    ridge: float,
) -> dict[str, Any]:
    raw_predictions, labels, held_out_models = _leave_one_model_out(examples, ridge=ridge)
    # Do not fit an affine map on the same OOF predictions that later define
    # the conformal residuals.  That would make the calibration residuals
    # optimistic and invalidate a strict finite-sample split-conformal claim.
    # The raw ridge prediction is already in the train-gain label unit because
    # the response used to fit it is the train NLL gain.
    residuals = [abs(label - prediction) for label, prediction in zip(labels, raw_predictions)]
    return {
        "raw_oof_predictions": raw_predictions,
        "oof_labels": labels,
        "oof_residuals": residuals,
        "held_out_models": held_out_models,
        "slope": 1.0,
        "intercept": 0.0,
        "post_fit_calibration": "identity",
    }


def _queue_from_survivors(
    survivors: Sequence[int],
    *,
    conformal_lcb: Mapping[int, float],
    base_selector: Mapping[str, Any] | None,
    hard_budget: int,
) -> list[int]:
    survivor_set = set(int(block) for block in survivors)
    ordered: list[int] = []
    if base_selector is not None:
        for block in base_selector["ordered_acquisition_queue"]:
            block = int(block)
            if block in survivor_set and block not in ordered:
                ordered.append(block)
    for block in sorted(survivor_set, key=lambda value: (-conformal_lcb[value], value)):
        if block not in ordered:
            ordered.append(block)
    return ordered[: max(0, hard_budget)]


def build_selector(
    target_probe: Mapping[str, Any],
    calibration_bank: Mapping[str, Any],
    *,
    target_model_id: str,
    base_selector: Mapping[str, Any] | None = None,
    target_probe_path: Path | None = None,
    calibration_bank_path: Path | None = None,
    base_selector_path: Path | None = None,
    alpha: float = 0.2,
    ridge: float = 0.01,
    calibration_mode: str = "rank",
    hard_budget: int = 3,
    candidate_cost_seconds: float = 1.0,
    cost_penalty: float = 0.0,
    min_source_models: int = 2,
) -> dict[str, Any]:
    if hard_budget <= 0:
        raise ValueError("hard_budget must be positive")
    if min_source_models < 2:
        raise ValueError("min_source_models must be at least two")
    candidate_cost_seconds = _finite(candidate_cost_seconds, "candidate_cost_seconds")
    cost_penalty = _finite(cost_penalty, "cost_penalty")
    if candidate_cost_seconds <= 0.0 or cost_penalty < 0.0:
        raise ValueError("candidate cost must be positive and cost penalty non-negative")
    if base_selector is not None:
        _assert_train_only_base_selector(base_selector)

    target_source = str(target_probe_path) if target_probe_path is not None else "target_probe"
    target_features = _raw_feature_rows(target_probe, source=target_source)
    target_vectors = _model_normalized_vectors(target_features, mode=calibration_mode)
    bank_path = calibration_bank_path if calibration_bank_path is not None else Path(".")
    examples, target_label_rows = _calibration_examples_from_bank(
        calibration_bank,
        bank_path=bank_path,
        target_model_id=target_model_id,
        calibration_mode=calibration_mode,
    )
    if target_label_rows:
        raise ValueError(
            "calibration bank contains exact labels for target model "
            f"{target_model_id}: {target_label_rows[:5]}"
        )
    source_model_ids = sorted({str(example["model_id"]) for example in examples})
    result_base = {
        "method": METHOD,
        # Keep the canonical runner contract while recording the more precise
        # provenance in a separate field.  A non-empty output queue can
        # therefore be consumed by the existing single-GPU runner without
        # weakening its train-only audit.
        "selection_split": "train",
        "calibration_split": "train_cross_model_calibration",
        "target_model_id": target_model_id,
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "target_exact_label_used": False,
        "candidate_checkpoint_written": False,
        "cpu_only": True,
        "alpha": float(alpha),
        "calibration_mode": calibration_mode,
        "hard_budget": int(hard_budget),
        "candidate_cost_seconds": float(candidate_cost_seconds),
        "cost_penalty": float(cost_penalty),
        "target_label_audit": {
            "policy": "reject_if_target_model_exact_label_present",
            "target_model_id": target_model_id,
            "target_exact_label_rows_seen": 0,
            "target_exact_label_used": False,
            "source_model_ids_used_for_labels": source_model_ids,
        },
    }
    if len(source_model_ids) < min_source_models:
        return {
            **result_base,
            "status": "abstained_insufficient_source_models",
            "abstention_reason": (
                f"need at least {min_source_models} non-target models, "
                f"received {len(source_model_ids)}"
            ),
            "ordered_acquisition_queue": [],
            "candidate_budget": 0,
            "intervals": {},
            "screening": {
                "available_block_count": len(target_vectors),
                "screened_out_block_count": len(target_vectors),
                "eligible_block_count": 0,
                "anchor_fallback_if_queue_empty": True,
            },
            "theorem_contract": {
                "coverage": "not activated because the cross-model calibration sample is insufficient",
                "non_guarantee": "no target exact labels or held-out metrics were used",
                "fallback": "retain the frozen deployment anchor",
            },
        }

    oof = _fit_oof_calibration(examples, ridge=ridge)
    radius = split_conformal_quantile(oof["oof_residuals"], alpha)
    coefficients = _fit_ridge(examples, ridge)
    slope = float(oof["slope"])
    intercept = float(oof["intercept"])
    scores: list[dict[str, Any]] = []
    for block in sorted(target_vectors):
        raw_prediction = _predict(coefficients, target_vectors[block])
        prediction = raw_prediction
        lower = prediction - radius
        upper = prediction + radius
        net_lower = lower - cost_penalty * candidate_cost_seconds
        rejected = net_lower <= 0.0
        scores.append(
            {
                "block": int(block),
                "raw_prediction": raw_prediction,
                "calibrated_train_nll_gain": prediction,
                "conformal_radius": radius,
                "conformal_lcb": lower,
                "conformal_ucb": upper,
                # Canonical FS-CBA aliases required by the existing runner.
                "proxy_mean": prediction,
                "proxy_lcb": lower,
                "proxy_ucb": upper,
                "net_benefit_lcb": net_lower,
                "precertificate_rejected": rejected,
                "features": {
                    name: float(value)
                    for name, value in zip(
                        (
                            "depth_fraction",
                            "lcg_acquisition_score",
                            "lcg_mean_gain",
                            "lcg_standard_error",
                            "v37_acquisition_score",
                            "v37_mean",
                            "v37_standard_error",
                            "aligned_descent_mean",
                            "log1p_local_error_mse",
                            "log1p_reconstruction_loss_mean",
                            "log1p_repair_upper_bound_mean",
                        ),
                        target_vectors[block],
                    )
                },
            }
        )
    by_block = {int(row["block"]): row for row in scores}
    survivors = [block for block, row in by_block.items() if not row["precertificate_rejected"]]
    lcb_by_block = {block: float(row["conformal_lcb"]) for block, row in by_block.items()}
    queue = _queue_from_survivors(
        survivors,
        conformal_lcb=lcb_by_block,
        base_selector=base_selector,
        hard_budget=hard_budget,
    )
    ranked_scores = sorted(
        scores,
        key=lambda row: (
            bool(row["precertificate_rejected"]),
            -float(row["net_benefit_lcb"]),
            int(row["block"]),
        ),
    )
    return {
        **result_base,
        "status": "calibrated" if queue else "calibrated_anchor_fallback",
        "ordered_acquisition_queue": queue,
        "candidate_budget": len(queue),
        "scores": ranked_scores,
        "intervals": {str(block): row for block, row in by_block.items()},
        "screening": {
            "available_block_count": len(scores),
            "screened_out_block_count": len(scores) - len(survivors),
            "eligible_block_count": len(survivors),
            "anchor_fallback_if_queue_empty": not bool(queue),
        },
        "training_metadata": {
            "source_model_ids": source_model_ids,
            "held_out_models": oof["held_out_models"],
            "training_example_count": len(examples),
            "ridge": float(ridge),
            "coefficients": [float(value) for value in coefficients],
            "post_fit_calibration": "identity",
            "monotone_affine": {"slope": slope, "intercept": intercept},
            "oof_residual_count": len(oof["oof_residuals"]),
            "conformal_radius": radius,
        },
        "provenance": {
            "target_probe": str(target_probe_path) if target_probe_path is not None else None,
            "target_probe_sha256": _sha256(target_probe_path) if target_probe_path is not None else None,
            "calibration_bank": str(calibration_bank_path) if calibration_bank_path is not None else None,
            "calibration_bank_sha256": _sha256(calibration_bank_path) if calibration_bank_path is not None else None,
            "base_selector": str(base_selector_path) if base_selector_path is not None else None,
            "base_selector_sha256": _sha256(base_selector_path) if base_selector_path is not None else None,
        },
        "theorem_contract": {
            "objective": "screen blocks whose calibrated train NLL gain lower bound cannot pay candidate cost",
            "coverage": (
                f"cross-fitted residual marginal coverage target at nominal 1-alpha={1.0-alpha:.4f} "
                "under exchangeability of target blocks with non-target calibration blocks"
            ),
            "conditional_rejection": (
                "precertificate_rejected is justified only under the stated cross-model exchangeability "
                "and label-unit alignment assumptions"
            ),
            "non_guarantee": "not an unconditional held-out PPL, lm_eval, or CIRS guarantee",
            "authoritative_gate": "exact train-fold validation/CIRS remains authoritative after queue freeze",
            "fallback": "the frozen anchor remains the deployment incumbent when the queue is empty",
        },
        "base_selector_fusion": {
            "enabled": base_selector is not None,
            "ordering_only": True,
            "base_selector_sha256": _sha256(base_selector_path) if base_selector_path is not None else None,
        },
    }


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-probe", type=Path, required=True)
    parser.add_argument("--calibration-bank", type=Path, required=True)
    parser.add_argument("--target-model-id", required=True)
    parser.add_argument("--base-selector", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--calibration-mode", choices=("raw", "rank", "robust_z"), default="rank")
    parser.add_argument("--hard-budget", type=int, default=3)
    parser.add_argument("--candidate-cost-seconds", type=float, default=1.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    target_path = args.target_probe.resolve()
    bank_path = args.calibration_bank.resolve()
    base_path = args.base_selector.resolve() if args.base_selector is not None else None
    result = build_selector(
        _load(target_path),
        _load(bank_path),
        target_model_id=args.target_model_id,
        base_selector=_load(base_path) if base_path is not None else None,
        target_probe_path=target_path,
        calibration_bank_path=bank_path,
        base_selector_path=base_path,
        alpha=args.alpha,
        ridge=args.ridge,
        calibration_mode=args.calibration_mode,
        hard_budget=args.hard_budget,
        candidate_cost_seconds=args.candidate_cost_seconds,
        cost_penalty=args.cost_penalty,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": result["status"],
                "queue": result["ordered_acquisition_queue"],
                "screened_out": result["screening"]["screened_out_block_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
