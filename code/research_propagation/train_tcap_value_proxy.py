"""Fit a train-only cross-model TCAP value calibrator.

The calibrator maps rank-normalised, train-only DCEP/TCAP proxy views to the
train-fold NLL gain measured by a *development* exact probe.  It is deliberately
model-family metadata rather than a quality tuner: no validation, C4, WikiText
held-out, or lm-eval fields are accepted.  The resulting JSON is frozen before
the prospective model is selected and can be reused by the anytime selector.

This utility is CPU-only.  Exact development probes are supplied explicitly so
their candidate-generation cost remains auditable rather than being hidden in
the prospective run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


FEATURE_NAMES = (
    "score_rank",
    "standard_error_rank",
    "response_rank",
    "residual_rank",
    "cotangent_rank",
    "riub_rank",
)
UTILITY_UNIT = "train_nll_gain"


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _rank(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("cannot rank an empty sequence")
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    if len(order) == 1:
        return [0.5]
    result = [0.0] * len(order)
    denominator = float(len(order) - 1)
    for position, index in enumerate(order):
        result[index] = position / denominator
    return result


def probe_features(probe: Mapping[str, Any], *, confidence_z: float = 1.96) -> dict[int, list[float]]:
    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty scores")
    by_block: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("every score row must be an object")
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate score row for block {block}")
        by_block[block] = row
    blocks = sorted(by_block)
    if blocks != list(range(max(blocks) + 1)):
        raise ValueError("probe score blocks must be contiguous")
    depth = len(blocks)

    def array(name: str) -> list[float]:
        values = probe.get(name)
        if not isinstance(values, list) or len(values) < depth:
            raise ValueError(f"probe must contain {name} for every block")
        return [_finite(values[index], f"{name}[{index}]") for index in blocks]

    score = [_finite(by_block[index]["score"], f"score[{index}]") for index in blocks]
    standard_error = [
        _finite(by_block[index]["standard_error"], f"standard_error[{index}]")
        for index in blocks
    ]
    response = [abs(value) for value in array("block_linear_displacement_gain")]
    residual = [abs(value) for value in array("residual_norm")]
    cotangent = [abs(value) for value in array("cotangent_norm")]
    views = [
        _rank(score),
        _rank(standard_error),
        _rank(response),
        _rank(residual),
        _rank(cotangent),
        _rank([residual[i] * cotangent[i] for i in range(depth)]),
    ]
    return {
        block: [float(view[index]) for view in views]
        for index, block in enumerate(blocks)
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_train_only(payload: Mapping[str, Any], path: Path) -> None:
    input_audit = payload.get("input_audit", {})
    if isinstance(input_audit, Mapping) and input_audit.get("heldout_or_test_read") is True:
        raise ValueError(f"{path} is not train-only")
    if payload.get("validation_or_test_input") is not None:
        raise ValueError(f"{path} contains validation/test input")
    forbidden = ("quality", "c4", "wiki", "wikitext", "lm_eval", "accuracy", "ppl")
    encoded = json.dumps(payload, ensure_ascii=False).lower()
    if any(token in encoded for token in forbidden):
        # Paths and ordinary method descriptions may contain these words in
        # provenance; reject only explicit metric-like keys to avoid a brittle
        # false positive on historical metadata.
        for key in payload:
            if any(token in str(key).lower() for token in forbidden):
                raise ValueError(f"{path} contains forbidden post-selection field {key}")
        for row in payload.get("summary", []):
            if isinstance(row, Mapping) and any(
                token in str(key).lower() for key in row for token in forbidden
            ):
                raise ValueError(f"{path} contains forbidden post-selection summary field")


def _collect_targets(paths: Sequence[Path]) -> dict[int, float]:
    targets: dict[int, list[float]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        _validate_train_only(payload, path)
        summary = payload.get("summary")
        if not isinstance(summary, list) or not summary:
            raise ValueError(f"{path} does not contain exact summary rows")
        for row in summary:
            if not isinstance(row, Mapping) or "block" not in row or "mean_nll_gain" not in row:
                raise ValueError(f"{path} has malformed exact summary row")
            block = int(row["block"])
            targets.setdefault(block, []).append(_finite(row["mean_nll_gain"], f"gain[{block}]"))
    # Repeated historical probes of the same train-fold block are collapsed by
    # the median, preventing duplicate experiments from changing the fit.
    return {
        block: float(np.median(values))
        for block, values in sorted(targets.items())
    }


def fit_calibrator(
    clean_probe: Mapping[str, Any],
    exact_probes: Sequence[Path],
    *,
    ridge: float = 0.01,
    confidence_z: float = 1.96,
    conformal_alpha: float = 0.10,
) -> dict[str, Any]:
    if ridge < 0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative")
    if not 0.0 < conformal_alpha < 1.0:
        raise ValueError("conformal_alpha must lie in (0, 1)")
    features = probe_features(clean_probe, confidence_z=confidence_z)
    targets = _collect_targets(exact_probes)
    common = sorted(set(features) & set(targets))
    if len(common) < len(FEATURE_NAMES) + 2:
        raise ValueError("not enough overlapping train blocks to fit calibrator")
    design = np.asarray([[1.0, *features[block]] for block in common], dtype=float)
    response = np.asarray([targets[block] for block in common], dtype=float)
    penalty = ridge * np.eye(design.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ response)
    fitted = design @ coefficients
    residuals = np.abs(response - fitted)
    # Split-conformal finite-sample quantile with conservative ceil indexing.
    rank = min(len(residuals) - 1, int(math.ceil((len(residuals) + 1) * (1.0 - conformal_alpha))) - 1)
    conformal_radius = float(np.sort(residuals)[rank])
    return {
        "method": "AC-CPC train-only cross-model value calibration",
        "status": "calibrated",
        "utility_unit": UTILITY_UNIT,
        "feature_order": list(FEATURE_NAMES),
        "coefficients": [float(value) for value in coefficients],
        "ridge": float(ridge),
        "confidence_z": float(confidence_z),
        "conformal_alpha": float(conformal_alpha),
        "conformal_radius": conformal_radius,
        "development_blocks": common,
        "development_sample_count": len(common),
        "development_target_summary": {
            "min": float(np.min(response)),
            "max": float(np.max(response)),
            "median": float(np.median(response)),
        },
        "audit": {
            "selection_split": "train",
            "heldout_or_test_read": False,
            "quality_metrics_read": False,
            "candidate_checkpoints_written_at_calibration": 0,
            "calibration_uses_exact_train_probe": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-probe", type=Path, required=True)
    parser.add_argument("--exact-probe", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--conformal-alpha", type=float, default=0.10)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    clean_path = args.clean_probe.resolve()
    clean_probe = json.loads(clean_path.read_text(encoding="utf-8"))
    _validate_train_only(clean_probe, clean_path)
    result = fit_calibrator(
        clean_probe,
        [path.resolve() for path in args.exact_probe],
        ridge=args.ridge,
        confidence_z=args.confidence_z,
        conformal_alpha=args.conformal_alpha,
    )
    result["clean_probe"] = str(clean_path)
    result["clean_probe_sha256"] = _sha256(clean_path)
    result["exact_probes"] = [
        {"path": str(path.resolve()), "sha256": _sha256(path.resolve())}
        for path in args.exact_probe
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "development_sample_count": result["development_sample_count"], "conformal_radius": result["conformal_radius"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
