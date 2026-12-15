"""CPU-only cross-model pre-ranker for FS-CBA candidate acquisition.

The selector is intentionally placed before any target-model exact candidate
generation.  It reads a target raw signature probe plus a calibration bank
whose exact labels come only from *other* models, fits a leave-one-model-out
ridge value proxy, applies a monotone affine calibration in train NLL-gain
units, and emits a frozen top-k block queue.

The calibration bank may be either a flat list of labelled block records or a
model-level bank that points at raw signature probes with per-block labels.
Held-out/test/quality fields are rejected, and exact labels for the target
model are forbidden rather than silently ignored.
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
)

CALIBRATION_MODES = ("raw", "rank", "robust_z")

LABEL_KEYS = (
    "exact_train_nll_gain",
    "train_nll_gain",
    "mean_nll_gain",
    "nll_gain",
    "exact_gain",
    "label",
)

FORBIDDEN_AUDIT_KEYS = {
    "quality_metrics_read",
    "heldout_or_test_read",
    "candidate_checkpoint_written",
}


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _contains_test_or_quality_key(value: Any, *, path: str = "$") -> str | None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_lower = str(key).lower()
            if key_lower in {"test", "heldout", "held_out"}:
                return f"{path}.{key}"
            if "lm_eval" in key_lower or "accuracy" in key_lower or key_lower in {"ppl", "perplexity"}:
                return f"{path}.{key}"
            nested = _contains_test_or_quality_key(child, path=f"{path}.{key}")
            if nested is not None:
                return nested
    elif isinstance(value, list):
        for index, child in enumerate(value):
            nested = _contains_test_or_quality_key(child, path=f"{path}[{index}]")
            if nested is not None:
                return nested
    return None


def _assert_train_only_probe(payload: Mapping[str, Any], *, source: str) -> None:
    if payload.get("quality_metrics_read") is True:
        raise ValueError(f"{source} reports quality metric access")
    if payload.get("heldout_or_test_read") is True:
        raise ValueError(f"{source} reports held-out/test access")
    validation_or_test = payload.get("validation_or_test_input")
    if validation_or_test not in (None, ""):
        raise ValueError(f"{source} contains validation/test input")
    dataset = str(payload.get("dataset", "")).lower()
    if ":test" in dataset or " test" in dataset or "validation" in dataset:
        raise ValueError(f"{source} is not a train-only signature probe")
    audit = payload.get("audit", {})
    if isinstance(audit, Mapping):
        if audit.get("heldout_or_test_read") is True or audit.get("quality_metrics_read") is True:
            raise ValueError(f"{source} audit reports forbidden metric access")


def _assert_train_only_bank(payload: Mapping[str, Any], *, source: str) -> None:
    for key in FORBIDDEN_AUDIT_KEYS:
        if payload.get(key) is True:
            raise ValueError(f"{source} reports forbidden field {key}=true")
    forbidden = _contains_test_or_quality_key(payload)
    if forbidden is not None:
        # Explicit split labels such as ``label_split: train`` are allowed; a
        # literal ``test`` key/metric key is not.
        raise ValueError(f"{source} contains forbidden held-out/test/quality key at {forbidden}")


def _assert_train_only_base_selector(selector: Mapping[str, Any], *, source: str) -> None:
    if selector.get("selection_split") != "train":
        raise ValueError(f"{source} must be a train-only base selector")
    if selector.get("quality_metrics_read") is not False:
        raise ValueError(f"{source} consumed quality metrics")
    if selector.get("heldout_or_test_read") is not False:
        raise ValueError(f"{source} consumed held-out/test input")
    if selector.get("candidate_checkpoint_written") is not False:
        raise ValueError(f"{source} wrote a candidate checkpoint")
    intervals = selector.get("intervals")
    if not isinstance(intervals, Mapping) or not intervals:
        raise ValueError(f"{source} must contain proxy intervals")


def _base_proxy_means(selector: Mapping[str, Any], *, source: str) -> dict[int, float]:
    _assert_train_only_base_selector(selector, source=source)
    intervals = selector["intervals"]
    assert isinstance(intervals, Mapping)
    result: dict[int, float] = {}
    for key, row in intervals.items():
        if not isinstance(row, Mapping):
            raise ValueError(f"{source} interval {key} must be an object")
        if "proxy_mean" not in row:
            raise ValueError(f"{source} interval {key} lacks proxy_mean")
        result[int(key)] = _finite(row["proxy_mean"], f"{source}.intervals[{key}].proxy_mean")
    return result


def _label_from_row(row: Mapping[str, Any], *, source: str) -> float | None:
    for key in LABEL_KEYS:
        if key in row and row[key] is not None:
            return _finite(row[key], f"{source}.{key}")
    return None


def _rows_from_probe(probe: Mapping[str, Any], *, source: str) -> list[Mapping[str, Any]]:
    summary = probe.get("summary")
    if not isinstance(summary, list) or not summary:
        raise ValueError(f"{source} must contain non-empty summary rows")
    rows: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    for row in summary:
        if not isinstance(row, Mapping):
            raise ValueError(f"{source} summary row must be an object")
        block = int(row["block"])
        if block in seen:
            raise ValueError(f"{source} contains duplicate block {block}")
        seen.add(block)
        rows.append(row)
    return rows


def _raw_feature_rows(probe: Mapping[str, Any], *, source: str) -> dict[int, dict[str, float]]:
    _assert_train_only_probe(probe, source=source)
    rows = _rows_from_probe(probe, source=source)
    depth = max(int(row["block"]) for row in rows) + 1
    denominator = max(depth - 1, 1)
    result: dict[int, dict[str, float]] = {}
    for row in rows:
        block = int(row["block"])
        local_error = max(_finite(row.get("local_error_mse", 0.0), f"{source}.local_error_mse"), 0.0)
        recon_loss = max(
            _finite(row.get("reconstruction_loss_mean", 0.0), f"{source}.reconstruction_loss_mean"),
            0.0,
        )
        repair_bound = max(
            _finite(row.get("repair_upper_bound_mean", 0.0), f"{source}.repair_upper_bound_mean"),
            0.0,
        )
        result[block] = {
            "depth_fraction": float(block / denominator),
            "lcg_acquisition_score": _finite(
                row.get("lcg_acquisition_score", row.get("score", 0.0)),
                f"{source}.lcg_acquisition_score",
            ),
            "lcg_mean_gain": _finite(row.get("lcg_mean_gain", 0.0), f"{source}.lcg_mean_gain"),
            "lcg_standard_error": _finite(
                row.get("lcg_standard_error", 0.0), f"{source}.lcg_standard_error"
            ),
            "v37_acquisition_score": _finite(
                row.get("v37_acquisition_score", 0.0), f"{source}.v37_acquisition_score"
            ),
            "v37_mean": _finite(row.get("v37_mean", 0.0), f"{source}.v37_mean"),
            "v37_standard_error": _finite(
                row.get("v37_standard_error", 0.0), f"{source}.v37_standard_error"
            ),
            "aligned_descent_mean": _finite(
                row.get("aligned_descent_mean", row.get("v37_mean", 0.0)),
                f"{source}.aligned_descent_mean",
            ),
            "log1p_local_error_mse": math.log1p(local_error),
            "log1p_reconstruction_loss_mean": math.log1p(recon_loss),
            "log1p_repair_upper_bound_mean": math.log1p(repair_bound),
        }
    return result


def _feature_vector(row: Mapping[str, float]) -> list[float]:
    return [_finite(row[name], name) for name in FEATURE_NAMES]


def _average_ranks(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("cannot rank an empty sequence")
    if len(values) == 1:
        return [0.5]
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0 / (len(values) - 1)
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def _rank_by_block(values_by_block: Mapping[int, float]) -> dict[int, float]:
    blocks = sorted(values_by_block)
    ranks = _average_ranks([values_by_block[block] for block in blocks])
    return {block: float(rank) for block, rank in zip(blocks, ranks)}


def _model_normalized_vectors(
    feature_rows: Mapping[int, Mapping[str, float]],
    *,
    mode: str,
) -> dict[int, list[float]]:
    """Transform feature vectors inside one model before cross-model fitting."""

    if mode not in CALIBRATION_MODES:
        raise ValueError(f"calibration_mode must be one of {CALIBRATION_MODES}")
    blocks = sorted(feature_rows)
    if mode == "raw":
        return {block: _feature_vector(feature_rows[block]) for block in blocks}

    columns = {
        name: [_finite(feature_rows[block][name], f"{name}[{block}]") for block in blocks]
        for name in FEATURE_NAMES
    }
    transformed: dict[str, list[float]] = {}
    for name, values in columns.items():
        if mode == "rank":
            transformed[name] = _average_ranks(values)
        else:
            median = float(np.median(np.asarray(values, dtype=float)))
            deviations = np.asarray([abs(value - median) for value in values], dtype=float)
            mad = float(np.median(deviations))
            scale = 1.4826 * mad
            if scale <= 1e-12:
                q75, q25 = np.percentile(np.asarray(values, dtype=float), [75.0, 25.0])
                scale = float((q75 - q25) / 1.349) if q75 > q25 else 1.0
            transformed[name] = [float((value - median) / scale) for value in values]
    return {
        block: [transformed[name][index] for name in FEATURE_NAMES]
        for index, block in enumerate(blocks)
    }


def _model_id(payload: Mapping[str, Any], fallback: str) -> str:
    for key in ("model_id", "model", "source_model", "source"):
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return fallback


def _labels_from_mapping(labels: Mapping[str, Any], *, source: str) -> dict[int, float]:
    result: dict[int, float] = {}
    for key, value in labels.items():
        if isinstance(value, Mapping):
            label = _label_from_row(value, source=f"{source}.{key}")
            if label is None:
                continue
            result[int(key)] = label
        else:
            result[int(key)] = _finite(value, f"{source}.{key}")
    return result


def _calibration_examples_from_bank(
    bank: Mapping[str, Any],
    *,
    bank_path: Path,
    target_model_id: str,
    calibration_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    _assert_train_only_bank(bank, source=str(bank_path))
    base = bank_path.parent
    entries = bank.get("records")
    if entries is None:
        entries = bank.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError("calibration bank must contain non-empty records or models")

    examples: list[dict[str, Any]] = []
    excluded_target_rows: list[dict[str, Any]] = []
    for entry_index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError("calibration bank entries must be objects")
        model_id = _model_id(entry, fallback=f"entry_{entry_index}")
        if "raw_signature_probe" in entry:
            probe_path = Path(str(entry["raw_signature_probe"]))
            if not probe_path.is_absolute():
                probe_path = base / probe_path
            probe = _load_json(probe_path)
            features = _raw_feature_rows(probe, source=str(probe_path))
            normalized = _model_normalized_vectors(features, mode=calibration_mode)
            labels_raw = entry.get("labels", entry.get("exact_labels", {}))
            if not isinstance(labels_raw, Mapping):
                raise ValueError(f"model entry {model_id} labels must be an object")
            labels = _labels_from_mapping(labels_raw, source=f"calibration_bank.{model_id}.labels")
            for block, label in labels.items():
                if model_id == target_model_id:
                    excluded_target_rows.append({"model_id": model_id, "block": block})
                    continue
                if block not in features:
                    raise ValueError(f"calibration label for {model_id} block {block} lacks features")
                examples.append(
                    {
                        "model_id": model_id,
                        "block": block,
                        "features": normalized[block],
                        "label": label,
                        "feature_source": str(probe_path),
                        "normalization_scope": "model_raw_signature_probe",
                    }
                )
            continue

        block = int(entry["block"])
        label = _label_from_row(entry, source=f"calibration_bank.records[{entry_index}]")
        if label is None:
            continue
        if model_id == target_model_id:
            excluded_target_rows.append({"model_id": model_id, "block": block})
            continue
        feature_values: dict[str, float] = {}
        nested_features = entry.get("features")
        if isinstance(nested_features, Mapping):
            feature_values.update({name: _finite(nested_features.get(name, 0.0), name) for name in FEATURE_NAMES})
        else:
            for name in FEATURE_NAMES:
                feature_values[name] = _finite(entry.get(name, 0.0), name)
        examples.append(
            {
                "model_id": model_id,
                "block": block,
                "features": _feature_vector(feature_values),
                "label": label,
                "feature_source": "calibration_bank_record",
                "normalization_scope": "calibration_bank_record_raw",
            }
        )
    if calibration_mode != "raw":
        # Flat record banks do not provide an unlabeled full-model feature
        # table.  Normalize the available labelled records within each source
        # model so they still have a comparable per-model scale, while model
        # entries above use the full raw signature probe.
        by_model: dict[str, list[dict[str, Any]]] = {}
        for example in examples:
            if example["feature_source"] == "calibration_bank_record":
                by_model.setdefault(str(example["model_id"]), []).append(example)
        for model_examples in by_model.values():
            feature_rows = {
                int(example["block"]): {
                    name: float(value) for name, value in zip(FEATURE_NAMES, example["features"])
                }
                for example in model_examples
            }
            normalized = _model_normalized_vectors(feature_rows, mode=calibration_mode)
            for example in model_examples:
                example["features"] = normalized[int(example["block"])]
                example["normalization_scope"] = "calibration_bank_record_model_group"
    return examples, excluded_target_rows


def _fit_ridge(examples: Sequence[Mapping[str, Any]], ridge: float) -> np.ndarray:
    if ridge < 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative")
    if len(examples) < 2:
        raise ValueError("at least two cross-model calibration examples are required")
    design = np.asarray([[1.0, *example["features"]] for example in examples], dtype=float)
    response = np.asarray([example["label"] for example in examples], dtype=float)
    penalty = ridge * np.eye(design.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ response)


def _fit_monotone_affine(raw_predictions: Sequence[float], labels: Sequence[float]) -> dict[str, float | str]:
    if len(raw_predictions) != len(labels) or not raw_predictions:
        raise ValueError("affine calibration requires paired predictions and labels")
    mean_x = sum(raw_predictions) / len(raw_predictions)
    mean_y = sum(labels) / len(labels)
    variance_x = sum((value - mean_x) ** 2 for value in raw_predictions)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(raw_predictions, labels))
    if variance_x > 1e-15 and len(raw_predictions) >= 2:
        slope = max(covariance / variance_x, 0.0)
        intercept = mean_y - slope * mean_x
    else:
        denominator = mean_x if abs(mean_x) > 1e-12 else 1.0
        slope = max(mean_y / denominator, 0.0)
        intercept = 0.0
    residuals = [abs(y - (slope * x + intercept)) for x, y in zip(raw_predictions, labels)]
    return {
        "source": "leave_one_model_out_ridge_then_monotone_affine",
        "slope": float(slope),
        "intercept": float(intercept),
        "residual_radius": float(max(residuals, default=0.0)),
    }


def _predict(coefficients: np.ndarray, features: Sequence[float]) -> float:
    vector = np.asarray([1.0, *features], dtype=float)
    return float(vector @ coefficients)


def build_pre_ranker(
    target_probe: Mapping[str, Any],
    calibration_bank: Mapping[str, Any],
    *,
    target_model_id: str,
    target_probe_path: Path | None = None,
    calibration_bank_path: Path | None = None,
    base_selector: Mapping[str, Any] | None = None,
    base_selector_path: Path | None = None,
    top_k: int = 3,
    ridge: float = 0.01,
    calibration_mode: str = "rank",
    meta_weight: float = 0.2,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if calibration_mode not in CALIBRATION_MODES:
        raise ValueError(f"calibration_mode must be one of {CALIBRATION_MODES}")
    meta_weight = _finite(meta_weight, "meta_weight")
    if not 0.0 <= meta_weight <= 1.0:
        raise ValueError("meta_weight must be in [0, 1]")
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
    if not source_model_ids:
        raise ValueError("no non-target calibration examples remain after leave-one-model-out filtering")

    coefficients = _fit_ridge(examples, ridge)
    raw_train_predictions = [_predict(coefficients, example["features"]) for example in examples]
    labels = [float(example["label"]) for example in examples]
    affine = _fit_monotone_affine(raw_train_predictions, labels)
    slope = float(affine["slope"])
    intercept = float(affine["intercept"])
    radius = float(affine["residual_radius"])

    scores: list[dict[str, Any]] = []
    for block in sorted(target_vectors):
        features = target_vectors[block]
        raw_prediction = _predict(coefficients, features)
        calibrated = slope * raw_prediction + intercept
        scores.append(
            {
                "block": block,
                "raw_ridge_prediction": raw_prediction,
                "calibrated_train_nll_gain": calibrated,
                "upper_confidence_score": calibrated + radius,
                "features": {name: float(value) for name, value in zip(FEATURE_NAMES, features)},
            }
        )

    meta_rank = _rank_by_block(
        {int(row["block"]): float(row["calibrated_train_nll_gain"]) for row in scores}
    )
    base_selector_sha256 = _sha256(base_selector_path) if base_selector_path is not None else None
    missing_base_blocks: list[int] = []
    if base_selector is not None:
        base_source = str(base_selector_path) if base_selector_path is not None else "base_selector"
        base_proxy = _base_proxy_means(base_selector, source=base_source)
        missing_base_blocks = sorted(set(target_vectors) - set(base_proxy))
        if missing_base_blocks:
            raise ValueError(f"base selector missing target blocks: {missing_base_blocks[:8]}")
        base_rank = _rank_by_block({block: base_proxy[block] for block in target_vectors})
        selection_mode = "fused_prior"
    else:
        base_proxy = {}
        base_rank = dict(meta_rank)
        selection_mode = "standalone_meta"

    for row in scores:
        block = int(row["block"])
        row["meta_score_rank"] = meta_rank[block]
        row["base_proxy_mean"] = base_proxy.get(block)
        row["base_proxy_rank"] = base_rank[block]
        row["fused_prior_score"] = (
            (1.0 - meta_weight) * base_rank[block] + meta_weight * meta_rank[block]
        )
    ranked = sorted(
        scores,
        key=lambda row: (
            -float(row["fused_prior_score"]),
            -float(row["base_proxy_rank"]),
            -float(row["meta_score_rank"]),
            int(row["block"]),
        ),
    )
    selected = ranked[: min(top_k, len(ranked))]
    return {
        "method": "RAUBA-meta-calibrated-FS-CBA-pre-ranker-v1",
        "selection_split": "train_cross_model_calibration",
        "selection_mode": selection_mode,
        "target_model_id": target_model_id,
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "target_exact_label_used": False,
        "calibration_mode": calibration_mode,
        "candidate_checkpoint_written": False,
        "cpu_only": True,
        "top_k": int(top_k),
        "ordered_acquisition_queue": [int(row["block"]) for row in selected],
        "scores": ranked,
        "fusion": {
            "enabled": base_selector is not None,
            "meta_weight": meta_weight,
            "base_weight": 1.0 - meta_weight,
            "formula": "(1-meta_weight)*base_proxy_rank + meta_weight*meta_score_rank",
            "base_selector_sha256": base_selector_sha256,
            "base_rank_source": "intervals.proxy_mean" if base_selector is not None else None,
            "missing_base_blocks": missing_base_blocks,
        },
        "feature_definition": {
            "feature_names": list(FEATURE_NAMES),
            "feature_source": "target raw signature probe summary; no target exact labels",
            "calibration_modes": list(CALIBRATION_MODES),
        },
        "training_metadata": {
            "source_model_ids": source_model_ids,
            "leave_one_model_out_target": target_model_id,
            "training_example_count": len(examples),
            "ridge": float(ridge),
            "coefficients": [float(value) for value in coefficients],
            "affine_calibration": affine,
            "utility_unit": "train_nll_gain",
            "calibration_mode": calibration_mode,
            "normalization_scope": (
                "per_model_feature_rank" if calibration_mode == "rank"
                else "per_model_robust_zscore" if calibration_mode == "robust_z"
                else "raw_feature_baseline"
            ),
        },
        "target_label_audit": {
            "policy": "reject_if_target_model_exact_label_present",
            "target_model_id": target_model_id,
            "target_exact_label_rows_seen": 0,
            "target_exact_label_used": False,
            "source_model_ids_used_for_labels": source_model_ids,
        },
        "abstention_audit": {
            "standalone_mode_if_no_base_selector": base_selector is None,
            "fused_prior_enabled": base_selector is not None,
            "abstained_from_target_exact_labels": True,
            "abstained_from_heldout_or_test_metrics": True,
            "base_selector_required_train_only": base_selector is not None,
        },
        "input_receipt": {
            "target_probe": str(target_probe_path) if target_probe_path is not None else None,
            "target_probe_sha256": _sha256(target_probe_path) if target_probe_path is not None else None,
            "calibration_bank": str(calibration_bank_path) if calibration_bank_path is not None else None,
            "calibration_bank_sha256": _sha256(calibration_bank_path) if calibration_bank_path is not None else None,
            "base_selector": str(base_selector_path) if base_selector_path is not None else None,
            "base_selector_sha256": base_selector_sha256,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-probe", type=Path, required=True)
    parser.add_argument("--calibration-bank", type=Path, required=True)
    parser.add_argument("--target-model-id", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--calibration-mode", choices=CALIBRATION_MODES, default="rank")
    parser.add_argument("--base-selector", type=Path, default=None)
    parser.add_argument("--meta-weight", type=float, default=0.2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    target_probe_path = args.target_probe.resolve()
    bank_path = args.calibration_bank.resolve()
    base_selector_path = args.base_selector.resolve() if args.base_selector is not None else None
    result = build_pre_ranker(
        _load_json(target_probe_path),
        _load_json(bank_path),
        target_model_id=args.target_model_id,
        target_probe_path=target_probe_path,
        calibration_bank_path=bank_path,
        base_selector=_load_json(base_selector_path) if base_selector_path is not None else None,
        base_selector_path=base_selector_path,
        top_k=args.top_k,
        ridge=args.ridge,
        calibration_mode=args.calibration_mode,
        meta_weight=args.meta_weight,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "target_model_id": args.target_model_id,
                "ordered_acquisition_queue": result["ordered_acquisition_queue"],
                "training_example_count": result["training_metadata"]["training_example_count"],
                "calibration_mode": result["calibration_mode"],
                "selection_mode": result["selection_mode"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
