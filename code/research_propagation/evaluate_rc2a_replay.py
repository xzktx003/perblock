"""Retrospective, train-only replay for RC2A candidate-acquisition screening.

This script deliberately does *not* run a quality evaluator or generate a
candidate checkpoint.  It joins an existing train-fold TCAP label probe with
an independent train-only propagated-signature probe, constructs the
residual/curvature signatures, freezes an RC2A shortlist, and then reports
coverage against the already-recorded labels.  The labels are used only after
the shortlist is frozen, so the output is a replay gate rather than a claim of
prospective generalisation.

The replay feature map is the low-rank diagonal-Fisher approximation used by
the method note:

    first_order_gain  = aligned_descent
    residual_alignment = ||delta h|| * max(cosine, 0)
    curvature_price   = ||delta h||^2 * ||g||^2

Each signature is scaled by the positive median on the train probe only.  The
fixed ``residual_weight=1`` and ``curvature_weight=3`` policy is intentionally
kept in the manifest; it is not tuned from held-out quality metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.residual_curvature_acquisition import (  # noqa: E402
    RC2AConfig,
    select_shortlist,
)


def _load(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_train_only(payload: dict[str, Any], label: str) -> None:
    for key in ("validation_or_test_input", "quality_metrics", "heldout_metrics"):
        if payload.get(key) not in (None, {}, [], False):
            raise ValueError(f"{label} contains forbidden held-out field: {key}")
    audit = payload.get("audit")
    if isinstance(audit, dict) and audit.get("heldout_or_test_read"):
        raise ValueError(f"{label} reports a held-out/test read")
    dataset = str(payload.get("dataset", "")).lower()
    if "validation" in dataset or "test" in dataset:
        raise ValueError(f"{label} dataset is not train-only: {dataset}")


def _record_map(payload: dict[str, Any], *, label: str) -> dict[tuple[int, int], dict[str, Any]]:
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label} has no fold records")
    result: dict[tuple[int, int], dict[str, Any]] = {}
    for record in records:
        if "segment" not in record or not isinstance(record.get("blocks"), list):
            raise ValueError(f"{label} record is missing segment/blocks")
        segment = int(record["segment"])
        for row in record["blocks"]:
            block = int(row["block"])
            key = (segment, block)
            if key in result:
                raise ValueError(f"duplicate fold row in {label}: {key}")
            result[key] = row
    return result


def _positive_median(values: np.ndarray) -> float:
    finite = np.abs(values[np.isfinite(values)])
    positive = finite[finite > 1e-15]
    if positive.size == 0:
        return 1.0
    return float(np.median(positive))


def _build_features(signature: dict[str, Any], labels: dict[tuple[int, int], dict[str, Any]], depth: int) -> tuple[list[dict[str, Any]], dict[str, float]]:
    records = signature["records"]
    segments = [int(record["segment"]) for record in records]
    raw = np.zeros((len(segments), depth, 3), dtype=np.float64)
    for si, segment in enumerate(segments):
        for block in range(depth):
            row = signature_row = _record_map(signature, label="signature")[(segment, block)]
            displacement = max(float(signature_row.get("reconstruction_norm", 0.0)), 0.0)
            cosine = max(float(signature_row.get("cosine", 0.0)), 0.0)
            gradient_squared_norm = max(float(signature_row.get("gradient_squared_norm", 0.0)), 0.0)
            first_order = float(signature_row.get("aligned_descent", 0.0))
            raw[si, block, 0] = first_order
            raw[si, block, 1] = displacement * cosine
            raw[si, block, 2] = displacement * displacement * gradient_squared_norm
            if not np.isfinite(raw[si, block]).all():
                raise ValueError(f"non-finite signature at segment={segment}, block={block}")

    scales = np.asarray([_positive_median(raw[:, :, index]) for index in range(3)], dtype=np.float64)
    normalized = raw / scales[None, None, :]
    rows: list[dict[str, Any]] = []
    for si, segment in enumerate(segments):
        for block in range(depth):
            exact = labels.get((segment, block))
            if exact is None:
                raise ValueError(f"missing exact train label for segment={segment}, block={block}")
            rows.append(
                {
                    "block": block,
                    "fold": si,
                    "first_order_gain": float(normalized[si, block, 0]),
                    "residual_alignment": float(normalized[si, block, 1]),
                    "curvature_price": float(normalized[si, block, 2]),
                    "uncertainty": 0.0,
                    "label_nll_gain": float(exact["nll_gain"]),
                }
            )
    return rows, {
        "first_order_gain": float(scales[0]),
        "residual_alignment": float(scales[1]),
        "curvature_price": float(scales[2]),
    }


def _label_summary(label_payload: dict[str, Any], depth: int) -> dict[int, float]:
    result: dict[int, float] = {}
    for row in label_payload.get("summary", []):
        block = int(row["block"])
        value = float(row["mean_nll_gain"])
        if not math.isfinite(value):
            raise ValueError(f"non-finite exact label for block {block}")
        result[block] = value
    if set(result) != set(range(depth)):
        raise ValueError("exact label summary does not cover every block")
    return result


def _ranked_blocks(summary: dict[int, float], blocks: list[int]) -> list[int]:
    return sorted(blocks, key=lambda block: (-summary[block], block))


def _evaluate(name: str, blocks: list[int], selected: list[int], labels: dict[int, float], candidate_budget: int) -> dict[str, Any]:
    selected = selected[:candidate_budget]
    positive = {block for block, value in labels.items() if value > 0.0}
    oracle = _ranked_blocks(labels, blocks)[:candidate_budget]
    selected_gain = float(sum(labels[block] for block in selected))
    oracle_gain = float(sum(labels[block] for block in oracle))
    best_positive = max((labels[block] for block in positive), default=0.0)
    selected_best = max((labels[block] for block in selected), default=0.0)
    return {
        "name": name,
        "selected_blocks": selected,
        "candidate_budget": candidate_budget,
        "positive_block_count": len(positive),
        "positive_block_recall": (len(set(selected) & positive) / len(positive)) if positive else None,
        "selected_gain_sum": selected_gain,
        "oracle_top_budget_gain_sum": oracle_gain,
        "oracle_gain_fraction": (selected_gain / oracle_gain) if oracle_gain > 0 else None,
        "best_positive_gain": best_positive,
        "selected_best_gain": selected_best,
        "best_positive_retained": selected_best >= best_positive if positive else True,
        "candidate_reduction_ratio_vs_all_blocks": 1.0 - (len(selected) / len(blocks)),
    }


def run(label_path: Path, signature_path: Path, output_path: Path, candidate_budget: int) -> dict[str, Any]:
    label_payload = _load(label_path)
    signature_payload = _load(signature_path)
    _assert_train_only(label_payload, "label probe")
    _assert_train_only(signature_payload, "signature probe")
    label_records = _record_map(label_payload, label="label probe")
    signature_records = _record_map(signature_payload, label="signature probe")
    if set(label_records) != set(signature_records):
        raise ValueError("label/signature fold coordinates do not match")
    depth = max(block for _, block in label_records) + 1
    labels = _label_summary(label_payload, depth)
    rows, scales = _build_features(signature_payload, label_records, depth)
    rc2a = select_shortlist(
        rows,
        config=RC2AConfig(
            residual_weight=1.0,
            curvature_weight=3.0,
            uncertainty_weight=1.0,
            confidence_z=1.0,
            incumbent_margin=0.0,
            max_candidates=candidate_budget,
        ),
        incumbent_lcb=None,
    )
    rc2a_blocks = [int(block) for block in rc2a["shortlist_blocks"]]
    v6_rows = {int(row["block"]): float(row["acquisition_score"]) for row in signature_payload.get("summary", [])}
    if set(v6_rows) != set(range(depth)):
        raise ValueError("signature summary does not cover every block")
    v6_blocks = sorted(v6_rows, key=lambda block: (-v6_rows[block], block))[:candidate_budget]
    residual_rows = {int(row["block"]): float(row["residual_alignment_mean"]) for row in rc2a["all_blocks"]}
    residual_blocks = sorted(residual_rows, key=lambda block: (-residual_rows[block], block))[:candidate_budget]
    blocks = list(range(depth))
    report = {
        "method": "RC2A-retrospective-train-only-replay",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "quality_metrics_read": False,
        "label_probe": str(label_path),
        "signature_probe": str(signature_path),
        "input_hashes": {"label_probe": _sha256(label_path), "signature_probe": _sha256(signature_path)},
        "depth": depth,
        "fold_count": len(signature_payload["records"]),
        "candidate_budget": candidate_budget,
        "feature_definition": {
            "first_order_gain": "aligned_descent",
            "residual_alignment": "reconstruction_norm * max(cosine, 0)",
            "curvature_price": "reconstruction_norm^2 * gradient_squared_norm",
            "normalization": "positive median over train signature folds and blocks",
        },
        "rc2a_policy": rc2a["config"],
        "feature_scales": scales,
        "selection_freeze": {
            "frozen_before_label_evaluation": True,
            "shortlist_blocks": rc2a_blocks,
            "ordered_by": "score_lcb desc, score_mean desc, block asc",
        },
        "comparisons": [
            _evaluate("rc2a", blocks, rc2a_blocks, labels, candidate_budget),
            _evaluate("v6_acquisition_same_budget", blocks, v6_blocks, labels, candidate_budget),
            _evaluate("residual_alignment_only_same_budget", blocks, residual_blocks, labels, candidate_budget),
        ],
        "rc2a_selection": rc2a,
        "interpretation": (
            "Retrospective train-fold coverage only. Exact labels are reported after the shortlist was frozen; "
            "this does not establish held-out quality, SOTA, or prospective cost savings."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-probe", type=Path, required=True)
    parser.add_argument("--signature-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, required=True)
    args = parser.parse_args()
    if args.candidate_budget <= 0:
        raise ValueError("candidate budget must be positive")
    report = run(args.label_probe, args.signature_probe, args.output, args.candidate_budget)
    print(json.dumps({"shortlist": report["selection_freeze"]["shortlist_blocks"], "comparisons": report["comparisons"]}, sort_keys=True))


if __name__ == "__main__":
    main()
