"""Freeze an RC2A pre-generation shortlist from a train-only signature probe.

The input is an existing propagated-signature probe (for example the V6
train-only probe).  No exact candidate, quality metric, or held-out split is
read.  RC2A converts each fold into a first-order, residual-alignment, and
diagonal-curvature signature, then freezes at most ``candidate-budget`` blocks
before the TCAP runner is allowed to construct any candidate.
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
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("probe must be a JSON object")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_train_only(probe: dict[str, Any]) -> None:
    if probe.get("validation_or_test_input") not in (None, {}, [], False):
        raise ValueError("RC2A selection cannot read held-out/test input")
    if probe.get("quality_metrics") not in (None, {}, [], False):
        raise ValueError("RC2A selection cannot read quality metrics")
    audit = probe.get("audit")
    if isinstance(audit, dict) and audit.get("heldout_or_test_read"):
        raise ValueError("RC2A probe reports a held-out/test read")
    dataset = str(probe.get("dataset", "")).lower()
    if "validation" in dataset or "test" in dataset:
        raise ValueError("RC2A requires a train-only dataset")


def _record_map(probe: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    records = probe.get("records")
    result: dict[tuple[int, int], dict[str, Any]] = {}
    if isinstance(records, list) and records:
        for record in records:
            segment = int(record["segment"])
            for row in record.get("blocks", []):
                block = int(row["block"])
                key = (segment, block)
                if key in result:
                    raise ValueError(f"duplicate fold row: {key}")
                result[key] = row
        return result

    # The LCG probe is intentionally allowed to emit only compact summaries.
    # These summaries retain exactly the train-only fields needed by RC2A and
    # avoid serializing model activations or quantizer tensors.
    summary = probe.get("summary")
    if isinstance(summary, list) and summary:
        for block_summary in summary:
            block = int(block_summary["block"])
            folds = block_summary.get("rc2a_folds")
            if not isinstance(folds, list) or not folds:
                continue
            for fold, row in enumerate(folds):
                key = (fold, block)
                if key in result:
                    raise ValueError(f"duplicate compact fold row: {key}")
                result[key] = row
        if result:
            return result
    raise ValueError("RC2A requires fold-level records or compact rc2a_folds summaries")


def _fold_ids(probe: dict[str, Any], row_map: dict[tuple[int, int], dict[str, Any]]) -> list[int]:
    records = probe.get("records")
    if isinstance(records, list) and records:
        return [int(record["segment"]) for record in records]
    return sorted({fold for fold, _block in row_map})


def _positive_median(values: np.ndarray) -> float:
    finite = np.abs(values[np.isfinite(values)])
    positive = finite[finite > 1e-15]
    return float(np.median(positive)) if positive.size else 1.0


def build_fold_rows(probe: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, float], int, int]:
    """Build the auditable RC2A schema from current-anchor train signatures."""

    row_map = _record_map(probe)
    summary = probe.get("summary") or []
    depth = len(summary) if summary else max(block for _, block in row_map) + 1
    segments = _fold_ids(probe, row_map)
    raw = np.zeros((len(segments), depth, 3), dtype=np.float64)
    for si, segment in enumerate(segments):
        for block in range(depth):
            row = row_map[(segment, block)]
            displacement = max(float(row.get("reconstruction_norm", 0.0)), 0.0)
            cosine = max(float(row.get("cosine", 0.0)), 0.0)
            gradient_squared_norm = max(float(row.get("gradient_squared_norm", 0.0)), 0.0)
            raw[si, block, 0] = float(row.get("aligned_descent", 0.0))
            raw[si, block, 1] = displacement * cosine
            raw[si, block, 2] = displacement * displacement * gradient_squared_norm
    scales = np.asarray([_positive_median(raw[:, :, index]) for index in range(3)])
    normalized = raw / scales[None, None, :]
    rows: list[dict[str, Any]] = []
    for si, segment in enumerate(segments):
        for block in range(depth):
            values = normalized[si, block]
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite RC2A row at segment={segment}, block={block}")
            rows.append(
                {
                    "block": block,
                    "fold": si,
                    "first_order_gain": float(values[0]),
                    "residual_alignment": float(values[1]),
                    "curvature_price": float(values[2]),
                    "uncertainty": 0.0,
                }
            )
    return rows, {
        "first_order_gain": float(scales[0]),
        "residual_alignment": float(scales[1]),
        "curvature_price": float(scales[2]),
    }, depth, len(segments)


def select(
    probe: dict[str, Any],
    *,
    candidate_budget: int,
    confidence_z: float,
    residual_weight: float = 1.0,
    curvature_weight: float = 3.0,
) -> dict[str, Any]:
    if candidate_budget <= 0:
        raise ValueError("candidate_budget must be positive")
    if not math.isfinite(residual_weight) or residual_weight < 0.0:
        raise ValueError("residual_weight must be finite and non-negative")
    if not math.isfinite(curvature_weight) or curvature_weight < 0.0:
        raise ValueError("curvature_weight must be finite and non-negative")
    _assert_train_only(probe)
    rows, scales, depth, fold_count = build_fold_rows(probe)
    selected = select_shortlist(
        rows,
        config=RC2AConfig(
            residual_weight=residual_weight,
            curvature_weight=curvature_weight,
            uncertainty_weight=1.0,
            confidence_z=confidence_z,
            incumbent_margin=0.0,
            max_candidates=candidate_budget,
        ),
        incumbent_lcb=None,
    )
    blocks = [int(block) for block in selected["shortlist_blocks"]]
    if len(blocks) < candidate_budget:
        raise ValueError("RC2A produced fewer blocks than the requested candidate budget")
    payload = {
        "method": "RAUBA-RC2A-pre-generation-screen-v0",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "candidate_budget": candidate_budget,
        "depth": depth,
        "fold_count": fold_count,
        "selected_blocks": sorted(blocks),
        "ordered_acquisition_queue": blocks,
        "feature_definition": {
            "first_order_gain": "aligned_descent",
            "residual_alignment": "reconstruction_norm * max(cosine, 0)",
            "curvature_price": "reconstruction_norm^2 * gradient_squared_norm",
            "normalization": "positive median over train folds and blocks",
        },
        "feature_scales": scales,
        "objective_formula": selected["formula"],
        "rc2a_config": selected["config"],
        "selection": selected,
        "source_probe_sha256": probe.get("source_sha256", {}),
        "interpretation": (
            "Train-only screening heuristic. It freezes a shortlist before exact candidate generation; "
            "it is not a certified global loss bound or a held-out quality result."
        ),
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, required=True)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--residual-weight", type=float, default=1.0)
    parser.add_argument("--curvature-weight", type=float, default=3.0)
    args = parser.parse_args()
    probe = _load(args.probe)
    payload = select(
        probe,
        candidate_budget=args.candidate_budget,
        confidence_z=args.confidence_z,
        residual_weight=args.residual_weight,
        curvature_weight=args.curvature_weight,
    )
    payload["input_probe"] = str(args.probe.resolve())
    payload["input_probe_sha256"] = _sha256(args.probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": payload["selected_blocks"], "ordered_queue": payload["ordered_acquisition_queue"]}))


if __name__ == "__main__":
    main()
