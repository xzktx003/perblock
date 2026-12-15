"""DCEP--BIR candidate-free hybrid selector.

The selector combines two *train-only* views of a decoder block.  DCEP
provides a lower-confidence bound for legal packed W3 code events, while BIR
provides a block-output displacement/Fisher Gram surrogate for set-level
interference.  The interaction term is allowed to change the DCEP top-K set
only inside an explicit quality floor; otherwise the selector returns DCEP
itself.  No candidate checkpoint or held-out metric is read here.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validate_train_only(dcep: Mapping[str, Any], bir: Mapping[str, Any]) -> None:
    if dcep.get("input_audit", {}).get("heldout_or_test_read") is not False:
        raise ValueError("DCEP probe is not marked train-only")
    if bir.get("audit", {}).get("heldout_or_test_read") is not False:
        raise ValueError("BIR probe is not marked train-only")
    if bir.get("audit", {}).get("c4_read") is not False:
        raise ValueError("BIR probe indicates C4 was read")
    if bir.get("audit", {}).get("lm_eval_read") is not False:
        raise ValueError("BIR probe indicates lm_eval was read")


def _source_anchor_match(dcep: Mapping[str, Any], bir: Mapping[str, Any]) -> None:
    for key in ("source", "anchor"):
        left = dcep.get(key)
        right = bir.get(key)
        if left is not None and right is not None and Path(str(left)).resolve() != Path(str(right)).resolve():
            raise ValueError(f"DCEP/BIR {key} paths do not match")


def _subset_interaction(
    subset: tuple[int, ...],
    linear: np.ndarray,
    features: np.ndarray,
    curvature_weight: float,
) -> float:
    selected = np.asarray(subset, dtype=np.int64)
    projected = features[:, selected].sum(axis=1)
    return float(
        linear[selected].sum()
        + 0.5 * curvature_weight * np.mean(projected * projected)
    )


def select(
    dcep: Mapping[str, Any],
    bir: Mapping[str, Any],
    *,
    k: int = 6,
    shortlist_multiplier: int = 2,
    interaction_lambda: float = 0.25,
    quality_floor_gap: float = 0.15,
    curvature_weight: float | None = None,
) -> dict[str, Any]:
    """Select a fixed-K set with a DCEP quality floor and BIR interaction.

    ``quality_floor_gap`` is measured in the min--max normalized DCEP LCB
    units summed over K blocks.  The DCEP top-K set is always feasible.  The
    interaction weight is applied to a min--max normalized BIR set objective,
    so its scale cannot silently dominate the discrete event prior.
    """

    _validate_train_only(dcep, bir)
    _source_anchor_match(dcep, bir)
    if k < 1 or shortlist_multiplier < 1:
        raise ValueError("k and shortlist_multiplier must be positive")
    if interaction_lambda < 0 or not math.isfinite(interaction_lambda):
        raise ValueError("interaction_lambda must be finite and non-negative")
    if quality_floor_gap < 0 or not math.isfinite(quality_floor_gap):
        raise ValueError("quality_floor_gap must be finite and non-negative")

    dcep_rows = dcep.get("scores")
    if not isinstance(dcep_rows, list) or not dcep_rows:
        raise ValueError("DCEP probe must contain scores")
    bir_linear = np.asarray(bir.get("linear_mean", []), dtype=np.float64)
    bir_features = np.asarray(bir.get("fisher_features", []), dtype=np.float64)
    if bir_linear.ndim != 1 or bir_features.ndim != 2 or bir_features.shape[1] != bir_linear.size:
        raise ValueError("BIR linear/features shape mismatch")
    if not np.isfinite(bir_linear).all() or not np.isfinite(bir_features).all():
        raise ValueError("BIR linear/features must be finite")
    depth = bir_linear.size
    if depth < k:
        raise ValueError("BIR depth is smaller than k")

    dcep_by_block: dict[int, Mapping[str, Any]] = {}
    for row in dcep_rows:
        block = int(row["block"])
        if block in dcep_by_block:
            raise ValueError(f"duplicate DCEP block {block}")
        if not 0 <= block < depth:
            raise ValueError(f"DCEP block {block} outside BIR depth")
        dcep_by_block[block] = row
    if len(dcep_by_block) < k:
        raise ValueError("DCEP scores contain fewer than k blocks")

    shortlist_size = min(len(dcep_by_block), max(k, shortlist_multiplier * k))
    shortlist = sorted(
        dcep_by_block,
        key=lambda block: (-_finite_float(dcep_by_block[block]["lower_confidence_bound"], name="LCB"), block),
    )[:shortlist_size]
    lcb = np.asarray(
        [_finite_float(dcep_by_block[block]["lower_confidence_bound"], name="LCB") for block in shortlist],
        dtype=np.float64,
    )
    low, high = float(lcb.min()), float(lcb.max())
    scale = max(high - low, np.finfo(np.float64).eps)
    quality_by_block = {
        block: float(max(0.0, (float(dcep_by_block[block]["lower_confidence_bound"]) - low) / scale))
        for block in shortlist
    }
    dcep_topk = tuple(shortlist[:k])
    dcep_quality = float(sum(quality_by_block[block] for block in dcep_topk))

    if curvature_weight is None:
        curvature_weight = _finite_float(bir.get("curvature_weight", 0.5), name="curvature_weight")
    if curvature_weight < 0:
        raise ValueError("curvature_weight must be non-negative")
    index = {block: block for block in shortlist}
    subsets = list(itertools.combinations(shortlist, k))
    interaction_by_subset: dict[tuple[int, ...], float] = {}
    for subset in subsets:
        positions = tuple(index[block] for block in subset)
        interaction_by_subset[subset] = _subset_interaction(
            positions,
            bir_linear,
            bir_features,
            curvature_weight,
        )
    values = np.asarray(list(interaction_by_subset.values()), dtype=np.float64)
    interaction_low, interaction_high = float(values.min()), float(values.max())
    interaction_scale = max(interaction_high - interaction_low, np.finfo(np.float64).eps)
    interaction_norm = {
        subset: float((value - interaction_low) / interaction_scale)
        for subset, value in interaction_by_subset.items()
    }

    feasible: list[tuple[tuple[int, ...], float, float, float]] = []
    floor = dcep_quality - quality_floor_gap
    for subset in subsets:
        quality = float(sum(quality_by_block[block] for block in subset))
        if quality + 1e-12 < floor:
            continue
        objective = -quality + interaction_lambda * interaction_norm[subset]
        feasible.append((subset, objective, quality, interaction_norm[subset]))
    if not feasible:
        raise RuntimeError("quality floor unexpectedly removed the DCEP top-K set")
    chosen = min(feasible, key=lambda row: (row[1], tuple(row[0])))
    selected = list(chosen[0])
    returned_dcep = selected == list(dcep_topk)

    return {
        "method": "DCEP-BIR quality-safe cross-block interaction selection",
        "selected_blocks": selected,
        "dcep_lcb_topk": list(dcep_topk),
        "quality_shortlist": shortlist,
        "quality_by_block": {str(block): quality_by_block[block] for block in shortlist},
        "dcep_quality_sum": dcep_quality,
        "selected_quality_sum": chosen[2],
        "quality_floor_gap": quality_floor_gap,
        "quality_floor": floor,
        "interaction_lambda": interaction_lambda,
        "curvature_weight": curvature_weight,
        "selected_interaction_normalized": chosen[3],
        "interaction_range": [interaction_low, interaction_high],
        "interaction_subset_count": len(subsets),
        "returned_dcep_topk": returned_dcep,
        "interaction_changed_selection": not returned_dcep,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "source": dcep.get("source"),
        "anchor": dcep.get("anchor"),
        "dcep_probe_method": dcep.get("method"),
        "bir_probe_method": bir.get("method"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dcep-probe", type=Path, required=True)
    parser.add_argument("--bir-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--shortlist-multiplier", type=int, default=2)
    parser.add_argument("--interaction-lambda", type=float, default=0.25)
    parser.add_argument("--quality-floor-gap", type=float, default=0.15)
    parser.add_argument("--curvature-weight", type=float)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dcep_path = args.dcep_probe.resolve()
    bir_path = args.bir_probe.resolve()
    dcep = json.loads(dcep_path.read_text(encoding="utf-8"))
    bir = json.loads(bir_path.read_text(encoding="utf-8"))
    result = select(
        dcep,
        bir,
        k=args.k,
        shortlist_multiplier=args.shortlist_multiplier,
        interaction_lambda=args.interaction_lambda,
        quality_floor_gap=args.quality_floor_gap,
        curvature_weight=args.curvature_weight,
    )
    result.update(
        {
            "dcep_probe": str(dcep_path),
            "dcep_probe_sha256": sha256(dcep_path),
            "bir_probe": str(bir_path),
            "bir_probe_sha256": sha256(bir_path),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": result["selected_blocks"], "dcep_lcb_topk": result["dcep_lcb_topk"], "returned_dcep_topk": result["returned_dcep_topk"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
