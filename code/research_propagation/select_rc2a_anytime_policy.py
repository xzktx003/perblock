"""Freeze an RC2A-ACE train-only queue for adaptive exact acquisition.

RC2A's conservative LCB can collapse to a large zero-score tie when a model's
propagation signature is sparse.  RC2A-ACE (Adaptive Confidence--Exploration)
keeps a short exploitation prefix ordered by the RC2A LCB, then reserves the
remaining exact budget for blocks with large residual alignment plus fold
uncertainty.  The exact runner may stop after the prefix once a strict positive
train-fold candidate is observed; otherwise it consumes the deterministic
reserve prefix.  No quality, held-out, or candidate-checkpoint field is read
when this policy is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.residual_curvature_acquisition import (  # noqa: E402
    RC2AConfig,
    aggregate_block_scores,
)
from research_propagation.select_rc2a_candidate_blocks import (  # noqa: E402
    _assert_train_only,
    _load,
    _sha256,
    build_fold_rows,
)


RESERVE_UNCERTAINTY_WEIGHT = 0.5


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _queue(rows: list[dict[str, Any]], *, soft_budget: int, hard_budget: int) -> tuple[list[int], list[int], list[int]]:
    if not rows:
        raise ValueError("RC2A-ACE requires at least one block")
    depth = len(rows)
    if soft_budget <= 0 or hard_budget < soft_budget or hard_budget > depth:
        raise ValueError("require depth >= hard_budget >= soft_budget > 0")

    exploitation = sorted(
        rows,
        key=lambda row: (
            -_finite(row["score_lcb"], "score_lcb"),
            -_finite(row["score_mean"], "score_mean"),
            int(row["block"]),
        ),
    )
    reserve = sorted(
        rows,
        key=lambda row: (
            -(
                _finite(row["residual_alignment_mean"], "residual_alignment_mean")
                + RESERVE_UNCERTAINTY_WEIGHT
                * _finite(row["score_standard_error"], "score_standard_error")
            ),
            -_finite(row["score_ucb"], "score_ucb"),
            int(row["block"]),
        ),
    )
    initial = [int(row["block"]) for row in exploitation[:soft_budget]]
    queue = list(initial)
    for row in reserve:
        block = int(row["block"])
        if block not in queue:
            queue.append(block)
        if len(queue) >= hard_budget:
            break
    if len(queue) < hard_budget:
        for row in exploitation:
            block = int(row["block"])
            if block not in queue:
                queue.append(block)
            if len(queue) >= hard_budget:
                break
    if len(queue) != hard_budget or len(set(queue)) != hard_budget:
        raise ValueError("failed to construct a unique adaptive queue")
    return queue, initial, [block for block in queue if block not in initial]


def select(
    probe: dict[str, Any],
    *,
    soft_budget: int,
    hard_budget: int,
    confidence_z: float,
    residual_weight: float = 1.0,
    curvature_weight: float = 2.0,
) -> dict[str, Any]:
    if not math.isfinite(float(confidence_z)) or confidence_z < 0.0:
        raise ValueError("confidence_z must be finite and non-negative")
    if not math.isfinite(float(residual_weight)) or residual_weight < 0.0:
        raise ValueError("residual_weight must be finite and non-negative")
    if not math.isfinite(float(curvature_weight)) or curvature_weight < 0.0:
        raise ValueError("curvature_weight must be finite and non-negative")
    _assert_train_only(probe)
    fold_rows, scales, depth, fold_count = build_fold_rows(probe)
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
    queue, initial, reserve = _queue(
        aggregate,
        soft_budget=soft_budget,
        hard_budget=hard_budget,
    )
    intervals = {
        str(int(row["block"])): {
            "proxy_mean": _finite(row["score_mean"], "score_mean"),
            "proxy_lcb": _finite(row["score_lcb"], "score_lcb"),
            "proxy_ucb": _finite(row["score_ucb"], "score_ucb"),
            "reserve_score": _finite(row["residual_alignment_mean"], "residual_alignment_mean")
            + RESERVE_UNCERTAINTY_WEIGHT
            * _finite(row["score_standard_error"], "score_standard_error"),
        }
        for row in aggregate
    }
    payload = {
        "method": "RAUBA-RC2A-ACE-pre-generation-screen-v1",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "depth": depth,
        "fold_count": fold_count,
        "soft_max_generate": soft_budget,
        "hard_max_generate": hard_budget,
        "ordered_acquisition_queue": queue,
        "initial_exploitation_blocks": initial,
        "reserved_exploration_blocks": reserve,
        "intervals": intervals,
        "adaptive_stop": {
            "rule": "after soft prefix, stop when any observed exact train-fold mean-minus-one-SE gain is strictly positive",
            "confidence_z": 1.0,
            "quality_metrics_used": False,
            "heldout_or_test_used": False,
        },
        "feature_definition": {
            "exploitation": "RC2A score = first_order_gain + residual_weight*residual_alignment - curvature_weight*curvature_price",
            "exploration": "residual_alignment_mean + 0.5 * score_standard_error",
            "normalization": "positive median over train folds and blocks",
        },
        "feature_scales": scales,
        "rc2a_config": {
            "residual_weight": residual_weight,
            "curvature_weight": curvature_weight,
            "confidence_z": confidence_z,
        },
        "reserve_uncertainty_weight": RESERVE_UNCERTAINTY_WEIGHT,
        "all_blocks": aggregate,
        "interpretation": (
            "Train-only adaptive acquisition policy. The exploitation prefix is frozen before exact work; "
            "the deterministic reserve is consumed only when the train-fold positive gate is not reached. "
            "This is not a held-out quality certificate."
        ),
        "source_probe_sha256": probe.get("source_sha256", {}),
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-budget", type=int, default=2)
    parser.add_argument("--hard-budget", type=int, default=3)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--residual-weight", type=float, default=1.0)
    parser.add_argument("--curvature-weight", type=float, default=2.0)
    args = parser.parse_args()
    probe = _load(args.probe)
    payload = select(
        probe,
        soft_budget=args.soft_budget,
        hard_budget=args.hard_budget,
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
    print(
        json.dumps(
            {
                "ordered_acquisition_queue": payload["ordered_acquisition_queue"],
                "initial_exploitation_blocks": payload["initial_exploitation_blocks"],
                "reserved_exploration_blocks": payload["reserved_exploration_blocks"],
            }
        )
    )


if __name__ == "__main__":
    main()
