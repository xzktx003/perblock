"""Freeze a residual-only train-time shortlist for a fair RC2A ablation.

This selector deliberately uses the same compact fold schema, normalization,
candidate budget, and confidence interval as RC2A, but removes the first-order
and curvature terms.  It is a control for testing whether RC2A's quality gain
comes from the residual-curvature combination rather than residual alignment
alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.residual_curvature_acquisition import (  # noqa: E402
    RC2AConfig,
    select_shortlist,
)
from research_propagation.select_rc2a_candidate_blocks import (  # noqa: E402
    _assert_train_only,
    _sha256,
    _load,
    build_fold_rows,
)


def select(probe: dict[str, Any], *, candidate_budget: int, confidence_z: float) -> dict[str, Any]:
    if candidate_budget <= 0:
        raise ValueError("candidate_budget must be positive")
    _assert_train_only(probe)
    rows, scales, depth, fold_count = build_fold_rows(probe)
    residual_rows = [
        {
            **row,
            "first_order_gain": 0.0,
            "curvature_price": 0.0,
        }
        for row in rows
    ]
    selected = select_shortlist(
        residual_rows,
        config=RC2AConfig(
            residual_weight=1.0,
            curvature_weight=0.0,
            uncertainty_weight=1.0,
            confidence_z=confidence_z,
            incumbent_margin=0.0,
            max_candidates=candidate_budget,
        ),
        incumbent_lcb=None,
    )
    blocks = [int(block) for block in selected["shortlist_blocks"]]
    if len(blocks) < candidate_budget:
        raise ValueError("residual-only selector produced fewer blocks than requested")
    return {
        "method": "RAUBA-residual-only-pre-generation-control-v0",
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
            "residual_alignment": "reconstruction_norm * max(cosine, 0)",
            "normalization": "RC2A positive median over train folds and blocks",
            "ablated_terms": "first_order_gain=0 and curvature_price=0",
        },
        "feature_scales": scales,
        "objective_formula": "residual_alignment; shortlist ordered by LCB",
        "rc2a_config": selected["config"],
        "selection": selected,
        "source_probe_sha256": probe.get("source_sha256", {}),
        "interpretation": (
            "Train-only residual-alignment control. It uses the same probe and budget as RC2A; "
            "it is not a quality result or a certified loss bound."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, required=True)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    args = parser.parse_args()
    probe = _load(args.probe)
    payload = select(probe, candidate_budget=args.candidate_budget, confidence_z=args.confidence_z)
    payload["input_probe"] = str(args.probe.resolve())
    payload["input_probe_sha256"] = _sha256(args.probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": payload["selected_blocks"], "ordered_queue": payload["ordered_acquisition_queue"]}))


if __name__ == "__main__":
    main()
