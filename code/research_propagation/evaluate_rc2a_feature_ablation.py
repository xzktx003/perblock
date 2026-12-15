"""Train-only retrospective ablation of RC2A score components.

The script freezes every shortlist before reading the existing train-fold TCAP
labels.  It is therefore a ranking/coverage diagnostic, not a quality test.
The four variants isolate the proposed score components:

* residual-only: ``a``
* first+residual: ``g + a``
* residual+curvature: ``a - 3c``
* full RC2A: ``g + a - 3c``

All features are normalized once with positive train-fold medians and all
variants use the same candidate budget and confidence rule.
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

from research_propagation.evaluate_rc2a_replay import (  # noqa: E402
    _assert_train_only,
    _build_features,
    _label_summary,
    _load,
    _record_map,
    _sha256,
)
from research_propagation.residual_curvature_acquisition import (  # noqa: E402
    RC2AConfig,
    select_shortlist,
)


def _rank_summary(labels: dict[int, float], selected: list[int], budget: int) -> dict[str, Any]:
    blocks = list(labels)
    positive = {block for block, value in labels.items() if value > 0.0}
    oracle = sorted(blocks, key=lambda block: (-labels[block], block))[:budget]
    selected = selected[:budget]
    gain = float(sum(labels[block] for block in selected))
    oracle_gain = float(sum(labels[block] for block in oracle))
    return {
        "selected_blocks": selected,
        "positive_block_count": len(positive),
        "positive_block_recall": (len(set(selected) & positive) / len(positive)) if positive else None,
        "selected_gain_sum": gain,
        "oracle_top_budget_gain_sum": oracle_gain,
        "oracle_gain_fraction": gain / oracle_gain if oracle_gain > 0 else None,
        "best_positive_retained": any(labels[block] > 0 for block in selected),
        "candidate_reduction_ratio_vs_all_blocks": 1.0 - len(selected) / len(blocks),
    }


def _zero(rows: list[dict[str, Any]], *fields: str) -> list[dict[str, Any]]:
    copied = [dict(row) for row in rows]
    for row in copied:
        for field in fields:
            row[field] = 0.0
    return copied


def _select(rows: list[dict[str, Any]], variant: str, budget: int) -> dict[str, Any]:
    if variant == "residual_only":
        variant_rows = _zero(rows, "first_order_gain", "curvature_price")
        config = RC2AConfig(residual_weight=1.0, curvature_weight=0.0, confidence_z=1.0, max_candidates=budget)
    elif variant == "first_plus_residual":
        variant_rows = _zero(rows, "curvature_price")
        config = RC2AConfig(residual_weight=1.0, curvature_weight=0.0, confidence_z=1.0, max_candidates=budget)
    elif variant == "residual_plus_curvature":
        variant_rows = _zero(rows, "first_order_gain")
        config = RC2AConfig(residual_weight=1.0, curvature_weight=3.0, confidence_z=1.0, max_candidates=budget)
    elif variant == "full_rc2a":
        variant_rows = rows
        config = RC2AConfig(residual_weight=1.0, curvature_weight=3.0, confidence_z=1.0, max_candidates=budget)
    else:
        raise ValueError(f"unknown variant: {variant}")
    selected = select_shortlist(variant_rows, config=config, incumbent_lcb=None)
    return {
        "variant": variant,
        "score_formula": {
            "residual_weight": config.residual_weight,
            "curvature_weight": config.curvature_weight,
            "first_order_enabled": variant in {"first_plus_residual", "full_rc2a"},
        },
        "selected_blocks": [int(block) for block in selected["shortlist_blocks"]],
        "selection": selected,
    }


def run(label_probe: Path, signature_probe: Path, output: Path, budget: int) -> dict[str, Any]:
    label_payload = _load(label_probe)
    signature_payload = _load(signature_probe)
    _assert_train_only(label_payload, "label probe")
    _assert_train_only(signature_payload, "signature probe")
    label_records = _record_map(label_payload, label="label probe")
    signature_records = _record_map(signature_payload, label="signature probe")
    if set(label_records) != set(signature_records):
        raise ValueError("label/signature fold coordinates do not match")
    depth = max(block for _, block in label_records) + 1
    labels = _label_summary(label_payload, depth)
    rows, scales = _build_features(signature_payload, label_records, depth)
    variants: list[dict[str, Any]] = []
    for name in ("residual_only", "first_plus_residual", "residual_plus_curvature", "full_rc2a"):
        selected = _select(rows, name, budget)
        selected.update(_rank_summary(labels, selected["selected_blocks"], budget))
        variants.append(selected)
    report = {
        "method": "RC2A-retrospective-feature-ablation",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "label_probe": str(label_probe),
        "signature_probe": str(signature_probe),
        "input_hashes": {"label_probe": _sha256(label_probe), "signature_probe": _sha256(signature_probe)},
        "depth": depth,
        "fold_count": len(signature_payload["records"]),
        "candidate_budget": budget,
        "feature_scales": scales,
        "feature_definition": {
            "first_order_gain": "aligned_descent",
            "residual_alignment": "reconstruction_norm * max(cosine, 0)",
            "curvature_price": "reconstruction_norm^2 * gradient_squared_norm",
            "normalization": "positive median over train signature folds and blocks",
        },
        "variants": variants,
        "interpretation": (
            "Retrospective train-fold coverage only. Each shortlist is frozen before labels are read; "
            "the result does not establish held-out quality, SOTA, or prospective cost savings."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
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
    print(json.dumps({"variants": [{k: v[k] for k in ("variant", "selected_blocks", "selected_gain_sum", "oracle_gain_fraction")} for v in report["variants"]]}, sort_keys=True))


if __name__ == "__main__":
    main()
