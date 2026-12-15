from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_rc2a_candidate_blocks import build_fold_rows, select  # noqa: E402


def _probe() -> dict:
    records = []
    for fold in range(2):
        blocks = []
        for block, (descent, displacement, cosine, gradient) in enumerate(
            [
                (0.10 + 0.01 * fold, 0.2, 0.8, 1.0),
                (0.80, 0.2, 0.1, 20.0),
                (0.30, 0.8, 0.9, 0.5),
                (0.25, 0.5, 0.7, 0.2),
            ]
        ):
            blocks.append(
                {
                    "block": block,
                    "aligned_descent": descent,
                    "reconstruction_norm": displacement,
                    "cosine": cosine,
                    "gradient_squared_norm": gradient,
                }
            )
        records.append({"segment": fold, "blocks": blocks})
    return {
        "dataset": "wikitext-2-raw-v1:train",
        "validation_or_test_input": None,
        "records": records,
        "summary": [{"block": block} for block in range(4)],
    }


def test_build_fold_rows_has_train_only_schema_and_finite_values() -> None:
    rows, scales, depth, folds = build_fold_rows(_probe())
    assert depth == 4
    assert folds == 2
    assert len(rows) == 8
    assert set(rows[0]) == {
        "block",
        "fold",
        "first_order_gain",
        "residual_alignment",
        "curvature_price",
        "uncertainty",
    }
    assert all(value > 0.0 for value in scales.values())


def test_select_freezes_budget_and_rejects_heldout_probe() -> None:
    payload = select(_probe(), candidate_budget=2, confidence_z=1.0)
    assert payload["method"] == "RAUBA-RC2A-pre-generation-screen-v0"
    assert len(payload["selected_blocks"]) == 2
    assert len(payload["ordered_acquisition_queue"]) == 2
    assert payload["selection_split"] == "train"
    assert payload["heldout_or_test_read"] is False
    assert payload["candidate_checkpoint_written"] is False
    json.dumps(payload, sort_keys=True)

    heldout = _probe()
    heldout["validation_or_test_input"] = "validation"
    with pytest.raises(ValueError, match="held-out/test"):
        select(heldout, candidate_budget=2, confidence_z=1.0)


def test_select_requires_enough_blocks_for_requested_budget() -> None:
    with pytest.raises(ValueError, match="candidate_budget"):
        select(_probe(), candidate_budget=0, confidence_z=1.0)


def test_select_accepts_explicit_train_only_component_weights() -> None:
    payload = select(
        _probe(),
        candidate_budget=2,
        confidence_z=1.0,
        residual_weight=1.0,
        curvature_weight=2.0,
    )
    assert payload["rc2a_config"]["residual_weight"] == 1.0
    assert payload["rc2a_config"]["curvature_weight"] == 2.0
    with pytest.raises(ValueError, match="curvature_weight"):
        select(_probe(), candidate_budget=2, confidence_z=1.0, curvature_weight=-1.0)


def test_compact_lcg_summary_is_a_valid_train_only_source() -> None:
    source = _probe()
    compact = {
        "dataset": source["dataset"],
        "validation_or_test_input": None,
        "summary": [],
    }
    for block_summary in source["summary"]:
        block = int(block_summary["block"])
        compact["summary"].append(
            {
                "block": block,
                "rc2a_folds": [
                    {
                        "fold": fold,
                        "aligned_descent": source["records"][fold]["blocks"][block]["aligned_descent"],
                        "reconstruction_norm": source["records"][fold]["blocks"][block]["reconstruction_norm"],
                        "cosine": source["records"][fold]["blocks"][block]["cosine"],
                        "gradient_squared_norm": source["records"][fold]["blocks"][block]["gradient_squared_norm"],
                    }
                    for fold in range(2)
                ],
            }
        )
    rows, _scales, depth, folds = build_fold_rows(compact)
    assert depth == 4
    assert folds == 2
    assert len(rows) == 8
