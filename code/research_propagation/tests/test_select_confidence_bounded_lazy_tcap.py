from __future__ import annotations

from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_confidence_bounded_lazy_tcap import select  # noqa: E402


def _probe() -> dict:
    rows = []
    for block, (score, se) in enumerate(
        [(0.9, 0.01), (0.2, 0.20), (0.8, 0.03), (0.1, 0.02), (0.7, 0.05), (0.4, 0.01)]
    ):
        rows.append(
            {
                "block": block,
                "score": score,
                "standard_error": se,
                "lower_confidence_bound": score - 1.96 * se,
                "upper_confidence_bound": score + 1.96 * se,
            }
        )
    return {
        "scores": rows,
        "block_linear_displacement_gain": [0.1, 0.9, 0.2, 0.3, 0.4, 0.5],
        "input_audit": {"heldout_or_test_read": False, "selection_split": "train"},
        "audit": {"heldout_or_test_read": False, "candidate_checkpoint_written": 0},
        "cost": {"heldout_reads": 0, "candidate_checkpoint_written": 0},
    }


def test_shortlist_is_bounded_and_deterministic() -> None:
    result = select(_probe(), exact_k=2, expansion=2, depth_strata=2)
    assert len(result["selected_blocks"]) == 4
    assert len(set(result["selected_blocks"])) == 4
    assert result["selected_blocks"] == select(_probe(), exact_k=2, expansion=2, depth_strata=2)["selected_blocks"]
    assert result["candidate_exists_at_freeze"] is False
    assert result["heldout_or_test_read"] is False


def test_recomputed_interval_is_used() -> None:
    probe = _probe()
    probe["scores"][0]["upper_confidence_bound"] = -999.0
    result = select(probe, exact_k=1, expansion=1, depth_strata=1)
    assert result["intervals"]["0"]["ucb"] == pytest.approx(0.9 + 1.96 * 0.01)


def test_post_selection_fields_are_rejected() -> None:
    probe = _probe()
    probe["historical_positive_recall_posthoc"] = {"recall": 1.0}
    with pytest.raises(ValueError, match="forbidden post-selection"):
        select(probe)


def test_missing_context_response_is_rejected() -> None:
    probe = _probe()
    del probe["block_linear_displacement_gain"]
    with pytest.raises(ValueError, match="block_linear_displacement_gain"):
        select(probe)
