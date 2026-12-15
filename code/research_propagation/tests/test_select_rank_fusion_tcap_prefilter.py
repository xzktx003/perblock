from __future__ import annotations

import pytest

from research_propagation.select_rank_fusion_tcap_prefilter import select


def _probe() -> dict:
    return {
        "source": "/source",
        "anchor": "/anchor",
        "block_linear_displacement_gain": [10.0, 1.0, 9.0, 2.0, 8.0],
        "residual_norm": [1.0, 9.0, 2.0, 8.0, 3.0],
        "input_audit": {"heldout_or_test_read": False},
        "audit": {
            "heldout_or_test_read": False,
            "candidate_checkpoint_written": False,
            "candidate_blocks_materialized": False,
        },
        "cost": {
            "heldout_reads": 0,
            "candidate_checkpoint_written": 0,
            "candidate_checkpoints_written": 0,
            "full_code_tensors_materialized": 0,
        },
    }


def test_geometric_rank_fusion_is_scale_free_and_deterministic() -> None:
    result = select(_probe(), shortlist_size=3)
    assert result["selected_blocks"] == [4, 2, 3]
    assert result["rank_views"] == ["abs(block_linear_displacement_gain)", "abs(residual_norm)"]
    assert result["quality_metrics_read"] is False
    assert result["proxy_is_not_deployment_decision"] is True


def test_rejects_posthoc_historical_field() -> None:
    probe = _probe()
    probe["historical_positive_recall_posthoc"] = {"accepted": [28]}
    with pytest.raises(ValueError, match="forbidden post-selection"):
        select(probe, shortlist_size=2)


def test_allows_empty_legacy_historical_provenance_only() -> None:
    probe = _probe()
    probe["historical_positive_recall_posthoc"] = {
        "historical_positive_blocks": [],
        "dcep_lite": {"topk": [1, 0], "hits": [], "recall": None},
    }
    result = select(probe, shortlist_size=2)
    assert result["selected_blocks"]


def test_rejects_mismatched_arrays() -> None:
    probe = _probe()
    probe["residual_norm"] = [1.0]
    with pytest.raises(ValueError, match="equal length"):
        select(probe, shortlist_size=2)
