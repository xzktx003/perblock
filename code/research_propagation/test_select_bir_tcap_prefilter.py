import pytest

from research_propagation.select_bir_tcap_prefilter import select


def _probe():
    return {
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "linear_mean": [0.2, -0.5, 0.1, -0.5],
        "audit": {
            "heldout_or_test_read": False,
            "c4_read": False,
            "lm_eval_read": False,
        },
    }


def test_deterministic_train_only_rank_with_tie_break():
    result = select(_probe(), shortlist_size=3)
    assert result["selected_blocks"] == [1, 3, 2]
    assert result["candidate_parent_models"] == 0


def test_quality_read_rejected():
    probe = _probe()
    probe["audit"]["c4_read"] = True
    with pytest.raises(ValueError, match="quality evaluations"):
        select(probe)
