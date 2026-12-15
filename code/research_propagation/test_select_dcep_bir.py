import numpy as np
import pytest

from research_propagation.select_dcep_bir import select


def _probes():
    scores = []
    for block, lcb in enumerate([0.50, 0.40, 0.30, 0.20, 0.10, 0.0, -0.1, -0.2]):
        scores.append({"block": block, "lower_confidence_bound": lcb})
    dcep = {
        "method": "dcep",
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "scores": scores,
        "input_audit": {"heldout_or_test_read": False},
    }
    features = np.zeros((2, 8), dtype=float)
    features[0, 0] = 1.0
    features[0, 1] = 1.0
    features[1, 2] = 1.0
    features[1, 3] = 1.0
    bir = {
        "method": "bir",
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "linear_mean": [0.0] * 8,
        "fisher_features": features.tolist(),
        "curvature_weight": 0.5,
        "audit": {
            "heldout_or_test_read": False,
            "c4_read": False,
            "lm_eval_read": False,
        },
    }
    return dcep, bir


def test_quality_floor_keeps_dcep_feasible_and_train_only():
    dcep, bir = _probes()
    result = select(dcep, bir, k=3, shortlist_multiplier=2, quality_floor_gap=0.0)
    assert result["selected_blocks"] == result["dcep_lcb_topk"]
    assert result["heldout_or_test_read"] is False
    assert result["interaction_subset_count"] == 20


def test_source_anchor_mismatch_rejected():
    dcep, bir = _probes()
    bir["anchor"] = "/tmp/other"
    with pytest.raises(ValueError, match="paths do not match"):
        select(dcep, bir, k=3)


def test_non_train_probe_rejected():
    dcep, bir = _probes()
    dcep["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="DCEP probe"):
        select(dcep, bir, k=3)
