import pytest

from research_propagation.run_reachable_retrospective import frozen_lanes


def test_frozen_lanes_preserves_equal_matched_budget():
    probe = {
        "selected_blocks": [3, 1],
        "matched_controls": {
            "riub": [2, 0],
            "local_error": [3, 2],
            "depth_prefix": [0, 1],
        },
    }
    assert frozen_lanes(probe) == {
        "qrca": [1, 3],
        "riub": [0, 2],
        "local_error": [2, 3],
        "depth_prefix": [0, 1],
    }


def test_frozen_lanes_rejects_duplicate_or_mismatched_budget():
    with pytest.raises(ValueError, match="identical nonzero budget"):
        frozen_lanes({
            "selected_blocks": [0, 1],
            "matched_controls": {
                "riub": [0, 0],
                "local_error": [0, 1],
                "depth_prefix": [0, 1],
            },
        })


def test_frozen_lanes_derives_riub_from_same_frozen_probe_summary():
    probe = {
        "selected_blocks": [0, 2],
        "summary": [
            {"block": 0, "repair_upper_bound_mean": 1.0},
            {"block": 1, "repair_upper_bound_mean": 3.0},
            {"block": 2, "repair_upper_bound_mean": 2.0},
        ],
        "matched_controls": {
            "riub": None,
            "local_error": [0, 1],
            "depth_prefix": [0, 1],
        },
    }
    assert frozen_lanes(probe)["riub"] == [1, 2]
