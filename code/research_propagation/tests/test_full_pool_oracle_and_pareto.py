import pytest
import torch

from research_propagation.evaluate_full_pool_oracle import oracle_row, segment_window
from research_propagation.prepare_acquisition_budget_pareto import build_curve


def test_segment_window_and_oracle_gain():
    ids = torch.arange(24).reshape(1, 24)
    segments = segment_window(ids, offset=1, count=2, seqlen=6)
    assert [row.tolist() for row in segments] == [[[6, 7, 8, 9, 10, 11]], [[12, 13, 14, 15, 16, 17]]]
    assert oracle_row(3, 2.0, 1.75, 0.5)["oracle_gain"] == pytest.approx(0.25)


def test_budget_curve_uses_equal_cost_and_all_rules():
    probe = {
        "selected_blocks": [0, 2],
        "summary": [
            {"block": 0, "acquisition_score": 4, "repair_upper_bound_mean": 1, "reconstruction_norm_mean": 2},
            {"block": 1, "acquisition_score": 1, "repair_upper_bound_mean": 4, "reconstruction_norm_mean": 3},
            {"block": 2, "acquisition_score": 3, "repair_upper_bound_mean": 2, "reconstruction_norm_mean": 1},
            {"block": 3, "acquisition_score": 2, "repair_upper_bound_mean": 3, "reconstruction_norm_mean": 4},
        ],
    }
    oracle = {"blocks": [{"block": i, "oracle_gain": float(4 - i)} for i in range(4)]}
    result = build_curve(probe, oracle, [1, 2, 4], steps_per_block=50, seconds_per_block=2.0)
    assert [point["candidate_block_steps"] for point in result["points"]] == [50, 100, 200]
    assert result["points"][1]["projected_candidate_seconds"] == pytest.approx(4.0)
    assert set(result["points"][0]["rules"]) == {"rauba", "riub", "local_error", "depth_prefix"}


def test_budget_curve_rejects_invalid_budget():
    probe = {"summary": [{"block": 0, "acquisition_score": 1, "repair_upper_bound_mean": 1, "reconstruction_norm_mean": 1}]}
    oracle = {"blocks": [{"block": 0, "oracle_gain": 1}]}
    with pytest.raises(ValueError, match="budgets"):
        build_curve(probe, oracle, [2], steps_per_block=50, seconds_per_block=1.0)
