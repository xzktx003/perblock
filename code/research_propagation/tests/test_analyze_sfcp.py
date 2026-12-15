import pytest

from research_propagation.analyze_sfcp import action_comparison, compare_ppl, pareto_better


def _ppl(values):
    return {
        "segment_results": [
            {"segment": index, "tokens": 10, "input_sha256": f"hash-{index}", "nll_sum": value * 10}
            for index, value in enumerate(values)
        ]
    }


def test_compare_ppl_is_paired_and_hash_checked():
    result = compare_ppl(_ppl([1.0, 2.0]), _ppl([1.1, 2.2]))
    assert result["mean"] == pytest.approx(-0.15)
    assert result["ppl_relative_change"] < 0
    bad = _ppl([1.1, 2.2])
    bad["segment_results"][0]["input_sha256"] = "different"
    with pytest.raises(ValueError, match="identities"):
        compare_ppl(_ppl([1.0, 2.0]), bad)


def test_pareto_gate_requires_no_regression_and_one_strict_gain():
    assert pareto_better({"wiki": 1.0, "c4": 2.0}, {"wiki": 1.1, "c4": 2.0})
    assert not pareto_better({"wiki": 1.0, "c4": 2.1}, {"wiki": 1.1, "c4": 2.0})
    assert not pareto_better({"wiki": 1.0, "c4": 2.0}, {"wiki": 1.0, "c4": 2.0})


def test_action_comparison_distinguishes_same_coordinate_opposite_move():
    frozen = {
        "layout": [{
            "module": "model.layers.2.self_attn.v_proj",
            "start": 0,
            "stop": 4,
            "indices": [5, 5, 6, 7],
            "directions": [-1, 1, 1, -1],
        }],
        "selections": {
            "left": {"global_ids": [0, 2]},
            "right": {"global_ids": [1, 2]},
        },
    }
    result = action_comparison(frozen, "left", "right")
    assert result["identical_actions"] == 1
    assert result["shared_coordinates"] == 2
    assert result["opposite_directions"] == 1
    assert result["left_layer_histogram"] == {2: 2}
