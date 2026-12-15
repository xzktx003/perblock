import pytest

from research_propagation.analyze_code_atom_confirmation import compare, paired_differences


def test_constant_paired_differences_have_zero_standard_error():
    result = paired_differences([-1, -1, -1])
    assert result["mean"] == -1
    assert result["normal_approx_95_interval"] == [-1, -1]


def test_paired_accuracy_and_identity_validation():
    left = {"arc_full_scores": [{"id": "a", "gold_index": 0, "prediction": 0, "scores": [1, 0]}],
            "wiki": {"per_segment_nll": [1, 1]}}
    right = {"arc_full_scores": [{"id": "a", "gold_index": 0, "prediction": 1, "scores": [0, 1]}],
             "wiki": {"per_segment_nll": [2, 2]}}
    for state in (left, right):
        state["arc_full_scores"].append({**state["arc_full_scores"][0], "id": "b"})
    result = compare(left, right)
    assert result["accuracy_wins"] == 2 and result["accuracy_losses"] == 0
    assert result["exact_paired_accuracy_two_sided_p"] == 0.5
    right["arc_full_scores"][1]["id"] = "changed"
    with pytest.raises(ValueError, match="identity"):
        compare(left, right)
