import pytest

from research_propagation.audit_option_risk_rankings import audit, ranking_curve, tied_top_k_weights


def test_ties_are_fractional_and_budget_exact():
    assert tied_top_k_weights([2, 1, 1, 0], 2) == [1, 0.5, 0.5, 0]
    assert sum(tied_top_k_weights([1] * 6, 2)) == pytest.approx(2)
    with pytest.raises(ValueError):
        tied_top_k_weights([float("nan")], 1)


def test_curve_separates_harmful_from_beneficial_flips():
    labels = [{"flip": True, "harmful": True, "beneficial": False},
              {"flip": True, "harmful": False, "beneficial": True}]
    curve = ranking_curve([1, 1], labels)
    assert curve[1]["flip_vetoed_expected"] == 1
    assert curve[1]["harmful_vetoed_expected"] == 0.5
    assert curve[1]["beneficial_vetoed_expected"] == 0.5


def test_risk_scores_do_not_depend_on_gold_or_actual_scores():
    row = {"id": "a", "layer": 0, "phase": "audit", "anchor_margins": [0.5],
           "predicted_margin_changes": [-0.8], "anchor_winner": 0, "actual_scores": [1, 0]}
    manifest = {"documents": [{"id": "a", "gold_index": 0}]}
    first = audit({"audit_rows": [row]}, manifest)["audit"]["units"][0]
    row["actual_scores"] = [0, 1]
    manifest["documents"][0]["gold_index"] = 1
    second = audit({"audit_rows": [row]}, manifest)["audit"]["units"][0]
    assert first["scores"] == second["scores"]
    assert first["labels"] != second["labels"]
