import pytest

from research_propagation.audit_set_predictions import KEYS, audit


def test_known_pairwise_function_and_interpolation_exclusion():
    risk = lambda value: dict.fromkeys(KEYS, value)
    data = {
        "screen_anchor_risk": risk(10),
        "singleton_risks": {str(i): risk(11) for i in range(3)},
        "pair_interactions": {"0,1": risk(-2), "0,2": risk(-2), "1,2": risk(-2)},
        "exact_screen_results": [
            {"blocks": [0], "exact_screen_risk": risk(11)},
            {"blocks": [0, 1], "exact_screen_risk": risk(10)},
            {"blocks": [2, 0, 1], "exact_screen_risk": risk(7)},
        ],
    }
    result = audit(data)
    summary = result["summary"]["all"]
    assert summary["count"] == 1
    for values in summary["risks"].values():
        assert values["quadratic_mae"] == 0
        assert values["additive_mae"] == 6
        assert values["quadratic_direction_accuracy"] == 1
        assert values["additive_direction_accuracy"] == 0
    data["exact_screen_results"] = data["exact_screen_results"][:2]
    with pytest.raises(ValueError, match="no exact sets"):
        audit(data)
