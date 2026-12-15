import pytest

from research_propagation.select_dcep_interaction_diverse import select


def _probe():
    return {
        "input_audit": {"heldout_or_test_read": False, "selection_split": "train"},
        "scores": [
            {"block": 0, "lower_confidence_bound": 3.0, "event_signature": [1.0, 0.0, 0.0]},
            {"block": 1, "lower_confidence_bound": 2.9, "event_signature": [0.99, 0.1, 0.0]},
            {"block": 2, "lower_confidence_bound": 2.0, "event_signature": [0.0, 1.0, 0.0]},
            {"block": 3, "lower_confidence_bound": 1.9, "event_signature": [0.0, 0.99, 0.1]},
        ],
    }


def test_selector_is_train_only_and_records_quality_shortlist():
    result = select(_probe(), k=2, quality_multiplier=2)
    assert result["heldout_or_test_read"] is False
    assert len(result["selected_blocks"]) == 2
    assert result["quality_shortlist"] == [0, 1, 2, 3]
    assert len(result["marginal_trace"]) == 2


def test_selector_rejects_missing_signature_or_heldout_probe():
    bad = _probe()
    bad["scores"][0].pop("event_signature")
    with pytest.raises(ValueError, match="signature"):
        select(bad, k=2)
    bad = _probe()
    bad["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="train-only"):
        select(bad, k=2)
