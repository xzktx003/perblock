from __future__ import annotations

from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_price_interaction_certificate import select  # noqa: E402
from research_propagation.tests.test_select_confidence_pareto_cover_lazytcap import (  # noqa: E402
    _probe,
)


def test_pi_certificate_is_deterministic_and_auditable() -> None:
    first = select(_probe(), exact_k=1, interaction_threshold=0.7)
    second = select(_probe(), exact_k=1, interaction_threshold=0.7)

    assert first["selected_blocks"] == second["selected_blocks"]
    assert first["shortlist_budget"] >= 1
    assert first["selection_split"] == "train"
    assert first["heldout_or_test_read"] is False
    assert first["quality_metrics_read"] is False
    assert first["candidate_exists_at_freeze"] is False
    assert all(value is not None for value in first["exclusion_audit"].values())
    assert set(first["certificate_rule"]) == {
        "price_vector",
        "price_order",
        "interaction_upper",
        "exclusion",
        "selection",
    }


def test_pi_certificate_refuses_posthoc_labels_and_heldout() -> None:
    posthoc = _probe()
    posthoc["historical_positive_recall_posthoc"] = {"block": 0}
    with pytest.raises(ValueError, match="post-hoc"):
        select(posthoc)

    heldout = _probe()
    heldout["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="train-only"):
        select(heldout)


def test_pi_certificate_uses_explicit_event_signature_when_available() -> None:
    probe = _probe()
    for row in probe["scores"]:
        row["modules"] = [
            {
                "sampled_potential_events": 10,
                "sampled_reachable_events": 8,
                "sampled_blocked_events": 1,
                "sampled_positive_reachable_events": 5,
                "sampled_negative_reachable_events": 3,
                "estimate": 0.1,
                "standard_error": 0.01,
                "scale_abs_mean_sample": 0.2,
                "population_size": 100,
                "event_signature": [float(row["block"]), 1.0, -0.5],
            }
        ]
    result = select(probe, exact_k=1, interaction_threshold=0.7)
    assert set(result["signature_source_by_block"].values()) == {
        "module_event_signature_plus_aggregates"
    }
