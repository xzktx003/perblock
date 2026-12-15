from __future__ import annotations

from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_confidence_pareto_certificate import (  # noqa: E402
    select,
)
from research_propagation.tests.test_select_confidence_pareto_cover_lazytcap import (  # noqa: E402
    _probe,
)


def test_certificate_is_minimal_and_train_only() -> None:
    result = select(_probe(), exact_k=2)

    assert result["selected_blocks"] == [0, 2]
    assert result["shortlist_budget"] == 2
    assert result["minimality_audit"][0]["certificate_passed"] is False
    assert result["minimality_audit"][1]["certificate_passed"] is True
    assert result["selection_split"] == "train"
    assert result["heldout_or_test_read"] is False
    assert result["quality_metrics_read"] is False
    assert result["candidate_exists_at_freeze"] is False


def test_certificate_rejects_posthoc_and_heldout_fields() -> None:
    heldout = _probe()
    heldout["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="train-only"):
        select(heldout)

    posthoc = _probe()
    posthoc["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="quality metrics"):
        select(posthoc)
