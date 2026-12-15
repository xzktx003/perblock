from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_residual_only_candidate_blocks import select  # noqa: E402
from research_propagation.tests.test_select_rc2a_candidate_blocks import _probe  # noqa: E402


def test_residual_only_control_freezes_same_budget() -> None:
    payload = select(_probe(), candidate_budget=2, confidence_z=1.0)
    assert payload["method"] == "RAUBA-residual-only-pre-generation-control-v0"
    assert len(payload["selected_blocks"]) == 2
    assert payload["selection_split"] == "train"
    assert payload["heldout_or_test_read"] is False
    assert payload["quality_metrics_read"] is False
    json.dumps(payload)


def test_residual_only_rejects_heldout_probe() -> None:
    probe = _probe()
    probe["validation_or_test_input"] = "validation"
    with pytest.raises(ValueError, match="held-out/test"):
        select(probe, candidate_budget=2, confidence_z=1.0)
