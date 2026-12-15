from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_rc2a_anytime_policy import select  # noqa: E402


def _compact_probe() -> dict:
    summary = []
    for block in range(6):
        folds = []
        for fold in range(2):
            # Block 0 is deliberately a zero-score exploitation tie.  Block 5
            # has a residual/uncertainty reserve signal and should be queued
            # after the soft prefix.
            if block == 5:
                values = (0.1 if fold == 0 else 0.0, 1.0, 0.9, 0.01 if fold == 0 else 4.0)
            elif block == 1:
                values = (0.2, 0.2, 0.8, 1.0)
            else:
                values = (0.0, 0.0, 0.0, 0.1)
            folds.append(
                {
                    "fold": fold,
                    "aligned_descent": values[0],
                    "reconstruction_norm": values[1],
                    "cosine": values[2],
                    "gradient_squared_norm": values[3],
                }
            )
        summary.append({"block": block, "rc2a_folds": folds})
    return {
        "dataset": "pile-10k:train",
        "validation_or_test_input": None,
        "summary": summary,
    }


def test_ace_freezes_exploitation_and_reserve_prefix() -> None:
    payload = select(_compact_probe(), soft_budget=2, hard_budget=3, confidence_z=1.0)
    assert payload["method"] == "RAUBA-RC2A-ACE-pre-generation-screen-v1"
    assert len(payload["ordered_acquisition_queue"]) == 3
    assert payload["ordered_acquisition_queue"][:2] == payload["initial_exploitation_blocks"]
    assert len(payload["reserved_exploration_blocks"]) == 1
    assert payload["selection_split"] == "train"
    assert payload["heldout_or_test_read"] is False
    assert payload["quality_metrics_read"] is False
    json.dumps(payload)


def test_ace_rejects_invalid_budget_or_heldout_input() -> None:
    with pytest.raises(ValueError, match="hard_budget"):
        select(_compact_probe(), soft_budget=3, hard_budget=2, confidence_z=1.0)
    heldout = _compact_probe()
    heldout["validation_or_test_input"] = "validation"
    with pytest.raises(ValueError, match="held-out/test"):
        select(heldout, soft_budget=2, hard_budget=3, confidence_z=1.0)
