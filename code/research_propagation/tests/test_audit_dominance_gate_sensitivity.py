from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.audit_dominance_gate_sensitivity import replay_one  # noqa: E402


def test_replay_reports_same_skip_under_conservative_gate() -> None:
    selector = {
        "method": "synthetic-train-selector",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [3, 1],
        "intervals": {
            "3": {"proxy_mean": 1.0, "proxy_ucb": 1.0},
            "1": {"proxy_mean": 0.8, "proxy_ucb": 0.8},
        },
    }
    result = {
        "records": [
            {
                "segment": 0,
                "blocks": [
                    {"block": 3, "fold": 0, "nll_gain": 0.02},
                    {"block": 3, "fold": 1, "nll_gain": 0.02},
                ],
            }
        ]
    }
    rows = replay_one(
        selector=selector,
        result=result,
        observed_blocks=[3],
        target_blocks=[1],
        proxy_gate_mode="conservative_ucb",
    )
    assert rows[0]["skip_under_dominance"] is True
    assert rows[0]["quality_metrics_read"] is False
    assert rows[0]["heldout_or_test_read"] is False
