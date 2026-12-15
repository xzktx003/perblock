from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.audit_dominance_crossfold_sensitivity import audit_crossfold  # noqa: E402


def _selector() -> dict:
    return {
        "intervals": {
            "3": {"proxy_mean": 1.0, "proxy_ucb": 1.0},
            "1": {"proxy_mean": 0.8, "proxy_ucb": 0.8},
        }
    }


def test_crossfold_replay_reports_all_two_by_two_splits() -> None:
    result = {
        "records": [
            {
                "blocks": [
                    {"block": 3, "fold": 0, "nll_gain": 0.02},
                    {"block": 3, "fold": 1, "nll_gain": 0.02},
                    {"block": 3, "fold": 2, "nll_gain": 0.02},
                    {"block": 3, "fold": 3, "nll_gain": 0.02},
                ]
            }
        ]
    }
    audit = audit_crossfold(
        selector=_selector(),
        result=result,
        observed_block=3,
        target_blocks=[1],
    )
    assert audit["fold_count"] == 4
    assert len(audit["valid_splits"]) == 6
    assert all(split["targets"][0]["skip_under_dominance"] for split in audit["valid_splits"])


def test_crossfold_replay_keeps_two_fold_limit_as_negative_result() -> None:
    result = {
        "records": [
            {
                "blocks": [
                    {"block": 3, "fold": 0, "nll_gain": 0.02},
                    {"block": 3, "fold": 1, "nll_gain": 0.02},
                ]
            }
        ]
    }
    audit = audit_crossfold(
        selector=_selector(),
        result=result,
        observed_block=3,
        target_blocks=[1],
    )
    assert audit["valid_splits"] == []
    assert "at least four" in audit["invalid_reason"]
