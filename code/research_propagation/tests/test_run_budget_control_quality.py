from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.run_budget_control_quality import (  # noqa: E402
    _resolve_lane_frozen_blocks,
)


def test_budget_matched_control_set_takes_precedence_over_full_control_set() -> None:
    freeze = {
        "budget_matched_control_sets": {
            "local_error_top8": [39, 38, 37],
        },
        "control_sets": {
            "local_error_top8": [39, 38, 37, 36, 35, 19, 34, 33],
        },
    }

    assert _resolve_lane_frozen_blocks(freeze, "local_error_top8") == [37, 38, 39]


def test_control_set_is_used_for_legacy_non_budget_manifest() -> None:
    freeze = {
        "control_sets": {
            "riub_proxy_top8": [19, 6, 39, 38],
        },
    }

    assert _resolve_lane_frozen_blocks(freeze, "riub_proxy_top8") == [6, 19, 38, 39]


def test_flat_frozen_candidate_blocks_remains_final_fallback() -> None:
    freeze = {"frozen_candidate_blocks": ["5", 2, "3"]}

    assert _resolve_lane_frozen_blocks(freeze, "missing_lane") == [2, 3, 5]
