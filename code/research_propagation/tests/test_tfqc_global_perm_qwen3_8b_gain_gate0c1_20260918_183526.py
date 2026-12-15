from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tfqc_global_perm_qwen3_8b_gain_gate0c1_20260918_183526 import (  # noqa: E402
    add_minimum_mean_ppl_gain,
)


def _gate(wiki_change: float, c4_change: float, *, passed: bool = True) -> dict[str, object]:
    return {
        "passed": passed,
        "thresholds": {},
        "checks": {"shared_full_quality_gate": passed},
        "metrics": {
            "wikitext2_test": {"candidate_change_percent": wiki_change},
            "c4_validation": {"candidate_change_percent": c4_change},
        },
    }


def test_minimum_mean_ppl_gain_passes_when_both_corpora_improve() -> None:
    result = add_minimum_mean_ppl_gain(_gate(-0.3, -0.1))

    assert result["passed"] is True
    assert result["checks"]["mean_wikitext2_c4_ppl_gain_meets_minimum"] is True
    assert result["metrics"]["mean_wikitext2_c4_ppl_change_percent"] == -0.2


def test_minimum_mean_ppl_gain_fails_if_mean_change_is_too_small() -> None:
    result = add_minimum_mean_ppl_gain(_gate(-0.1, -0.05))

    assert result["passed"] is False
    assert result["checks"]["mean_wikitext2_c4_ppl_gain_meets_minimum"] is False


def test_minimum_mean_ppl_gain_preserves_prior_gate_failure() -> None:
    result = add_minimum_mean_ppl_gain(_gate(-1.0, -1.0, passed=False))

    assert result["passed"] is False
    assert result["checks"]["mean_wikitext2_c4_ppl_gain_meets_minimum"] is True
