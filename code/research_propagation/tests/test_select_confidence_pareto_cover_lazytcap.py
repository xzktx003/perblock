from __future__ import annotations

from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_confidence_pareto_cover_lazytcap import select  # noqa: E402


def _probe() -> dict:
    score_rows = []
    for block, (score, se) in enumerate(
        [
            (0.86, 0.01),
            (0.20, 0.05),
            (0.72, 0.02),
            (0.42, 0.03),
            (0.62, 0.04),
            (0.50, 0.015),
            (0.95, 0.20),
            (0.35, 0.025),
        ]
    ):
        score_rows.append(
            {
                "block": block,
                "score": score,
                "standard_error": se,
                # These input interval fields are intentionally inconsistent
                # with CPC's recomputed interval so the selector stays tied to
                # the train score and standard_error only.
                "lower_confidence_bound": -999.0,
                "upper_confidence_bound": 999.0,
            }
        )
    return {
        "scores": score_rows,
        "residual_norm": [0.90, 0.20, 0.80, 0.30, 0.65, 0.40, 0.10, 0.55],
        "cotangent_norm": [0.50, 1.00, 0.70, 0.40, 0.80, 0.90, 0.20, 0.30],
        "block_linear_displacement_gain": [0.20, 0.95, 0.30, 0.40, 0.50, 0.45, 0.10, 0.60],
        "input_audit": {"heldout_or_test_read": False, "selection_split": "train"},
        "audit": {"heldout_or_test_read": False, "candidate_checkpoint_written": 0},
        "cost": {"heldout_reads": 0, "candidate_checkpoint_written": 0},
    }


def test_pareto_cover_selection_is_deterministic() -> None:
    first = select(_probe(), exact_k=2, min_budget=3, max_budget=5, epsilon=0.05, depth_strata=2)
    second = select(_probe(), exact_k=2, min_budget=3, max_budget=5, epsilon=0.05, depth_strata=2)

    assert first["selected_blocks"] == [0, 2, 4]
    assert first["selected_blocks"] == second["selected_blocks"]
    assert first["pareto_front"] == [0, 2]
    assert first["coverage_fraction"] == pytest.approx(1.0)
    assert first["adaptive_stop_reason"] == "coverage_threshold_reached"


def test_train_only_validation_rejects_leakage_and_candidate_materialisation() -> None:
    heldout_probe = _probe()
    heldout_probe["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="train-only"):
        select(heldout_probe)

    materialised_probe = _probe()
    materialised_probe["cost"]["candidate_checkpoint_written"] = 1
    with pytest.raises(ValueError, match="candidate generation"):
        select(materialised_probe)

    posthoc_probe = _probe()
    posthoc_probe["ppl_after_selection"] = 9.87
    with pytest.raises(ValueError, match="forbidden post-selection"):
        select(posthoc_probe)


def test_adaptive_budget_respects_min_max_bounds() -> None:
    low_budget = select(_probe(), exact_k=2, min_budget=3, max_budget=5, epsilon=0.05, depth_strata=2)
    higher_min_budget = select(_probe(), exact_k=2, min_budget=4, max_budget=5, epsilon=0.05, depth_strata=2)

    assert low_budget["shortlist_budget"] == 3
    assert low_budget["exact_k"] == 2
    assert low_budget["min_budget"] == 3
    assert low_budget["max_budget"] == 5
    assert higher_min_budget["shortlist_budget"] == 4
    assert higher_min_budget["selected_blocks"] == [0, 1, 2, 4]


def test_manifest_exposes_cpc_audit_and_interval_fields() -> None:
    result = select(_probe(), exact_k=2, min_budget=3, max_budget=5, epsilon=0.05, depth_strata=2)

    assert result["method"] == "Confidence-Pareto Cover Lazy TCAP (CPC-LazyTCAP)"
    assert result["selection_split"] == "train"
    assert result["heldout_or_test_read"] is False
    assert result["candidate_exists_at_freeze"] is False
    assert result["quality_metrics_read"] is False
    assert set(result["objective_formula"]) == {"ppl", "capability", "interval", "selection"}
    assert set(result["rank_views"]) == {"lcb", "ucb", "context_response", "local_error", "riub_proxy"}
    assert set(result["intervals"]["0"]) == {
        "ppl_point",
        "ppl_lower",
        "ppl_upper",
        "capability_point",
        "capability_lower",
        "capability_upper",
        "uncertainty_width",
    }
    assert result["coverage_trace"][0]["reason"] == "pareto_front_seed"
    assert {"step", "block", "reason", "newly_covered_blocks", "depth_bin"} <= set(result["coverage_trace"][0])
