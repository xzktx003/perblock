from __future__ import annotations

from pathlib import Path
import json
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_anytime_cpc_lazytcap import (  # noqa: E402
    UTILITY_UNIT,
    select,
    should_stop_anytime,
    simulate_anytime_schedule,
)
from research_propagation.probe_tcap_suffix_counterfactual import _fold_lcb, _load_adaptive_policy  # noqa: E402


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
                # AC-CPC must recompute its own train intervals from score/SE.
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


def test_ac_cpc_freezes_deterministic_queue_and_manifest_fields() -> None:
    first = select(
        _probe(),
        exact_k=2,
        soft_max_generate=3,
        hard_max_generate=5,
        uncertainty_penalty=0.20,
        depth_strata=2,
    )
    second = select(
        _probe(),
        exact_k=2,
        soft_max_generate=3,
        hard_max_generate=5,
        uncertainty_penalty=0.20,
        depth_strata=2,
    )

    assert first["ordered_acquisition_queue"] == second["ordered_acquisition_queue"]
    assert first["ordered_acquisition_queue"][:5] == [0, 6, 2, 4, 5]
    assert first["selected_blocks"] == [0, 6, 2, 4, 5]
    assert first["soft_generate_blocks"] == [0, 6, 2]
    assert first["shortlist_budget"] == 5
    assert first["freeze_manifest_fields"]["hard_max_generate"] == 5
    assert first["freeze_manifest_fields"]["fallback_policy"] == "fixed_hard_budget_prefix"
    assert first["calibration"]["status"] == "uncalibrated"
    assert first["calibration"]["utility_unit"] == UTILITY_UNIT
    assert first["calibration"]["certification_enabled"] is False
    assert first["selection_split"] == "train"
    assert first["heldout_or_test_read"] is False
    assert first["candidate_exists_at_freeze"] is False
    assert first["quality_metrics_read"] is False


def test_ac_cpc_rejects_heldout_quality_and_candidate_materialisation() -> None:
    heldout_probe = _probe()
    heldout_probe["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="train-only"):
        select(heldout_probe)

    materialised_probe = _probe()
    materialised_probe["cost"]["candidate_checkpoint_written"] = 1
    with pytest.raises(ValueError, match="candidate generation"):
        select(materialised_probe)

    unknown_probe = _probe()
    unknown_probe["new_proxy_without_review"] = 1.0
    with pytest.raises(ValueError, match="non-allowlisted"):
        select(unknown_probe)

    quality_probe = _probe()
    quality_probe["quality_after_selection"] = {"arc_challenge": 0.5}
    with pytest.raises(ValueError, match="forbidden metric field"):
        select(quality_probe)

    c4_probe = _probe()
    c4_probe["c4_ppl"] = 9.9
    with pytest.raises(ValueError, match="forbidden metric field"):
        select(c4_probe)


def test_anytime_stop_rule_uses_best_observed_lcb_and_remaining_ucb() -> None:
    calibration = {"status": "calibrated", "utility_unit": UTILITY_UNIT}
    stop = should_stop_anytime(
        {4: {"utility_lcb": 0.82}, 6: {"utility_lcb": 0.78}},
        {0: 0.70, 2: 0.72},
        delta_resolution=0.05,
        calibration=calibration,
    )
    assert stop["stop"] is True
    assert stop["reason"] == "ucb_certified"
    assert stop["threshold"] == pytest.approx(0.77)
    assert stop["max_remaining_ucb"] == pytest.approx(0.72)

    keep_going = should_stop_anytime(
        {4: {"utility_lcb": 0.82}},
        {0: 0.90, 2: 0.72},
        delta_resolution=0.05,
        calibration=calibration,
    )
    assert keep_going["stop"] is False
    assert keep_going["reason"] == "remaining_ucb_still_plausible"

    uncalibrated = should_stop_anytime({4: {"utility_lcb": 0.82}}, {0: 0.10})
    assert uncalibrated["stop"] is False
    assert uncalibrated["reason"] == "uncalibrated_utility"

    with pytest.raises(ValueError, match="plain gain is not an LCB"):
        should_stop_anytime({4: {"gain": 0.82}}, {0: 0.10}, calibration=calibration)


def test_anytime_simulation_falls_back_at_hard_budget_when_inconclusive() -> None:
    selected = select(
        _probe(),
        exact_k=2,
        soft_max_generate=3,
        hard_max_generate=5,
        uncertainty_penalty=0.20,
        depth_strata=2,
    )
    proxy_ucb = {int(block): values["proxy_ucb"] for block, values in selected["intervals"].items()}
    observed = {block: 0.0 for block in selected["ordered_acquisition_queue"][:5]}

    simulation = simulate_anytime_schedule(
        selected["ordered_acquisition_queue"],
        proxy_ucb,
        observed,
        soft_max_generate=3,
        hard_max_generate=5,
        delta_resolution=0.0,
    )

    assert simulation["decision"]["stop"] is False
    assert simulation["decision"]["fallback_to_fixed_k"] is True
    assert simulation["decision"]["reason"] == "hard_budget_exhausted_fallback_to_fixed_k"
    assert simulation["remaining_blocks"] == []
    assert simulation["soft_budget_exhausted"] is True
    assert simulation["hard_budget_exhausted"] is True


def test_anytime_simulation_requires_prefix_and_uses_hard_prefix_remaining() -> None:
    selected = select(
        _probe(),
        exact_k=2,
        soft_max_generate=3,
        hard_max_generate=5,
        uncertainty_penalty=0.20,
        depth_strata=2,
    )
    queue = selected["ordered_acquisition_queue"]
    proxy_ucb = {int(block): values["proxy_ucb"] for block, values in selected["intervals"].items()}
    calibration = {"status": "calibrated", "utility_unit": UTILITY_UNIT}

    with pytest.raises(ValueError, match="ordered_queue prefix"):
        simulate_anytime_schedule(
            queue,
            proxy_ucb,
            {queue[1]: {"utility_lcb": 0.1}},
            soft_max_generate=3,
            hard_max_generate=5,
            calibration=calibration,
        )

    simulation = simulate_anytime_schedule(
        queue,
        proxy_ucb,
        {queue[0]: {"utility_lcb": 0.0}},
        soft_max_generate=3,
        hard_max_generate=3,
        calibration=calibration,
    )
    assert simulation["remaining_blocks"] == queue[1:3]
    assert queue[3] not in simulation["remaining_blocks"]


def test_adaptive_policy_validation_and_fold_lcb(tmp_path: Path) -> None:
    selected = select(
        _probe(),
        exact_k=1,
        soft_max_generate=2,
        hard_max_generate=3,
        depth_strata=1,
    )
    policy = dict(selected)
    policy["selection_split"] = "train"
    policy["heldout_or_test_read"] = False
    policy["quality_metrics_read"] = False
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    payload, queue, soft, hard = _load_adaptive_policy(path, depth=8, selected_count=1)
    assert payload["method"]
    assert queue == selected["ordered_acquisition_queue"]
    assert soft == 2 and hard == 3
    rows = [{"nll_gain": 1.0}, {"nll_gain": 0.8}, {"nll_gain": 1.2}]
    assert _fold_lcb(rows, 0.0) == pytest.approx(1.0)
    assert _fold_lcb(rows, 1.96) < 1.0
