from research_propagation.certify_finite_resolution_risk import (
    finite_sample_screen_tolerances,
    paired_hoeffding_radius,
    resolution_gate,
)


def _risk(nll: float, margin: float, flips: int, flip_rate: float) -> dict[str, float | int]:
    return {
        "mean_nll": nll,
        "mean_margin_violation": margin,
        "confident_flips": flips,
        "confident_flip_rate": flip_rate,
        "confident_tokens": round(flips / flip_rate) if flip_rate else 35_000,
        "tokens": 50_000,
    }


def test_resolution_shrinks_with_sample_size() -> None:
    assert paired_hoeffding_radius(1.0, 40_000, 0.025) < paired_hoeffding_radius(
        1.0, 10_000, 0.025
    )


def test_screen_tolerances_use_confidence_budget_and_sample_denominators() -> None:
    risk = _risk(2.5, 0.62, 1_000, 0.05)
    tolerance = finite_sample_screen_tolerances(
        risk, confidence_delta=0.025, margin_cap=4.0
    )
    assert tolerance['component_delta'] == 0.0125
    assert tolerance['tokens'] == 50_000
    assert tolerance['confident_tokens'] == 20_000
    assert tolerance['max_margin_violation_regression'] == paired_hoeffding_radius(
        4.0, 50_000, 0.0125
    )
    expected_flip_radius = paired_hoeffding_radius(1.0, 20_000, 0.0125)
    assert tolerance['flip_rate_radius'] == expected_flip_radius
    assert tolerance['max_confident_flip_increase'] == int(expected_flip_radius * 20_000)


def test_screen_margin_tolerance_shrinks_with_more_tokens() -> None:
    small_risk = _risk(2.5, 0.62, 1_000, 0.05)
    small_risk['tokens'] = 10_000
    small_risk['confident_tokens'] = 4_000
    larger_risk = _risk(2.5, 0.62, 2_000, 0.05)
    larger_risk['tokens'] = 40_000
    larger_risk['confident_tokens'] = 16_000
    small = finite_sample_screen_tolerances(
        small_risk, confidence_delta=0.025, margin_cap=4.0
    )
    larger = finite_sample_screen_tolerances(
        larger_risk, confidence_delta=0.025, margin_cap=4.0
    )
    assert larger['max_margin_violation_regression'] < small['max_margin_violation_regression']


def test_small_decision_regression_can_pass_but_large_regression_cannot() -> None:
    anchor = _risk(2.5, 0.62, 2_500, 0.07)
    small = _risk(2.46, 0.623, 2_520, 0.0706)
    large = _risk(2.46, 0.75, 3_500, 0.12)

    small_gate = resolution_gate(
        anchor,
        small,
        confidence_delta=0.05,
        margin_cap=4.0,
        min_nll_improvement=1e-5,
    )
    assert small_gate["accepted"]
    resolution = small_gate["resolution"]
    assert (
        resolution["conditional_expected_regression_upper_bounds"][
            "mean_margin_violation"
        ]
        <= resolution["worst_case_upper_bounds_when_accepted"][
            "mean_margin_violation"
        ]
    )
    assert not resolution_gate(
        anchor,
        large,
        confidence_delta=0.05,
        margin_cap=4.0,
        min_nll_improvement=1e-5,
    )["accepted"]


def test_explicit_confident_denominator_handles_zero_flips() -> None:
    anchor = _risk(2.5, 0.62, 0, 0.0)
    proposal = _risk(2.4, 0.62, 0, 0.0)
    gate = resolution_gate(
        anchor,
        proposal,
        confidence_delta=0.05,
        margin_cap=4.0,
        min_nll_improvement=1e-5,
    )
    assert gate["accepted"]
    assert gate["resolution"]["confident_tokens"] == 35_000
