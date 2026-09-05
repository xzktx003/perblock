from research_propagation.certify_finite_resolution_risk import (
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
