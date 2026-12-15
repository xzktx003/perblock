from __future__ import annotations

import numpy as np
import pytest

from research_propagation.context_risk_profile_grouping_v1_20260918 import (
    balanced_profile_order,
    build_context_risk_profiles,
)


def test_balanced_profile_order_handles_cancelling_multiview_profiles() -> None:
    archetypes = np.asarray([[1.0, -1.0], [-1.0, 1.0]])
    profiles = np.tile(archetypes, (128, 1))

    order, labels, metadata = balanced_profile_order(profiles, group_size=32)

    assert sorted(order.tolist()) == list(range(256))
    assert np.bincount(labels, minlength=8).tolist() == [32] * 8
    assert metadata["final_within_group_objective"] < (metadata["scalar_mean_within_group_objective"] * 1e-6)
    assert metadata["initialization"] == "first_principal_component"


def test_balanced_profile_order_is_deterministic_and_fixed_capacity() -> None:
    values = np.arange(256 * 9, dtype=np.float64).reshape(256, 9)
    profiles = np.sin(values * 0.017)

    first = balanced_profile_order(profiles, group_size=32)
    second = balanced_profile_order(profiles, group_size=32)

    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[2] == second[2]
    assert np.bincount(first[1], minlength=8).tolist() == [32] * 8


def test_context_risk_profiles_make_one_normalized_view_per_projection_and_state() -> None:
    names = ["layer0.q_proj", "layer0.gate_proj"]
    weights = {name: np.asarray([1.0, 2.0, 4.0, 8.0]) for name in names}
    activations = {
        "bf16_source": {name: np.asarray([1.0, 4.0, 2.0, 8.0]) for name in names},
        "w3_anchor": {name: np.asarray([2.0, 1.0, 8.0, 4.0]) for name in names},
    }

    profiles, views = build_context_risk_profiles(weights, activations)

    assert profiles.shape == (4, 4)
    assert len(views) == 4
    assert views[0] == "bf16_source:layer0.q_proj"
    assert views[-1] == "w3_anchor:layer0.gate_proj"
    assert np.isfinite(profiles).all()


def test_context_risk_profiles_reject_context_order_mismatch() -> None:
    with pytest.raises(ValueError, match="context states must be ordered"):
        build_context_risk_profiles(
            {"q_proj": np.ones(4)},
            {
                "w3_anchor": {"q_proj": np.ones(4)},
                "bf16_source": {"q_proj": np.ones(4)},
            },
        )


def test_balanced_profile_order_rejects_nondivisible_channel_count() -> None:
    with pytest.raises(ValueError, match="divisible"):
        balanced_profile_order(np.zeros((10, 2)), group_size=4)
