from __future__ import annotations

import dataclasses

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    build_bicardinality_hard_proposal,
    qparam_step_from_current_to_trial,
    tensor_sha256,
    validate_trial_certificate,
)
from research_propagation.pcqr_v103_canonical_support import (
    CANONICALIZER_VERSION,
    canonicalize_trial_support_order,
)


def _state() -> SliceState:
    anchor = AnchorW3(
        codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64),
        scales=torch.ones((1, 2)),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
    )
    current = anchor.materialize_anchor()
    cloned = MaterializedSlice(
        current.codes.clone(),
        current.scales.clone(),
        current.qzeros.clone(),
        current.hard_weight.clone(),
        current.surrogate_weight.clone(),
    )
    return SliceState(anchor, current, cloned)


def _trial(state: SliceState):
    direction = torch.tensor([0.6, 1.2, 0.8, 1.5, 0.2, 0.4])
    mgda = MGDAResult(
        accepted=True,
        reason="test",
        lambd=0.5,
        direction=direction,
        combined_gradient=-direction,
        g_r_dot_d=-1.0,
        g_t_dot_d=-1.0,
        denominator=1.0,
        kkt_stationarity=0.0,
        kkt_checked=True,
        common_descent=True,
    )
    metric = ArrowheadPullbackMetric(
        torch.ones(1, 2, 2),
        torch.zeros(1, 2, 2),
        torch.ones(1, 2),
        2,
    )
    return build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=3,
        max_flip_fraction=1.0,
        max_scale_groups=2,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )


def test_multisupport_v102_counterexample_is_closed_without_changing_hard_state() -> None:
    state = _state()
    original = _trial(state)
    assert original.selected_code_indices == (3, 1, 2)
    assert original.selected_scale_group_indices == (1, 0)
    with pytest.raises(ValueError, match="selected code metadata mismatch"):
        validate_trial_certificate(state, original, current_hash=state.current_hash())

    fixed = canonicalize_trial_support_order(state, original)
    assert fixed.selected_code_indices == (1, 2, 3)
    assert fixed.selected_code_directions == (1, 1, 1)
    assert fixed.selected_scale_group_indices == (0, 1)
    assert fixed.builder_config.endswith(CANONICALIZER_VERSION)
    validate_trial_certificate(state, fixed, current_hash=state.current_hash())

    assert tensor_sha256(fixed.materialized.codes) == tensor_sha256(original.materialized.codes)
    assert tensor_sha256(fixed.materialized.scales) == tensor_sha256(original.materialized.scales)
    assert tensor_sha256(fixed.materialized.qzeros) == tensor_sha256(original.materialized.qzeros)
    assert tensor_sha256(fixed.materialized.hard_weight) == tensor_sha256(original.materialized.hard_weight)
    assert tensor_sha256(fixed.qparam_direction) == tensor_sha256(original.qparam_direction)
    assert fixed.zero_objective == original.zero_objective
    assert fixed.trial_objective == original.trial_objective
    assert fixed.certificate_hash != original.certificate_hash


def test_canonicalization_is_idempotent() -> None:
    state = _state()
    once = canonicalize_trial_support_order(state, _trial(state))
    twice = canonicalize_trial_support_order(state, once)
    assert twice.certificate_hash == once.certificate_hash
    assert twice.builder_config == once.builder_config
    assert twice.selected_code_indices == once.selected_code_indices
    assert twice.selected_code_directions == once.selected_code_directions
    assert twice.selected_scale_group_indices == once.selected_scale_group_indices
    assert tensor_sha256(twice.qparam_direction) == tensor_sha256(once.qparam_direction)


def test_canonicalization_rejects_support_set_or_direction_tamper() -> None:
    state = _state()
    trial = _trial(state)
    with pytest.raises(ValueError, match="support set"):
        canonicalize_trial_support_order(state, dataclasses.replace(trial, selected_code_indices=(0, 1, 2)))
    with pytest.raises(ValueError, match="directions"):
        canonicalize_trial_support_order(state, dataclasses.replace(trial, selected_code_directions=(-1, 1, 1)))
    with pytest.raises(ValueError, match="scale support"):
        canonicalize_trial_support_order(state, dataclasses.replace(trial, selected_scale_group_indices=(0,)))


def test_projected_step_nonzero_support_is_canonical_after_fix() -> None:
    state = _state()
    fixed = canonicalize_trial_support_order(state, _trial(state))
    step = qparam_step_from_current_to_trial(state.anchor_spec, state.current, fixed.materialized)
    code_count = state.anchor_spec.codes.numel()
    assert tuple(torch.nonzero(step[:code_count], as_tuple=False).flatten().tolist()) == fixed.selected_code_indices
    assert tuple(torch.nonzero(step[code_count:], as_tuple=False).flatten().tolist()) == fixed.selected_scale_group_indices
