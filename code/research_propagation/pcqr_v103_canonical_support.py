#!/usr/bin/env python3
"""PCQR-V10.3 canonical support-order closure.

V10.2 selects support entries in increasing event-cost order, while its
certificate validator reconstructs support from a dense step in increasing
flat-index order.  The selected sets and hard state are correct, but a
multi-entry trial can reject itself because the metadata tuples use different
orders.  V10.3 canonicalizes metadata only; it does not change any selected
coordinate, stored scale, materialized tensor, objective, or budget.
"""

from __future__ import annotations

import dataclasses

import torch

from research_propagation.pareto_code_proximal_refinement import (
    ProximalTrial,
    SliceState,
    build_pcqr_v102_pipeline_trial,
    qparam_step_from_current_to_trial,
    trial_certificate_hash,
    validate_trial_certificate,
)


CANONICALIZER_VERSION = "pcqr_v103_canonical_support_order_v1"


def canonicalize_trial_support_order(state: SliceState, trial: ProximalTrial) -> ProximalTrial:
    """Sort sparse metadata by flat index and issue a matching certificate."""

    state.assert_anchor_unchanged()
    projected_step = qparam_step_from_current_to_trial(state.anchor_spec, state.current, trial.materialized)
    code_numel = state.anchor_spec.codes.numel()
    code_step = projected_step[:code_numel]
    code_indices = tuple(int(index) for index in torch.nonzero(code_step, as_tuple=False).flatten().tolist())
    code_directions = tuple(int(torch.sign(code_step[index]).item()) for index in code_indices)
    scale_step = projected_step[code_numel:].reshape_as(state.anchor_spec.scales)
    scale_indices = tuple(int(index) for index in torch.nonzero(scale_step.reshape(-1), as_tuple=False).flatten().tolist())

    if set(code_indices) != set(trial.selected_code_indices):
        raise ValueError("canonical code support differs from the builder support set")
    original_pairs = dict(zip(trial.selected_code_indices, trial.selected_code_directions, strict=True))
    if tuple(original_pairs[index] for index in code_indices) != code_directions:
        raise ValueError("canonical code directions differ from the builder metadata")
    if set(scale_indices) != set(trial.selected_scale_group_indices):
        raise ValueError("canonical scale support differs from the builder support set")

    builder_config = (
        trial.builder_config
        if trial.builder_config.endswith(f"|{CANONICALIZER_VERSION}")
        else f"{trial.builder_config}|{CANONICALIZER_VERSION}"
    )
    canonical = dataclasses.replace(
        trial,
        selected_code_indices=code_indices,
        selected_code_directions=code_directions,
        selected_scale_group_indices=scale_indices,
        certificate_hash="",
    )
    certificate = trial_certificate_hash(
        materialized_hash=state.full_hash(canonical.materialized),
        source_current_hash=canonical.source_current_hash,
        continuous_target_step=canonical.continuous_target_step,
        projected_qparam_step=projected_step,
        selected_code_indices=canonical.selected_code_indices,
        selected_code_directions=canonical.selected_code_directions,
        max_code_flips=canonical.max_code_flips,
        max_flip_fraction=canonical.max_flip_fraction,
        touched_code_budget_boundary=canonical.touched_code_budget_boundary,
        radius_at_build=canonical.radius_at_build,
        effective_alpha=canonical.effective_alpha,
        alpha=canonical.alpha,
        mgda=canonical.mgda,
        builder_config=builder_config,
        continuous_terminal_delta=canonical.continuous_terminal_delta,
        selected_scale_group_indices=canonical.selected_scale_group_indices,
        realized_scale_step=canonical.realized_scale_step,
        scale_costs=canonical.scale_costs,
        max_scale_groups=canonical.max_scale_groups,
        max_scale_fraction=canonical.max_scale_fraction,
        max_abs_log_scale_step=canonical.max_abs_log_scale_step,
        touched_scale_budget_boundary=canonical.touched_scale_budget_boundary,
        zero_objective=canonical.zero_objective,
        trial_objective=canonical.trial_objective,
    )
    canonical = dataclasses.replace(
        canonical,
        builder_config=builder_config,
        certificate_hash=certificate,
    )
    validate_trial_certificate(state, canonical, current_hash=state.current_hash())
    return canonical


def build_pcqr_v103_pipeline_trial(
    state: SliceState,
    *,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    max_code_flips: int,
    max_flip_fraction: float,
    max_scale_groups: int,
    max_scale_fraction: float,
    max_abs_log_scale_step: float,
    scale_alpha: float,
    damping: float,
    abs_norm_eps: float = 1e-12,
    rel_norm_eps: float = 0.0,
) -> ProximalTrial:
    trial = build_pcqr_v102_pipeline_trial(
        state,
        x=x,
        y_float=y_float,
        terminal_weight_grad=terminal_weight_grad,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
        scale_alpha=scale_alpha,
        damping=damping,
        abs_norm_eps=abs_norm_eps,
        rel_norm_eps=rel_norm_eps,
    )
    return canonicalize_trial_support_order(state, trial)
