from __future__ import annotations

import dataclasses
import itertools
import json
import math
from typing import Any

import numpy as np
import pytest

from research_propagation import pcqr_v20_factorized_anytime_screening as v20  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_fold_certified_projection import build_local_prefixes  # type: ignore[import-untyped]
from research_propagation.pcqr_v21_prefix_exact_candidate_free_screening import (  # type: ignore[import-untyped]
    _build_profiles,
    _validate_problem,
    _LaneProfile,
    canonical_event_support_digest,
    canonical_scale_state_digest,
    explicit_action_costs,
    explicit_legal_mask,
    factorized_to_v17_fold_groups,
    make_frozen_incumbent,
    solve_prefix_exact_candidate_free_screening,
    source_problem_hash_from_inputs,
    validate_prefix_exact_candidate_free_screening_certificate,
)


_HASH_A = "a" * 64
_HASH_B = "b" * 64


def _problem(seed: int, *, dtype: np.dtype[Any] = np.dtype(np.float64), off_zero: bool = True) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    group_count = int(rng.integers(1, 4))
    coordinate_count = int(rng.integers(1, 5))
    scale_dev = (rng.integers(-3, 4, size=(group_count, 2)).astype(np.float64) / 2.0).astype(dtype)
    scale_audit = (rng.integers(-2, 4, size=(group_count, 2)).astype(np.float64) / 3.0).astype(dtype)
    if off_zero:
        scale_dev[:, 0] = 0.0
        scale_audit[:, 0] = 0.0
    dev_diag = rng.integers(1, 7, size=(group_count, coordinate_count)).astype(dtype)
    dev_target = (rng.integers(-4, 5, size=(group_count, coordinate_count)).astype(np.float64) / 3.0).astype(dtype)
    dev_cross = (rng.integers(-3, 4, size=(group_count, coordinate_count)).astype(np.float64) / 2.0).astype(dtype)
    audit_diag = rng.integers(1, 6, size=(group_count, coordinate_count)).astype(dtype)
    audit_target = (rng.integers(-3, 4, size=(group_count, coordinate_count)).astype(np.float64) / 2.0).astype(dtype)
    audit_cross = (rng.integers(-4, 5, size=(group_count, coordinate_count)).astype(np.float64) / 3.0).astype(dtype)
    dev_state_residual = (rng.integers(-5, 6, size=(group_count, 2)).astype(np.float64) / 2.0).astype(dtype)
    audit_state_residual = (rng.integers(-5, 6, size=(group_count, 2)).astype(np.float64) / 3.0).astype(dtype)
    legal_minus = rng.random(size=(group_count, coordinate_count)) > 0.15
    legal_plus = rng.random(size=(group_count, coordinate_count)) > 0.15
    for g in range(group_count):
        for c in range(coordinate_count):
            if not (legal_minus[g, c] or legal_plus[g, c]):
                legal_minus[g, c] = True
    code_budget = int(rng.integers(0, group_count * coordinate_count + 1))
    scale_budget = int(rng.integers(0, group_count + 1))
    inc_dev = float(np.sum(scale_dev[:, 0]))
    inc_audit = float(np.sum(scale_audit[:, 0]))
    audit_threshold = inc_audit + float(rng.integers(0, 5))
    return {
        "scale_dev_costs": scale_dev,
        "scale_audit_costs": scale_audit,
        "dev_diag": dev_diag,
        "dev_target": dev_target,
        "dev_cross": dev_cross,
        "audit_diag": audit_diag,
        "audit_target": audit_target,
        "audit_cross": audit_cross,
        "dev_state_residual": dev_state_residual,
        "audit_state_residual": audit_state_residual,
        "legal_minus": legal_minus,
        "legal_plus": legal_plus,
        "code_budget": code_budget,
        "scale_budget": scale_budget,
        "audit_threshold": audit_threshold,
        "incumbent_dev_cost": inc_dev,
        "incumbent_audit_cost": inc_audit,
    }


def _source_kwargs(problem: dict[str, Any]) -> dict[str, Any]:
    payload = {key: problem[key] for key in (
        "scale_dev_costs",
        "scale_audit_costs",
        "dev_diag",
        "dev_target",
        "dev_cross",
        "audit_diag",
        "audit_target",
        "audit_cross",
        "dev_state_residual",
        "audit_state_residual",
        "legal_minus",
        "legal_plus",
    )}
    if "event_order_keys" in problem:
        payload["event_order_keys"] = problem["event_order_keys"]
    return payload


def _frozen(
    problem: dict[str, Any],
    *,
    prefix: np.ndarray[Any, Any] | None = None,
    states: np.ndarray[Any, Any] | None = None,
) -> Any:
    g = int(np.asarray(problem["scale_dev_costs"]).shape[0])
    if states is None:
        states = np.zeros((g, 2), dtype=np.bool_)
        states[:, 0] = True
    if prefix is None:
        prefix = np.zeros((g, 2), dtype=np.int64)
    source_hash = source_problem_hash_from_inputs(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
    )
    return make_frozen_incumbent(
        selection_hash=_HASH_A,
        projected_step_hash=_HASH_B,
        source_problem_hash=source_hash,
        audit_threshold=problem["audit_threshold"],
        incumbent_dev_cost=problem["incumbent_dev_cost"],
        incumbent_audit_cost=problem["incumbent_audit_cost"],
        incumbent_prefix_len=prefix,
        selected_state_mask=states,
    )


def _dual_grid() -> tuple[tuple[float, float, float], ...]:
    return ((0.0, 0.0, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 1.0), (1.0, 1.0, 0.0))


def _profiles(problem: dict[str, Any]) -> list[list[_LaneProfile]]:
    validated = _validate_problem(**_source_kwargs(problem))
    profiles, _, _ = _build_profiles(validated, code_budget=problem["code_budget"], chunk_group_size=2)
    return list(profiles)


def _frozen_from_profile_prefix(problem: dict[str, Any], prefix: np.ndarray[Any, Any], states: np.ndarray[Any, Any]) -> tuple[Any, float, float, float]:
    profiles = _profiles(problem)
    dev = 0.0
    audit = 0.0
    for group_index, lanes in enumerate(profiles):
        state_index = int(np.argmax(states[group_index]))
        prefix_len = int(prefix[group_index, state_index])
        dev += float(lanes[state_index].dev_prefix[prefix_len])
        audit += float(lanes[state_index].audit_prefix[prefix_len])
    problem = dict(problem)
    problem["incumbent_dev_cost"] = float(dev)
    problem["incumbent_audit_cost"] = float(audit)
    problem["audit_threshold"] = max(float(problem["audit_threshold"]), float(audit))
    return _frozen(problem, prefix=prefix, states=states), float(dev), float(audit), float(problem["audit_threshold"])


def _bruteforce_prefix_routes(problem: dict[str, Any]) -> list[tuple[float, float, tuple[tuple[int, int], ...]]]:
    profiles = _profiles(problem)
    choices = []
    for lanes in profiles:
        group_choices = []
        for state_index, profile in enumerate(lanes):
            for j, (dev, audit) in enumerate(zip(profile.dev_prefix, profile.audit_prefix, strict=True)):
                group_choices.append((state_index, j, int(state_index == 1), float(dev), float(audit)))
        choices.append(group_choices)
    routes = []
    for combo in itertools.product(*choices):
        code = sum(item[1] for item in combo)
        scale = sum(item[2] for item in combo)
        audit = sum(item[4] for item in combo)
        if code > problem["code_budget"] or scale > problem["scale_budget"] or audit > problem["audit_threshold"]:
            continue
        dev = sum(item[3] for item in combo)
        signature = tuple((item[0], item[1]) for item in combo)
        routes.append((float(dev), float(audit), signature))
    return routes


def _normal_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _profile_digest_payload_peak(problem: dict[str, Any]) -> int:
    peak = 0
    for group_index, lanes in enumerate(_profiles(problem)):
        for state_index, profile in enumerate(lanes):
            peak = max(
                peak,
                len(
                    _normal_json_bytes(
                        {
                            "g": group_index,
                            "k": state_index,
                            "raw_negative_count": profile.raw_negative_count,
                            "full_prefix_count": profile.full_prefix_count,
                            "dev_prefix": profile.dev_prefix.tolist(),
                            "audit_prefix": profile.audit_prefix.tolist(),
                            "event_order_keys": profile.event_order_keys.tolist(),
                            "code_indices": profile.code_indices.tolist(),
                            "directions": profile.directions.tolist(),
                        }
                    )
                ),
            )
    return peak


@pytest.mark.parametrize("seed", range(240))
def test_random_gate_a_suffix_screening_has_no_false_deletion_and_validates(seed: int) -> None:
    problem = _problem(seed)
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
        chunk_group_size=2,
    )
    assert cert.candidate_object_count == 0
    assert cert.raw_negative_event_count >= cert.full_prefix_relevant_event_count
    assert cert.budget_cap_deterministic_reduction_count == cert.raw_negative_event_count - cert.full_prefix_relevant_event_count
    assert cert.suffix_certificate_reduction_count == cert.full_prefix_relevant_event_count - sum(
        sum(row) for row in cert.kept_event_count
    )
    for kept_row, full_row in zip(cert.kept_event_count, cert.full_prefix_len, strict=True):
        assert kept_row[0] <= full_row[0]
        assert kept_row[1] <= full_row[1]

    strict_routes = [route for route in _bruteforce_prefix_routes(problem) if route[0] < problem["incumbent_dev_cost"] - cert.improvement_epsilon]
    if cert.decision == "certified_skip":
        assert not strict_routes
    kept = np.asarray(cert.kept_event_count)
    for _, _, signature in strict_routes:
        for group_index, (state_index, prefix_len) in enumerate(signature):
            assert prefix_len <= kept[group_index, state_index]

    rebuilt = validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(problem))
    assert rebuilt == cert


def test_factorized_action_costs_use_different_dev_and_audit_residuals() -> None:
    problem = _problem(901)
    problem["audit_state_residual"] = problem["dev_state_residual"] + 3.0
    dev = explicit_action_costs(
        diag=problem["dev_diag"],
        target=problem["dev_target"],
        cross=problem["dev_cross"],
        state_residual=problem["dev_state_residual"],
    )
    audit = explicit_action_costs(
        diag=problem["audit_diag"],
        target=problem["audit_target"],
        cross=problem["audit_cross"],
        state_residual=problem["audit_state_residual"],
    )
    assert not np.allclose(dev, audit)


def test_nonzero_off_state_scale_costs_are_rejected() -> None:
    problem = _problem(911)
    problem["scale_dev_costs"] = np.array(problem["scale_dev_costs"], copy=True)
    problem["scale_dev_costs"][0, 0] = 0.25
    with pytest.raises(ValueError, match="zero off-state"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=_frozen(_problem(911)),
            dual_grid=((0.0, 0.0, 0.0),),
        )


def test_prefix_profiles_match_explicit_v17_style_best_events_and_sort_order() -> None:
    problem = _problem(7, off_zero=True)
    problem["code_budget"] = 3
    groups = factorized_to_v17_fold_groups(**_source_kwargs(problem))
    profiles = _profiles(problem)
    for group_index, group in enumerate(groups):
        for state_index, events in enumerate((group.off_events, group.on_events)):
            ordered = sorted(events, key=lambda event: (event.dev_cost, event.event_id, event.code_index, event.direction))
            ordered = ordered[: problem["code_budget"]]
            expected_dev = [0.0 if state_index == 0 else group.scale_dev_cost]
            expected_audit = [0.0 if state_index == 0 else group.scale_audit_cost]
            for event in ordered:
                expected_dev.append(expected_dev[-1] + event.dev_cost)
                expected_audit.append(expected_audit[-1] + event.audit_cost)
            np.testing.assert_allclose(profiles[group_index][state_index].dev_prefix, expected_dev)
            np.testing.assert_allclose(profiles[group_index][state_index].audit_prefix, expected_audit)


def test_v17_adapter_event_ids_preserve_signed_custom_key_order_under_dev_tie() -> None:
    int64_min = int(np.iinfo(np.int64).min)
    int64_max = int(np.iinfo(np.int64).max)
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
        "dev_diag": np.ones((1, 3), dtype=np.float64),
        "dev_target": np.full((1, 3), 2.0, dtype=np.float64),
        "dev_cross": np.zeros((1, 3), dtype=np.float64),
        "audit_diag": np.ones((1, 3), dtype=np.float64),
        "audit_target": np.zeros((1, 3), dtype=np.float64),
        "audit_cross": np.zeros((1, 3), dtype=np.float64),
        "dev_state_residual": np.zeros((1, 2), dtype=np.float64),
        "audit_state_residual": np.zeros((1, 2), dtype=np.float64),
        "legal_minus": np.zeros((1, 3), dtype=np.bool_),
        "legal_plus": np.ones((1, 3), dtype=np.bool_),
        "event_order_keys": np.array([[[int64_max, int64_min, -1], [0, 1, 2]]], dtype=np.int64),
        "code_budget": 3,
        "scale_budget": 0,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    profile = _profiles(problem)[0][0]
    assert tuple(int(x) for x in profile.event_order_keys) == (int64_min, -1, int64_max)
    assert tuple(int(x) for x in profile.code_indices) == (1, 2, 0)

    groups = factorized_to_v17_fold_groups(**_source_kwargs(problem))
    off_events = groups[0].off_events
    assert len({event.event_id for event in off_events}) == len(off_events)
    ordered_events = sorted(off_events, key=lambda event: (event.dev_cost, event.event_id, event.code_index, event.direction))
    assert tuple(event.code_index for event in ordered_events) == (1, 2, 0)
    assert ordered_events[0].event_id.startswith("o00000000000000000000:")
    assert ordered_events[1].event_id.startswith("o09223372036854775807:")
    assert ordered_events[2].event_id.startswith("o18446744073709551615:")

    off_prefixes = [option for option in build_local_prefixes(groups[0], max_code_count=3) if option.scale_state == 0]
    assert tuple(off_prefixes[-1].code_indices) == tuple(int(x) for x in profile.code_indices)
    assert tuple(off_prefixes[-1].code_directions) == tuple(int(x) for x in profile.directions)
    for prefix_index, option in enumerate(off_prefixes):
        assert option.dev_cost == pytest.approx(float(profile.dev_prefix[prefix_index]))
        assert option.audit_cost == pytest.approx(float(profile.audit_prefix[prefix_index]))

    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=((0.0, 0.0, 0.0),),
    )
    assert validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(problem)) == cert


def test_direction_tie_keeps_minus_and_event_tie_uses_stable_order() -> None:
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
        "dev_diag": np.array([[2.0, 2.0]]),
        "dev_target": np.array([[0.0, 0.0]]),
        "dev_cross": np.array([[0.0, 0.0]]),
        "audit_diag": np.array([[2.0, 2.0]]),
        "audit_target": np.array([[0.0, 0.0]]),
        "audit_cross": np.array([[0.0, 0.0]]),
        "dev_state_residual": np.zeros((1, 2)),
        "audit_state_residual": np.zeros((1, 2)),
        "legal_minus": np.ones((1, 2), dtype=np.bool_),
        "legal_plus": np.ones((1, 2), dtype=np.bool_),
        "code_budget": 2,
        "scale_budget": 1,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    # Negative diagonal is an artificial CPU-only edge case that makes both
    # directions exactly tied and negative; strict replacement must keep -1.
    problem["dev_diag"] = np.array([[-2.0, -2.0]])
    profile = _profiles(problem)[0][0]
    assert tuple(profile.directions) == (-1, -1)
    assert tuple(profile.code_indices) == (0, 1)


def test_common_grid_v21_prefix_bound_is_not_below_v20_raw_relaxation() -> None:
    problem = _problem(808)
    point = (0.25, 0.5, 0.75)
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=(point,),
        chunk_group_size=2,
    )
    raw = v20.evaluate_fixed_multipliers(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        lambda_code=point[0],
        mu_scale=point[1],
        nu_audit=point[2],
        chunk_group_size=2,
    )
    assert cert.best_dual.raw_lower_bound >= raw.raw_lower_bound - 1e-9


def test_b_zero_reports_budget_cap_separately_and_keeps_zero_events() -> None:
    problem = _problem(44)
    problem["code_budget"] = 0
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=0,
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=((0.0, 0.0, 0.0),),
        improvement_epsilon=0.0,
    )
    assert cert.full_prefix_relevant_event_count == 0
    assert sum(sum(row) for row in cert.kept_event_count) == 0
    assert cert.suffix_certificate_reduction_count == 0
    assert cert.budget_cap_deterministic_reduction_count == cert.raw_negative_event_count


def test_nonzero_incumbent_prefix_cost_is_recomputed_and_kept() -> None:
    problem = _problem(222)
    profiles = _profiles(problem)
    target: tuple[int, int] | None = None
    for group_index, lanes in enumerate(profiles):
        if lanes[0].full_prefix_count > 0:
            target = (group_index, 0)
            break
    if target is None:
        pytest.skip("deterministic fixture has no off-state prefix event")
    group_index, state_index = target
    prefix = np.zeros((len(profiles), 2), dtype=np.int64)
    states = np.zeros((len(profiles), 2), dtype=np.bool_)
    states[:, 0] = True
    prefix[group_index, state_index] = 1
    frozen, inc_dev, inc_audit, threshold = _frozen_from_profile_prefix(problem, prefix, states)
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=threshold,
        frozen_incumbent=frozen,
        dual_grid=_dual_grid(),
    )
    assert cert.frozen_incumbent.incumbent_dev_cost == pytest.approx(inc_dev)
    assert cert.frozen_incumbent.incumbent_audit_cost == pytest.approx(inc_audit)
    assert cert.kept_event_count[group_index][state_index] >= 1


def test_incumbent_cost_tamper_is_rejected_even_if_resigned() -> None:
    problem = _problem(333)
    frozen = dataclasses.asdict(_frozen(problem))
    frozen["incumbent_dev_cost"] = 1e9
    with pytest.raises(ValueError, match="incumbent_dev_cost"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=frozen,
            dual_grid=_dual_grid(),
        )


def test_no_claim_when_no_suffix_reduction() -> None:
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
        "dev_diag": np.ones((1, 1), dtype=np.float64),
        "dev_target": np.zeros((1, 1), dtype=np.float64),
        "dev_cross": np.zeros((1, 1), dtype=np.float64),
        "audit_diag": np.ones((1, 1), dtype=np.float64),
        "audit_target": np.zeros((1, 1), dtype=np.float64),
        "audit_cross": np.zeros((1, 1), dtype=np.float64),
        "dev_state_residual": np.zeros((1, 2), dtype=np.float64),
        "audit_state_residual": np.zeros((1, 2), dtype=np.float64),
        "legal_minus": np.ones((1, 1), dtype=np.bool_),
        "legal_plus": np.ones((1, 1), dtype=np.bool_),
        "code_budget": 1,
        "scale_budget": 0,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=((0.0, 0.0, 0.0),),
        improvement_epsilon=0.0,
    )
    assert cert.decision == "no_claim_fallback"
    assert cert.suffix_certificate_reduction_count == 0


def test_certified_reduce_constructed_suffix_case() -> None:
    problem = {
        "scale_dev_costs": np.zeros((2, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((2, 2), dtype=np.float64),
        "dev_diag": np.array([[2.0], [0.2]]),
        "dev_target": np.array([[6.0], [1.0]]),
        "dev_cross": np.zeros((2, 1), dtype=np.float64),
        "audit_diag": np.ones((2, 1), dtype=np.float64),
        "audit_target": np.zeros((2, 1), dtype=np.float64),
        "audit_cross": np.zeros((2, 1), dtype=np.float64),
        "dev_state_residual": np.zeros((2, 2), dtype=np.float64),
        "audit_state_residual": np.zeros((2, 2), dtype=np.float64),
        "legal_minus": np.zeros((2, 1), dtype=np.bool_),
        "legal_plus": np.ones((2, 1), dtype=np.bool_),
        "code_budget": 1,
        "scale_budget": 0,
        "audit_threshold": 1.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    prefix = np.zeros((2, 2), dtype=np.int64)
    prefix[0, 0] = 1
    states = np.array([[True, False], [True, False]], dtype=np.bool_)
    frozen, _, _, threshold = _frozen_from_profile_prefix(problem, prefix, states)
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=1,
        scale_budget=0,
        audit_threshold=threshold,
        frozen_incumbent=frozen,
        dual_grid=((12.0, 0.0, 0.0),),
    )
    assert cert.decision == "certified_reduce"
    assert cert.suffix_certificate_reduction_count > 0
    assert cert.kept_event_count[0][0] >= 1


def test_early_bad_prefix_later_audit_repair_counterexample_is_not_pointwise_deleted() -> None:
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
        "dev_diag": np.array([[4.0, 4.0]]),
        "dev_target": np.array([[1.0, 1.0]]),
        "dev_cross": np.zeros((1, 2), dtype=np.float64),
        "audit_diag": np.array([[0.1, 10.0]]),
        "audit_target": np.array([[-10.0, 10.0]]),
        "audit_cross": np.zeros((1, 2), dtype=np.float64),
        "dev_state_residual": np.zeros((1, 2), dtype=np.float64),
        "audit_state_residual": np.zeros((1, 2), dtype=np.float64),
        "legal_minus": np.zeros((1, 2), dtype=np.bool_),
        "legal_plus": np.ones((1, 2), dtype=np.bool_),
        "code_budget": 2,
        "scale_budget": 0,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    # Prefix j=1 is audit-bad, j=2 repairs audit. The certificate may only cut
    # a suffix if every later prefix is also safely non-improving.
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=2,
        scale_budget=0,
        audit_threshold=0.0,
        frozen_incumbent=_frozen(problem),
        dual_grid=((0.0, 0.0, 1.0),),
        improvement_epsilon=0.0,
    )
    assert cert.kept_event_count[0][0] == cert.full_prefix_len[0][0]


def test_chunk_independence_float32_noncontiguous_and_qmin_qmax() -> None:
    problem = _problem(77, dtype=np.dtype(np.float32))
    for key in ("scale_dev_costs", "scale_audit_costs", "dev_diag", "dev_target", "dev_cross", "audit_diag", "audit_target", "audit_cross"):
        problem[key] = np.asfortranarray(problem[key])
    cert1 = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
        chunk_group_size=1,
    )
    cert2 = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
        chunk_group_size=99,
    )
    assert cert1.kept_event_count == cert2.kept_event_count
    legal = explicit_legal_mask(legal_minus=problem["legal_minus"], legal_plus=problem["legal_plus"])
    assert legal.shape[-1] == 2


def test_workspace_accounting_includes_sort_and_digest_transient_payloads() -> None:
    coordinate_count = 12
    code_budget = 8
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
        "dev_diag": np.ones((1, coordinate_count), dtype=np.float64),
        "dev_target": np.full((1, coordinate_count), 2.0, dtype=np.float64),
        "dev_cross": np.zeros((1, coordinate_count), dtype=np.float64),
        "audit_diag": np.ones((1, coordinate_count), dtype=np.float64),
        "audit_target": np.zeros((1, coordinate_count), dtype=np.float64),
        "audit_cross": np.zeros((1, coordinate_count), dtype=np.float64),
        "dev_state_residual": np.zeros((1, 2), dtype=np.float64),
        "audit_state_residual": np.zeros((1, 2), dtype=np.float64),
        "legal_minus": np.zeros((1, coordinate_count), dtype=np.bool_),
        "legal_plus": np.ones((1, coordinate_count), dtype=np.bool_),
        "code_budget": code_budget,
        "scale_budget": 0,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=code_budget,
        scale_budget=0,
        audit_threshold=0.0,
        frozen_incumbent=_frozen(problem),
        dual_grid=((0.0, 0.0, 0.0),),
    )
    intp = np.dtype(np.intp).itemsize
    expected_sort = coordinate_count * intp
    expected_sort += coordinate_count * (
        np.dtype(np.float64).itemsize
        + np.dtype(np.int64).itemsize
        + np.dtype(np.int64).itemsize
        + np.dtype(np.int8).itemsize
        + np.dtype(np.float64).itemsize
        + intp
    )
    expected_sort += code_budget * (
        np.dtype(np.float64).itemsize
        + np.dtype(np.float64).itemsize
        + np.dtype(np.int64).itemsize
        + np.dtype(np.int64).itemsize
        + np.dtype(np.int8).itemsize
    )
    assert cert.chunk_sort_workspace_bytes == expected_sort
    assert cert.chunk_sort_workspace_bytes > 0
    assert cert.profile_digest_payload_peak_bytes == _profile_digest_payload_peak(problem)
    assert cert.profile_digest_payload_peak_bytes > 0
    assert cert.suffix_digest_payload_peak_bytes > 0
    assert cert.chunk_peak_workspace_bytes >= max(
        cert.chunk_action_workspace_bytes
        + cert.chunk_best_event_workspace_bytes
        + cert.chunk_prefix_workspace_bytes
        + cert.chunk_sort_workspace_bytes
        + cert.profile_digest_payload_peak_bytes,
        cert.chunk_action_workspace_bytes
        + cert.chunk_best_event_workspace_bytes
        + cert.chunk_prefix_workspace_bytes
        + cert.chunk_sort_workspace_bytes
        + cert.chunk_suffix_workspace_bytes
        + cert.suffix_digest_payload_peak_bytes,
    )
    assert cert.auxiliary_persistent_bytes == cert.auxiliary_numeric_persistent_bytes + cert.hash_payload_bytes


def test_custom_event_order_keys_are_source_bound_and_validated() -> None:
    problem = _problem(909)
    group_count, coordinate_count = np.asarray(problem["dev_diag"]).shape
    custom_keys = (np.arange(group_count * 2 * coordinate_count, dtype=np.int64) + 1000).reshape(group_count, 2, coordinate_count)
    problem["event_order_keys"] = custom_keys
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
        chunk_group_size=2,
    )
    assert validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(problem)) == cert
    without_keys = dict(problem)
    without_keys.pop("event_order_keys")
    with pytest.raises(ValueError, match="source_problem_hash"):
        validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(without_keys))
    wrong_keys = dict(problem)
    wrong_keys["event_order_keys"] = custom_keys + 1
    with pytest.raises(ValueError, match="source_problem_hash"):
        validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(wrong_keys))


def test_event_order_keys_reject_duplicates_and_non_integer_values() -> None:
    problem = _problem(910)
    group_count, coordinate_count = np.asarray(problem["dev_diag"]).shape
    duplicate = np.arange(group_count * 2 * coordinate_count, dtype=np.int64).reshape(group_count, 2, coordinate_count)
    duplicate[0, 0, 0] = duplicate[-1, -1, -1]
    problem["event_order_keys"] = duplicate
    with pytest.raises(ValueError, match="globally unique"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=_frozen({key: value for key, value in problem.items() if key != "event_order_keys"}),
            dual_grid=((0.0, 0.0, 0.0),),
        )
    float_keys = dict(problem)
    float_keys["event_order_keys"] = duplicate.astype(np.float64)
    with pytest.raises(TypeError, match="integer"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(float_keys),
            code_budget=float_keys["code_budget"],
            scale_budget=float_keys["scale_budget"],
            audit_threshold=float_keys["audit_threshold"],
            frozen_incumbent=_frozen({key: value for key, value in float_keys.items() if key != "event_order_keys"}),
            dual_grid=((0.0, 0.0, 0.0),),
        )


def test_frozen_schema_rejects_integer_state_and_bool_prefix() -> None:
    problem = _problem(912)
    frozen = dataclasses.asdict(_frozen(problem))
    frozen["selected_state_mask"] = np.asarray(frozen["selected_state_mask"], dtype=np.int64)
    with pytest.raises(TypeError, match="bool"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=frozen,
            dual_grid=((0.0, 0.0, 0.0),),
        )
    frozen = dataclasses.asdict(_frozen(problem))
    frozen["incumbent_prefix_len"] = np.asarray(frozen["incumbent_prefix_len"], dtype=np.bool_)
    with pytest.raises(TypeError, match="integer"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=frozen,
            dual_grid=((0.0, 0.0, 0.0),),
        )


def test_nan_inf_dual_grid_schema_and_frozen_hash_tamper_rejected() -> None:
    problem = _problem(12)
    bad = dict(problem)
    bad["dev_diag"] = np.array(problem["dev_diag"], copy=True)
    bad["dev_diag"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(bad),
            code_budget=bad["code_budget"],
            scale_budget=bad["scale_budget"],
            audit_threshold=bad["audit_threshold"],
            frozen_incumbent=_frozen(problem),
            dual_grid=((0.0, 0.0, 0.0),),
        )
    with pytest.raises(TypeError, match="explicit tuple"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=_frozen(problem),
            dual_grid=[(0.0, 0.0, 0.0)],
        )
    with pytest.raises(ValueError, match="non-negative"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=_frozen(problem),
            dual_grid=((-1.0, 0.0, 0.0),),
        )
    frozen = dataclasses.asdict(_frozen(problem))
    frozen["event_support_digest"] = "c" * 64
    with pytest.raises(ValueError, match="event_support_digest"):
        solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=problem["code_budget"],
            scale_budget=problem["scale_budget"],
            audit_threshold=problem["audit_threshold"],
            frozen_incumbent=frozen,
            dual_grid=((0.0, 0.0, 0.0),),
        )


def test_certificate_tamper_rejected_even_if_hash_field_is_changed() -> None:
    problem = _problem(555)
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
    )
    payload = dataclasses.asdict(cert)
    payload["kept_event_count"] = tuple((0, 0) for _ in payload["kept_event_count"])
    with pytest.raises(ValueError):
        validate_prefix_exact_candidate_free_screening_certificate(payload, **_source_kwargs(problem))


def test_support_digest_helpers_are_canonical() -> None:
    prefix = np.array([[0, 1], [2, 0]], dtype=np.int64)
    states = np.array([[False, True], [True, False]], dtype=np.bool_)
    assert canonical_event_support_digest(prefix) == canonical_event_support_digest(prefix.tolist())
    assert canonical_scale_state_digest(states) == canonical_scale_state_digest(states.tolist())
