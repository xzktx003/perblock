from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
from typing import Any

import numpy as np
import pytest

from research_propagation import pcqr_v19_raw_fold_safe_screening as v19  # type: ignore[import-untyped]
from research_propagation.pcqr_v20_factorized_anytime_screening import (  # type: ignore[import-untyped]
    _best_negative_events_for_chunk,
    _certificate_hash,
    _decision_hash,
    evaluate_fixed_multipliers,
    explicit_action_costs,
    explicit_legal_mask,
    pack_bool_mask,
    prefix_closed_event_keep_mask,
    solve_factorized_anytime_screening,
    unpack_bool_mask,
    validate_factorized_anytime_screening_certificate,
)


def _bruteforce(
    scale_dev: np.ndarray,
    scale_audit: np.ndarray,
    code_dev: np.ndarray,
    code_audit: np.ndarray,
    legal: np.ndarray,
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> tuple[float, list[tuple[tuple[int, tuple[int | None, ...]], ...]]]:
    group_count, _, coordinate_count, direction_count = code_dev.shape
    choices_by_group: list[list[tuple[int, tuple[int | None, ...], int, int, float, float]]] = []
    for group_index in range(group_count):
        group_choices = []
        for state_index in range(2):
            coord_choices: list[list[int | None]] = [[None] for _ in range(coordinate_count)]
            for coordinate_index in range(coordinate_count):
                for direction_index in range(direction_count):
                    if legal[group_index, state_index, coordinate_index, direction_index]:
                        coord_choices[coordinate_index].append(direction_index)
            for directions in itertools.product(*coord_choices):
                code_count = sum(direction is not None for direction in directions)
                scale_count = int(state_index == 1)
                dev = float(scale_dev[group_index, state_index])
                audit = float(scale_audit[group_index, state_index])
                for coordinate_index, direction in enumerate(directions):
                    if direction is None:
                        continue
                    dev += float(code_dev[group_index, state_index, coordinate_index, direction])
                    audit += float(code_audit[group_index, state_index, coordinate_index, direction])
                group_choices.append((state_index, tuple(directions), code_count, scale_count, dev, audit))
        choices_by_group.append(group_choices)

    best = math.inf
    strict_improvers: list[tuple[tuple[int, tuple[int | None, ...]], ...]] = []
    for combo in itertools.product(*choices_by_group):
        code = sum(item[2] for item in combo)
        scale = sum(item[3] for item in combo)
        audit = sum(item[5] for item in combo)
        if code > code_budget or scale > scale_budget or audit > audit_threshold:
            continue
        dev = sum(item[4] for item in combo)
        best = min(best, dev)
        strict_improvers.append(tuple((item[0], item[1]) for item in combo))
    assert math.isfinite(best)
    return best, strict_improvers


def _incumbent(scale_dev: np.ndarray, scale_audit: np.ndarray) -> tuple[float, float]:
    return float(np.sum(scale_dev[:, 0])), float(np.sum(scale_audit[:, 0]))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _random_factorized(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    group_count = int(rng.integers(1, 4))
    coordinate_count = int(rng.integers(1, 4))
    scale_dev = rng.integers(-3, 5, size=(group_count, 2)).astype(np.float64)
    scale_audit = rng.integers(-2, 4, size=(group_count, 2)).astype(np.float64)
    dev_diag = rng.integers(1, 7, size=(group_count, coordinate_count)).astype(np.float64)
    dev_target = rng.integers(-3, 4, size=(group_count, coordinate_count)).astype(np.float64) / 3.0
    dev_cross = rng.integers(-4, 5, size=(group_count, coordinate_count)).astype(np.float64) / 2.0
    audit_diag = rng.integers(1, 6, size=(group_count, coordinate_count)).astype(np.float64)
    audit_target = rng.integers(-2, 3, size=(group_count, coordinate_count)).astype(np.float64) / 2.0
    audit_cross = rng.integers(-3, 4, size=(group_count, coordinate_count)).astype(np.float64) / 2.0
    dev_state_residual = rng.integers(-4, 5, size=(group_count, 2)).astype(np.float64) / 2.0
    audit_state_residual = rng.integers(-5, 6, size=(group_count, 2)).astype(np.float64) / 3.0
    legal_minus = rng.random(size=(group_count, coordinate_count)) > 0.25
    legal_plus = rng.random(size=(group_count, coordinate_count)) > 0.25
    for group_index in range(group_count):
        for coordinate_index in range(coordinate_count):
            if not (legal_minus[group_index, coordinate_index] or legal_plus[group_index, coordinate_index]):
                legal_minus[group_index, coordinate_index] = True
    code_budget = int(rng.integers(0, group_count * coordinate_count + 1))
    scale_budget = int(rng.integers(0, group_count + 1))
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    audit_threshold = incumbent_audit + float(rng.integers(0, 6))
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
        "incumbent_dev_cost": incumbent_dev,
        "incumbent_audit_cost": incumbent_audit,
        "incumbent_selection_hash": _sha(f"selection-{seed}"),
        "incumbent_projected_step_hash": _sha(f"step-{seed}"),
    }


def _expanded(problem: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    legal = explicit_legal_mask(legal_minus=problem["legal_minus"], legal_plus=problem["legal_plus"])
    return dev, audit, legal


@pytest.mark.parametrize("seed", range(240))
def test_factorized_matches_explicit_v19_and_bruteforce_safety(seed: int) -> None:
    problem = _random_factorized(seed)
    code_dev, code_audit, legal = _expanded(problem)

    cert = solve_factorized_anytime_screening(**problem, subgradient_steps=4, chunk_group_size=2)
    raw = v19.solve_raw_fold_safe_screening(
        scale_dev_costs=problem["scale_dev_costs"],
        scale_audit_costs=problem["scale_audit_costs"],
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        incumbent_dev_cost=problem["incumbent_dev_cost"],
        incumbent_audit_cost=problem["incumbent_audit_cost"],
        subgradient_steps=4,
        chunk_group_size=2,
    )
    optimum, feasible = _bruteforce(
        problem["scale_dev_costs"],
        problem["scale_audit_costs"],
        code_dev,
        code_audit,
        legal,
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
    )

    assert cert.best_dual.raw_lower_bound == pytest.approx(raw.best_dual.raw_lower_bound)
    assert cert.best_dual.certified_lower_bound == pytest.approx(raw.best_dual.certified_lower_bound)
    assert cert.best_dual.active_code_count == raw.best_dual.active_code_count
    assert cert.best_dual.active_scale_count == raw.best_dual.active_scale_count
    assert (cert.decision == "certified_skip") == (raw.decision == "certified_skip")
    np.testing.assert_array_equal(
        unpack_bool_mask(cert.strict_state_survivor_mask),
        v19.unpack_bool_mask(raw.strict_state_survivor_mask),
    )
    np.testing.assert_array_equal(
        unpack_bool_mask(cert.strict_action_survivor_mask),
        v19.unpack_bool_mask(raw.strict_action_survivor_mask),
    )
    assert cert.best_dual.certified_lower_bound <= optimum + 1e-9
    if cert.decision == "certified_skip":
        assert optimum >= problem["incumbent_dev_cost"] - cert.improvement_epsilon - 1e-9

    state_mask = unpack_bool_mask(cert.strict_state_survivor_mask)
    action_mask = unpack_bool_mask(cert.strict_action_survivor_mask)
    false_state_deletions = 0
    false_action_deletions = 0
    for solution in feasible:
        dev = 0.0
        audit = 0.0
        code = 0
        scale = 0
        for group_index, (state_index, directions) in enumerate(solution):
            dev += float(problem["scale_dev_costs"][group_index, state_index])
            audit += float(problem["scale_audit_costs"][group_index, state_index])
            scale += int(state_index == 1)
            for coordinate_index, direction in enumerate(directions):
                if direction is None:
                    continue
                code += 1
                dev += float(code_dev[group_index, state_index, coordinate_index, direction])
                audit += float(code_audit[group_index, state_index, coordinate_index, direction])
        if code > problem["code_budget"] or scale > problem["scale_budget"] or audit > problem["audit_threshold"]:
            continue
        if dev >= problem["incumbent_dev_cost"] - cert.improvement_epsilon:
            continue
        for group_index, (state_index, directions) in enumerate(solution):
            false_state_deletions += int(not state_mask[group_index, state_index])
            for coordinate_index, direction in enumerate(directions):
                if direction is not None:
                    false_action_deletions += int(not action_mask[group_index, state_index, coordinate_index, direction])
    assert false_state_deletions == 0
    assert false_action_deletions == 0

    assert validate_factorized_anytime_screening_certificate(dataclasses.asdict(cert), **_validation_kwargs(problem)) == cert


def _validation_kwargs(problem: dict[str, Any]) -> dict[str, Any]:
    keys = (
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
    )
    return {key: problem[key] for key in keys}


def test_fixed_multiplier_evaluation_matches_v19_zero_schedule_dual() -> None:
    problem = _random_factorized(1001)
    code_dev, code_audit, legal = _expanded(problem)
    point = evaluate_fixed_multipliers(
        **_validation_kwargs(problem),
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        lambda_code=0.0,
        mu_scale=0.0,
        nu_audit=0.0,
        chunk_group_size=3,
    )
    raw = v19.solve_raw_fold_safe_screening(
        scale_dev_costs=problem["scale_dev_costs"],
        scale_audit_costs=problem["scale_audit_costs"],
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        incumbent_dev_cost=problem["incumbent_dev_cost"],
        incumbent_audit_cost=problem["incumbent_audit_cost"],
        subgradient_steps=0,
        chunk_group_size=3,
    )
    raw_problem = v19._validate_problem(
        scale_dev_costs=problem["scale_dev_costs"],
        scale_audit_costs=problem["scale_audit_costs"],
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
    )
    raw_summary = v19._evaluate_dual_streaming(
        raw_problem,
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
        lambda_code=0.0,
        mu_scale=0.0,
        nu_audit=0.0,
        evaluation_index=1,
        chunk_group_size=3,
    )
    assert point.raw_lower_bound == pytest.approx(raw_summary.raw_lower_bound)
    assert point.active_direction_hash == raw_summary.active_direction_hash
    assert point.raw_lower_bound <= raw.best_dual.raw_lower_bound + 1e-9


def test_direction_formula_qmin_qmax_and_ties() -> None:
    diag = np.array([[4.0, 2.0]])
    target = np.array([[0.5, -1.0]])
    cross = np.array([[3.0, -2.0]])
    residual = np.array([[1.0, -1.0]])
    costs = explicit_action_costs(diag=diag, target=target, cross=cross, state_residual=residual)
    assert costs[0, 0, 0, 0] == pytest.approx(1.0)
    assert costs[0, 0, 0, 1] == pytest.approx(3.0)
    assert costs[0, 1, 1, 0] == pytest.approx(-3.0)
    assert costs[0, 1, 1, 1] == pytest.approx(5.0)
    assert float(costs.min()) == pytest.approx(-3.0)
    assert float(costs.max()) == pytest.approx(7.0)


def test_best_negative_event_equal_direction_cost_keeps_minus_even_when_plus_key_is_smaller() -> None:
    code_dev = np.array([[[[-1.0, -1.0]]]])
    legal = np.ones_like(code_dev, dtype=bool)
    order_keys = np.array([[[99]]], dtype=np.int64)
    best_cost, best_key, best_direction, valid = _best_negative_events_for_chunk(
        code_dev=code_dev,
        legal=legal,
        order_keys=order_keys,
    )

    assert bool(valid[0, 0, 0])
    assert best_cost[0, 0, 0] == pytest.approx(-1.0)
    assert best_key[0, 0, 0] == 99
    assert best_direction[0, 0, 0] == 0


def test_negative_audit_compensation_and_chunk_boundary() -> None:
    problem = _random_factorized(7)
    problem["scale_dev_costs"] = np.zeros((3, 2), dtype=float)
    problem["scale_audit_costs"] = np.zeros((3, 2), dtype=float)
    problem["dev_diag"] = np.ones((3, 2), dtype=float)
    problem["dev_target"] = np.zeros((3, 2), dtype=float)
    problem["dev_cross"] = np.array([[-8.0, 1.0], [1.0, 1.0], [1.0, -6.0]])
    problem["audit_diag"] = np.ones((3, 2), dtype=float)
    problem["audit_target"] = np.zeros((3, 2), dtype=float)
    problem["audit_cross"] = np.array([[8.0, -12.0], [-5.0, 1.0], [1.0, -8.0]])
    problem["dev_state_residual"] = np.ones((3, 2), dtype=float)
    problem["audit_state_residual"] = np.array([[1.0, 2.0], [0.5, 1.5], [2.0, 0.25]], dtype=float)
    problem["legal_minus"] = np.ones((3, 2), dtype=bool)
    problem["legal_plus"] = np.ones((3, 2), dtype=bool)
    problem["code_budget"] = 3
    problem["scale_budget"] = 0
    problem["audit_threshold"] = 0.0
    problem["incumbent_dev_cost"] = 0.0
    problem["incumbent_audit_cost"] = 0.0
    one = solve_factorized_anytime_screening(**problem, subgradient_steps=3, chunk_group_size=1)
    all_groups = solve_factorized_anytime_screening(**problem, subgradient_steps=3, chunk_group_size=99)
    np.testing.assert_array_equal(
        unpack_bool_mask(one.strict_action_survivor_mask),
        unpack_bool_mask(all_groups.strict_action_survivor_mask),
    )
    assert one.decision == all_groups.decision


def test_no_claim_fallback_when_bounded_screening_keeps_everything() -> None:
    cert = solve_factorized_anytime_screening(
        scale_dev_costs=np.zeros((1, 2)),
        scale_audit_costs=np.zeros((1, 2)),
        dev_diag=np.zeros((1, 1)),
        dev_target=np.zeros((1, 1)),
        dev_cross=np.ones((1, 1)),
        audit_diag=np.zeros((1, 1)),
        audit_target=np.zeros((1, 1)),
        audit_cross=np.zeros((1, 1)),
        dev_state_residual=np.ones((1, 2)),
        audit_state_residual=np.ones((1, 2)),
        legal_minus=np.zeros((1, 1), dtype=bool),
        legal_plus=np.ones((1, 1), dtype=bool),
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=10.0,
        incumbent_audit_cost=0.0,
        incumbent_selection_hash=_sha("dummy-selection-hash"),
        incumbent_projected_step_hash=_sha("dummy-step-hash"),
        subgradient_steps=0,
    )

    assert cert.decision == "no_claim_fallback"
    assert cert.incumbent_selection_hash == _sha("dummy-selection-hash")
    assert cert.incumbent_projected_step_hash == _sha("dummy-step-hash")
    assert cert.adapter_screened_state_count == 0
    assert cert.adapter_screened_action_count == 0
    assert cert.prefix_screened_event_count == 0
    assert validate_factorized_anytime_screening_certificate(
        dataclasses.asdict(cert),
        scale_dev_costs=np.zeros((1, 2)),
        scale_audit_costs=np.zeros((1, 2)),
        dev_diag=np.zeros((1, 1)),
        dev_target=np.zeros((1, 1)),
        dev_cross=np.ones((1, 1)),
        audit_diag=np.zeros((1, 1)),
        audit_target=np.zeros((1, 1)),
        audit_cross=np.zeros((1, 1)),
        dev_state_residual=np.ones((1, 2)),
        audit_state_residual=np.ones((1, 2)),
        legal_minus=np.zeros((1, 1), dtype=bool),
        legal_plus=np.ones((1, 1), dtype=bool),
    ) == cert


def test_certified_reduce_requires_real_prefix_event_reduction_not_raw_action_screening_only() -> None:
    action_only = solve_factorized_anytime_screening(
        scale_dev_costs=np.zeros((1, 2)),
        scale_audit_costs=np.zeros((1, 2)),
        dev_diag=np.zeros((1, 1)),
        dev_target=np.zeros((1, 1)),
        dev_cross=np.ones((1, 1)),
        audit_diag=np.zeros((1, 1)),
        audit_target=np.zeros((1, 1)),
        audit_cross=np.zeros((1, 1)),
        dev_state_residual=np.ones((1, 2)),
        audit_state_residual=np.ones((1, 2)),
        legal_minus=np.zeros((1, 1), dtype=bool),
        legal_plus=np.ones((1, 1), dtype=bool),
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.1,
        incumbent_audit_cost=0.0,
        incumbent_selection_hash=_sha("action-only-selection"),
        incumbent_projected_step_hash=_sha("action-only-step"),
        subgradient_steps=0,
    )
    assert action_only.adapter_screened_action_count > 0
    assert action_only.prefix_screened_event_count == 0
    assert action_only.decision == "no_claim_fallback"

    prefix_reduce = solve_factorized_anytime_screening(**_random_factorized(2), subgradient_steps=1)
    assert prefix_reduce.prefix_screened_event_count > 0
    assert prefix_reduce.decision == "certified_reduce"


def test_default_dual_budget_is_small_fixed_sixteen_evaluations() -> None:
    problem = _random_factorized(2026)
    cert = solve_factorized_anytime_screening(**problem, chunk_group_size=2)

    assert cert.max_dual_evaluations == 16
    assert cert.dual_evaluation_count == 16
    assert cert.dual_bound_pass_count == 16
    assert cert.total_input_pass_count == 20
    assert cert.global_full_scan_count == cert.total_input_pass_count

    with pytest.raises(ValueError, match="bounded-search limit"):
        solve_factorized_anytime_screening(**problem, max_dual_evaluations=144)


def _incumbent_prefix_problem() -> dict[str, Any]:
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=float),
        "scale_audit_costs": np.zeros((1, 2), dtype=float),
        "dev_diag": np.zeros((1, 3), dtype=float),
        "dev_target": np.zeros((1, 3), dtype=float),
        "dev_cross": np.array([[3.0, 2.0, 1.0]], dtype=float),
        "audit_diag": np.zeros((1, 3), dtype=float),
        "audit_target": np.zeros((1, 3), dtype=float),
        "audit_cross": np.zeros((1, 3), dtype=float),
        "dev_state_residual": np.ones((1, 2), dtype=float),
        "audit_state_residual": np.ones((1, 2), dtype=float),
        "legal_minus": np.ones((1, 3), dtype=bool),
        "legal_plus": np.ones((1, 3), dtype=bool),
        "code_budget": 2,
        "scale_budget": 0,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
        "incumbent_selection_hash": _sha("prefix-selection"),
        "incumbent_projected_step_hash": _sha("prefix-step"),
        "subgradient_steps": 0,
    }
    return problem


def test_incumbent_prefix_contract_accepts_legal_best_prefix() -> None:
    problem = _incumbent_prefix_problem()
    action = np.zeros((1, 2, 3, 2), dtype=bool)
    action[0, 0, 0, 0] = True
    action[0, 0, 1, 0] = True
    cert = solve_factorized_anytime_screening(**problem, incumbent_action_mask=action)

    assert cert.incumbent_action_support_count == 2
    assert cert.prefix_event_keep_count >= 2
    assert validate_factorized_anytime_screening_certificate(dataclasses.asdict(cert), **_validation_kwargs(problem)) == cert


def test_incumbent_prefix_contract_rejects_double_direction_nonbest_and_late_only() -> None:
    problem = _incumbent_prefix_problem()
    double_direction = np.zeros((1, 2, 3, 2), dtype=bool)
    double_direction[0, 0, 0, :] = True
    with pytest.raises(ValueError, match="multiple directions"):
        solve_factorized_anytime_screening(**problem, incumbent_action_mask=double_direction)

    nonbest = np.zeros((1, 2, 3, 2), dtype=bool)
    nonbest[0, 0, 0, 1] = True
    with pytest.raises(ValueError, match="dev-best"):
        solve_factorized_anytime_screening(**problem, incumbent_action_mask=nonbest)

    late_only = np.zeros((1, 2, 3, 2), dtype=bool)
    late_only[0, 0, 1, 0] = True
    with pytest.raises(ValueError, match="prefix"):
        solve_factorized_anytime_screening(**problem, incumbent_action_mask=late_only)


def test_event_order_keys_are_strict_integer_unique_and_bound_to_certificate_identity() -> None:
    problem = _random_factorized(303)
    group_count = int(problem["scale_dev_costs"].shape[0])
    coordinate_count = int(problem["dev_diag"].shape[1])
    default_keys = np.arange(group_count * 2 * coordinate_count, dtype=np.int64).reshape(group_count, 2, coordinate_count)
    custom_keys = default_keys + 1000
    cert_default = solve_factorized_anytime_screening(**problem, event_order_keys=default_keys)
    cert_custom = solve_factorized_anytime_screening(**problem, event_order_keys=custom_keys)

    assert cert_default.event_order_key_hash != cert_custom.event_order_key_hash
    assert cert_default.problem_hash != cert_custom.problem_hash
    assert validate_factorized_anytime_screening_certificate(
        dataclasses.asdict(cert_custom),
        **_validation_kwargs(problem),
        event_order_keys=custom_keys,
    ) == cert_custom
    with pytest.raises(ValueError, match="independent rebuild"):
        validate_factorized_anytime_screening_certificate(dataclasses.asdict(cert_custom), **_validation_kwargs(problem))
    with pytest.raises(ValueError, match="independent rebuild"):
        validate_factorized_anytime_screening_certificate(
            dataclasses.asdict(cert_custom),
            **_validation_kwargs(problem),
            event_order_keys=default_keys,
        )

    with pytest.raises(ValueError, match="integer dtype"):
        solve_factorized_anytime_screening(**problem, event_order_keys=custom_keys.astype(float))
    with pytest.raises(ValueError, match="integer dtype"):
        solve_factorized_anytime_screening(**problem, event_order_keys=custom_keys.astype(bool))
    duplicate = custom_keys.copy()
    duplicate.flat[-1] = duplicate.flat[0]
    with pytest.raises(ValueError, match="globally unique"):
        solve_factorized_anytime_screening(**problem, event_order_keys=duplicate)


def test_float32_noncontiguous_copy_accounting_and_large_fixture_no_full_fields() -> None:
    rng = np.random.default_rng(123)
    problem: dict[str, Any] = {
        "scale_dev_costs": rng.normal(size=(18, 2)).astype(np.float32)[::-1],
        "scale_audit_costs": rng.normal(size=(18, 2)).astype(np.float32)[::-1],
        "dev_diag": rng.normal(size=(18, 80)).astype(np.float32)[::-1],
        "dev_target": rng.normal(size=(18, 80)).astype(np.float32)[::-1],
        "dev_cross": rng.normal(size=(18, 80)).astype(np.float32)[::-1],
        "audit_diag": rng.normal(size=(18, 80)).astype(np.float32)[::-1],
        "audit_target": rng.normal(size=(18, 80)).astype(np.float32)[::-1],
        "audit_cross": rng.normal(size=(18, 80)).astype(np.float32)[::-1],
        "dev_state_residual": rng.normal(size=(18, 2)).astype(np.float32)[::-1],
        "audit_state_residual": rng.normal(size=(18, 2)).astype(np.float32)[::-1],
        "legal_minus": (rng.random(size=(18, 80)) > 0.2)[::-1],
        "legal_plus": (rng.random(size=(18, 80)) > 0.2)[::-1],
    }
    incumbent_dev, incumbent_audit = _incumbent(problem["scale_dev_costs"], problem["scale_audit_costs"])
    cert = solve_factorized_anytime_screening(
        **problem,
        code_budget=12,
        scale_budget=4,
        audit_threshold=incumbent_audit + 10.0,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        incumbent_selection_hash=_sha("large-selection"),
        incumbent_projected_step_hash=_sha("large-step"),
        subgradient_steps=2,
        chunk_group_size=5,
    )
    payload = dataclasses.asdict(cert)
    assert cert.direction_count == 2
    assert cert.dual_evaluation_count == 24
    assert cert.global_full_scan_count == cert.total_input_pass_count
    assert cert.dual_cell_visits == cert.dual_evaluation_count * cert.dense_action_cell_count
    assert cert.forced_cell_visits == cert.dense_action_cell_count
    assert cert.source_tensor_bytes == sum(np.asarray(value).nbytes for value in problem.values())
    assert cert.hash_input_bytes_streamed == cert.source_tensor_bytes
    assert cert.input_copy_bytes == cert.source_tensor_bytes
    assert cert.avoided_explicit_action_bytes > 0
    assert cert.source_reused_bytes == cert.source_tensor_bytes
    assert cert.auxiliary_persistent_bytes == cert.event_identity_payload_bytes + cert.auxiliary_mask_bytes
    assert cert.net_new_bytes_saved == cert.avoided_explicit_action_bytes - cert.auxiliary_persistent_bytes
    assert (
        cert.net_tensor_bytes_saved
        == cert.avoided_explicit_action_bytes - cert.source_tensor_bytes - cert.auxiliary_persistent_bytes
    )
    assert cert.warm_start_span_pass_count == 1
    assert cert.dual_bound_pass_count == cert.dual_evaluation_count
    assert cert.forced_pass_count == 1
    assert cert.hash_input_pass_count == 1
    assert cert.prefix_closure_pass_count == 1
    assert cert.total_input_pass_count == cert.dual_evaluation_count + 4
    assert cert.mask_payload_bytes < cert.dense_action_cell_count
    assert "code_dev_costs" not in payload
    assert "code_audit_costs" not in payload
    assert not any("explicit_tensor" in key for key in payload)


def test_prefix_closed_event_keep_mask_blocks_late_only_route() -> None:
    costs = np.array(
        [
            [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
            [[1.0, 1.0, 2.0], [1.0, 2.0, 3.0]],
        ]
    )
    order_keys = np.array(
        [
            [[0, 1, 2], [3, 4, 5]],
            [[6, 7, 8], [9, 10, 11]],
        ],
        dtype=np.int64,
    )
    directions = np.zeros_like(order_keys, dtype=np.int8)
    survivors = np.array(
        [
            [[False, True, True], [True, True, True]],
            [[True, False, True], [True, False, True]],
        ]
    )
    keep = prefix_closed_event_keep_mask(
        best_dev_costs=costs,
        best_event_order_keys=order_keys,
        best_event_directions=directions,
        event_survivor_mask=survivors,
    )
    np.testing.assert_array_equal(keep[0, 0], np.array([False, False, False]))
    np.testing.assert_array_equal(keep[0, 1], np.array([True, True, True]))
    np.testing.assert_array_equal(keep[1, 0], np.array([True, False, False]))
    np.testing.assert_array_equal(keep[1, 1], np.array([True, False, False]))

    all_survive = prefix_closed_event_keep_mask(
        best_dev_costs=costs,
        best_event_order_keys=order_keys,
        best_event_directions=directions,
        event_survivor_mask=np.ones_like(survivors, dtype=bool),
    )
    assert bool(np.all(all_survive))


def test_rejects_bad_shapes_nonfinite_illegal_incumbent_and_tamper() -> None:
    problem = _random_factorized(13)
    bad = dict(problem)
    bad["dev_diag"] = np.zeros((1, 1, 1), dtype=float)
    with pytest.raises(ValueError, match="rank"):
        solve_factorized_anytime_screening(**bad)

    bad = dict(problem)
    bad["dev_cross"] = np.array(problem["dev_cross"], copy=True)
    bad["dev_cross"][0, 0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        solve_factorized_anytime_screening(**bad)

    _, _, legal = _expanded(problem)
    incumbent_action = np.zeros_like(legal, dtype=bool)
    illegal_index = np.argwhere(~legal)
    if illegal_index.size:
        incumbent_action[tuple(illegal_index[0])] = True
        bad = dict(problem)
        bad["incumbent_action_mask"] = incumbent_action
        with pytest.raises(ValueError, match="illegal"):
            solve_factorized_anytime_screening(**bad)

    cert = solve_factorized_anytime_screening(**problem, subgradient_steps=1)
    payload = dataclasses.asdict(cert)
    payload["incumbent_dev_cost"] = -999.0
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_factorized_anytime_screening_certificate(payload, **_validation_kwargs(problem))

    for field, value in (
        ("decision", "no_claim_fallback" if cert.decision != "no_claim_fallback" else "certified_reduce"),
        ("incumbent_selection_hash", "tampered-selection"),
        ("incumbent_projected_step_hash", "tampered-step"),
        ("prefix_screened_event_count", cert.prefix_screened_event_count + 1),
        ("total_input_pass_count", cert.total_input_pass_count + 1),
        ("source_tensor_bytes", cert.source_tensor_bytes + 1),
    ):
        tampered = dataclasses.asdict(cert)
        tampered[field] = value
        with pytest.raises(ValueError, match="hash mismatch|pass_count|canonical|accounting|certified_reduce|no_claim"):
            validate_factorized_anytime_screening_certificate(tampered, **_validation_kwargs(problem))

    tampered_prefix = dataclasses.asdict(cert)
    prefix_mask = unpack_bool_mask(cert.prefix_event_keep_mask)
    prefix_mask.flat[0] = not bool(prefix_mask.flat[0])
    tampered_prefix["prefix_event_keep_mask"] = dataclasses.asdict(pack_bool_mask(prefix_mask))
    with pytest.raises(ValueError, match="hash mismatch|independent rebuild"):
        validate_factorized_anytime_screening_certificate(tampered_prefix, **_validation_kwargs(problem))

    resigned = dataclasses.asdict(cert)
    resigned["reason"] = "forged"
    observed = dataclasses.replace(cert, reason="forged", decision_hash="", certificate_hash="")
    resigned["decision_hash"] = _decision_hash(observed)
    observed = dataclasses.replace(observed, decision_hash=str(resigned["decision_hash"]))
    resigned["certificate_hash"] = _certificate_hash(observed)
    with pytest.raises(ValueError, match="independent rebuild"):
        validate_factorized_anytime_screening_certificate(resigned, **_validation_kwargs(problem))

    missing_hash = dict(problem)
    missing_hash.pop("incumbent_selection_hash")
    with pytest.raises(ValueError, match="must be provided"):
        solve_factorized_anytime_screening(**missing_hash)

    bad_hash = dict(problem)
    bad_hash["incumbent_selection_hash"] = "A" * 64
    with pytest.raises(ValueError, match="canonical"):
        solve_factorized_anytime_screening(**bad_hash)

    empty_c = dict(problem)
    for key in ("dev_diag", "dev_target", "dev_cross", "audit_diag", "audit_target", "audit_cross", "legal_minus", "legal_plus"):
        empty_c[key] = np.zeros((1, 0), dtype=bool if key.startswith("legal") else float)
    with pytest.raises(ValueError, match="non-empty"):
        solve_factorized_anytime_screening(**empty_c)

    bad_state = dict(problem)
    bad_state["incumbent_state_mask"] = np.ones_like(problem["scale_dev_costs"], dtype=bool)
    with pytest.raises(ValueError, match="exactly one"):
        solve_factorized_anytime_screening(**bad_state)

    bad_action = dict(problem)
    _, _, legal = _expanded(problem)
    selected = np.zeros_like(legal, dtype=bool)
    selected[0, 1, 0, 0] = bool(legal[0, 1, 0, 0])
    if selected[0, 1, 0, 0]:
        bad_action["incumbent_action_mask"] = selected
        with pytest.raises(ValueError, match="incumbent state"):
            solve_factorized_anytime_screening(**bad_action)
