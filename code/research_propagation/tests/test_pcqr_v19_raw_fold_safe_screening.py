from __future__ import annotations

import dataclasses
import itertools
import math
import random
from typing import Any

import numpy as np
import pytest

import research_propagation.pcqr_v19_raw_fold_safe_screening as v19  # type: ignore[import-untyped]
from research_propagation.pcqr_v19_raw_fold_safe_screening import (  # type: ignore[import-untyped]
    _PackBitsStream,
    _certificate_hash,
    _decision_hash,
    pack_bool_mask,
    solve_raw_fold_safe_screening,
    unpack_bool_mask,
    validate_raw_fold_safe_screening_certificate,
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
        if dev < best:
            best = dev
        strict_improvers.append(tuple((item[0], item[1]) for item in combo))
    assert math.isfinite(best)
    return best, strict_improvers


def _incumbent(scale_dev: np.ndarray, scale_audit: np.ndarray) -> tuple[float, float]:
    return float(np.sum(scale_dev[:, 0])), float(np.sum(scale_audit[:, 0]))


def _random_problem(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, float]:
    rng = random.Random(seed)
    group_count = rng.randint(1, 4)
    coordinate_count = rng.randint(1, 3)
    direction_count = rng.randint(1, 3)
    scale_dev = np.zeros((group_count, 2), dtype=float)
    scale_audit = np.zeros((group_count, 2), dtype=float)
    code_dev = np.zeros((group_count, 2, coordinate_count, direction_count), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.zeros((group_count, 2, coordinate_count, direction_count), dtype=bool)
    for group_index in range(group_count):
        for state_index in range(2):
            scale_dev[group_index, state_index] = float(rng.randint(-3, 4))
            scale_audit[group_index, state_index] = float(rng.randint(-3, 4))
            for coordinate_index in range(coordinate_count):
                at_least_one = False
                for direction_index in range(direction_count):
                    is_legal = rng.random() < 0.65
                    legal[group_index, state_index, coordinate_index, direction_index] = is_legal
                    at_least_one = at_least_one or is_legal
                    code_dev[group_index, state_index, coordinate_index, direction_index] = float(rng.randint(-5, 5))
                    code_audit[group_index, state_index, coordinate_index, direction_index] = float(rng.randint(-4, 5))
                if not at_least_one and rng.random() < 0.35:
                    legal[group_index, state_index, coordinate_index, rng.randrange(direction_count)] = True
    code_budget = rng.randint(0, min(group_count * coordinate_count, 4))
    scale_budget = rng.randint(0, group_count)
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    audit_threshold = incumbent_audit + float(rng.randint(0, 5))
    return scale_dev, scale_audit, code_dev, code_audit, legal, code_budget, scale_budget, audit_threshold


@pytest.mark.parametrize("seed", range(240))
def test_random_bruteforce_lower_bound_skip_and_screening_safety(seed: int) -> None:
    scale_dev, scale_audit, code_dev, code_audit, legal, code_budget, scale_budget, audit_threshold = _random_problem(seed)
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    if incumbent_audit > audit_threshold:
        audit_threshold = incumbent_audit

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        subgradient_steps=6,
    )
    optimum, feasible = _bruteforce(
        scale_dev,
        scale_audit,
        code_dev,
        code_audit,
        legal,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )

    assert cert.best_dual.certified_lower_bound <= optimum + 1e-9
    if cert.decision == "certified_skip":
        assert optimum >= incumbent_dev - cert.improvement_epsilon - 1e-9

    state_mask = unpack_bool_mask(cert.strict_state_survivor_mask)
    action_mask = unpack_bool_mask(cert.strict_action_survivor_mask)
    for solution in feasible:
        dev = 0.0
        audit = 0.0
        code = 0
        scale = 0
        for group_index, (state_index, directions) in enumerate(solution):
            dev += float(scale_dev[group_index, state_index])
            audit += float(scale_audit[group_index, state_index])
            scale += int(state_index == 1)
            for coordinate_index, direction in enumerate(directions):
                if direction is None:
                    continue
                code += 1
                dev += float(code_dev[group_index, state_index, coordinate_index, direction])
                audit += float(code_audit[group_index, state_index, coordinate_index, direction])
        if code > code_budget or scale > scale_budget or audit > audit_threshold or dev >= incumbent_dev - cert.improvement_epsilon:
            continue
        for group_index, (state_index, directions) in enumerate(solution):
            assert state_mask[group_index, state_index]
            for coordinate_index, direction in enumerate(directions):
                if direction is not None:
                    assert action_mask[group_index, state_index, coordinate_index, direction]

    assert validate_raw_fold_safe_screening_certificate(
        dataclasses.asdict(cert),
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
    ) == cert


def test_zero_budgets_incumbent_only_can_certify_skip_and_screen_actions() -> None:
    scale_dev = np.array([[0.0, -10.0], [0.0, -10.0]])
    scale_audit = np.zeros((2, 2), dtype=float)
    code_dev = np.full((2, 2, 2, 2), -5.0)
    code_audit = np.zeros_like(code_dev)
    legal = np.ones_like(code_dev, dtype=bool)
    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=0,
        scale_budget=0,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        subgradient_steps=16,
    )

    optimum, _ = _bruteforce(
        scale_dev,
        scale_audit,
        code_dev,
        code_audit,
        legal,
        code_budget=0,
        scale_budget=0,
        audit_threshold=0.0,
    )
    assert optimum == pytest.approx(0.0)
    assert cert.decision in {"certified_skip", "survivor"}
    assert cert.best_dual.certified_lower_bound <= optimum + 1e-12
    assert not np.any(unpack_bool_mask(cert.strict_action_survivor_mask))


def test_audit_threshold_and_negative_audit_compensation() -> None:
    scale_dev = np.array([[0.0, 0.0], [0.0, 0.0]])
    scale_audit = np.zeros((2, 2), dtype=float)
    code_dev = np.zeros((2, 2, 1, 1), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.ones_like(code_dev, dtype=bool)
    code_dev[0, 0, 0, 0] = -8.0
    code_audit[0, 0, 0, 0] = 6.0
    code_dev[1, 0, 0, 0] = 1.0
    code_audit[1, 0, 0, 0] = -10.0

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=2,
        scale_budget=0,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        subgradient_steps=4,
    )
    optimum, _ = _bruteforce(
        scale_dev,
        scale_audit,
        code_dev,
        code_audit,
        legal,
        code_budget=2,
        scale_budget=0,
        audit_threshold=0.0,
    )

    assert optimum == pytest.approx(-7.0)
    assert cert.decision == "survivor"
    action_mask = unpack_bool_mask(cert.strict_action_survivor_mask)
    assert action_mask[0, 0, 0, 0]
    assert action_mask[1, 0, 0, 0]


def test_ties_remain_conservative_at_exact_cutoff() -> None:
    scale_dev = np.array([[0.0, 0.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.zeros((1, 2, 1, 2), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.array([[[[True, False]], [[False, True]]]])

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        improvement_epsilon=0.0,
        subgradient_steps=1,
    )

    assert cert.decision == "survivor"
    action_mask = unpack_bool_mask(cert.strict_action_survivor_mask)
    assert action_mask[0, 0, 0, 0]
    assert action_mask[0, 1, 0, 1]
    assert not action_mask[0, 0, 0, 1]


def test_ties_can_be_screened_with_positive_strict_improvement_margin() -> None:
    scale_dev = np.array([[0.0, 0.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.zeros((1, 2, 1, 2), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.array([[[[True, False]], [[False, True]]]])

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        improvement_epsilon=1e-9,
        subgradient_steps=1,
    )

    assert cert.decision == "certified_skip"
    action_mask = unpack_bool_mask(cert.strict_action_survivor_mask)
    assert not action_mask[0, 0, 0, 0]
    assert not action_mask[0, 1, 0, 1]


def test_illegal_forced_directions_are_never_survivors() -> None:
    scale_dev = np.array([[0.0, 0.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.array([[[[-3.0, -100.0]], [[-2.0, -100.0]]]])
    code_audit = np.zeros_like(code_dev)
    legal = np.array([[[[True, False]], [[True, False]]]])

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        subgradient_steps=2,
    )

    action_mask = unpack_bool_mask(cert.strict_action_survivor_mask)
    assert action_mask[0, 0, 0, 0]
    assert not action_mask[0, 0, 0, 1]


def test_rejects_bad_shapes_nonfinite_and_infeasible_incumbent_audit() -> None:
    scale_dev = np.array([[0.0, 0.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.zeros((1, 2, 1, 1), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.ones_like(code_dev, dtype=bool)
    kwargs: dict[str, Any] = {
        "scale_dev_costs": scale_dev,
        "scale_audit_costs": scale_audit,
        "code_dev_costs": code_dev,
        "code_audit_costs": code_audit,
        "legal_mask": legal,
        "code_budget": 1,
        "scale_budget": 1,
        "audit_threshold": 0.0,
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    bad_shape = dict(kwargs)
    bad_shape["scale_dev_costs"] = np.zeros((1, 3), dtype=float)
    with pytest.raises(ValueError, match="shape"):
        solve_raw_fold_safe_screening(**bad_shape)
    bad_finite = dict(kwargs)
    bad_finite["code_dev_costs"] = np.array([[[[math.nan]], [[0.0]]]])
    with pytest.raises(ValueError, match="finite"):
        solve_raw_fold_safe_screening(**bad_finite)
    bad_incumbent = dict(kwargs)
    bad_incumbent["incumbent_audit_cost"] = 1.0
    with pytest.raises(ValueError, match="incumbent_audit_cost"):
        solve_raw_fold_safe_screening(**bad_incumbent)

    tolerated = dict(kwargs)
    tolerated["incumbent_audit_cost"] = 0.5
    tolerated["audit_tolerance"] = 0.5
    assert solve_raw_fold_safe_screening(**tolerated).audit_tolerance == pytest.approx(0.5)


def test_adapter_keep_mask_preserves_incumbent_support_when_strict_screened() -> None:
    scale_dev = np.array([[0.0, 0.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.zeros((1, 2, 1, 1), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.ones_like(code_dev, dtype=bool)
    incumbent_state = np.array([[False, True]])
    incumbent_action = np.zeros_like(legal, dtype=bool)
    incumbent_action[0, 1, 0, 0] = True

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        incumbent_state_mask=incumbent_state,
        incumbent_action_mask=incumbent_action,
        improvement_epsilon=1e-9,
        subgradient_steps=1,
    )

    strict_state = unpack_bool_mask(cert.strict_state_survivor_mask)
    strict_action = unpack_bool_mask(cert.strict_action_survivor_mask)
    adapter_state = unpack_bool_mask(cert.adapter_state_keep_mask)
    adapter_action = unpack_bool_mask(cert.adapter_action_keep_mask)
    assert not strict_state[0, 1]
    assert not strict_action[0, 1, 0, 0]
    assert adapter_state[0, 1]
    assert adapter_action[0, 1, 0, 0]
    assert validate_raw_fold_safe_screening_certificate(
        dataclasses.asdict(cert),
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
    ) == cert


def test_large_fixture_forced_screening_uses_no_per_action_global_rescans() -> None:
    rng = np.random.default_rng(123)
    scale_dev = rng.normal(size=(16, 2))
    scale_audit = rng.normal(size=(16, 2))
    code_dev = rng.normal(size=(16, 2, 64, 4))
    code_audit = rng.normal(size=(16, 2, 64, 4))
    legal = rng.random(size=(16, 2, 64, 4)) > 0.2
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=8,
        scale_budget=4,
        audit_threshold=incumbent_audit + 10.0,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        subgradient_steps=2,
    )

    assert cert.dense_action_cell_count == code_dev.size
    assert cert.legal_forced_action_count == int(np.count_nonzero(legal))
    assert cert.dual_evaluation_count == 24
    assert cert.global_full_scan_count == cert.dual_evaluation_count + 1
    assert cert.dual_cell_visits == cert.dual_evaluation_count * code_dev.size
    assert cert.forced_cell_visits == code_dev.size
    assert cert.mask_payload_bytes < code_dev.size


def test_cross_chunk_equivalence_for_masks_and_decision() -> None:
    rng = np.random.default_rng(321)
    scale_dev = rng.normal(size=(5, 2))
    scale_audit = rng.normal(size=(5, 2))
    code_dev = rng.normal(size=(5, 2, 3, 2))
    code_audit = rng.normal(size=(5, 2, 3, 2))
    legal = rng.random(size=(5, 2, 3, 2)) > 0.25
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)

    cert_one = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=3,
        scale_budget=2,
        audit_threshold=incumbent_audit + 3.0,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        subgradient_steps=3,
        chunk_group_size=1,
    )
    cert_all = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=3,
        scale_budget=2,
        audit_threshold=incumbent_audit + 3.0,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        subgradient_steps=3,
        chunk_group_size=99,
    )

    assert cert_one.decision == cert_all.decision
    assert cert_one.best_dual.certified_lower_bound == pytest.approx(cert_all.best_dual.certified_lower_bound)
    np.testing.assert_array_equal(
        unpack_bool_mask(cert_one.strict_action_survivor_mask),
        unpack_bool_mask(cert_all.strict_action_survivor_mask),
    )
    np.testing.assert_array_equal(
        unpack_bool_mask(cert_one.adapter_action_keep_mask),
        unpack_bool_mask(cert_all.adapter_action_keep_mask),
    )


def test_float32_noncontiguous_input_copy_accounting_and_dtype_preserved() -> None:
    base_scale_dev = np.array([[0.0, -1.0], [0.0, 1.0], [0.0, -2.0]], dtype=np.float32)
    base_scale_audit = np.zeros_like(base_scale_dev)
    scale_dev = base_scale_dev[::-1]
    scale_audit = base_scale_audit[::-1]
    code_dev_base = np.zeros((3, 2, 2, 2), dtype=np.float32)
    code_audit_base = np.zeros_like(code_dev_base)
    legal_base = np.ones_like(code_dev_base, dtype=bool)
    code_dev = code_dev_base[::-1]
    code_audit = code_audit_base[::-1]
    legal = legal_base[::-1]
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)

    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=incumbent_audit,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        subgradient_steps=1,
        chunk_group_size=2,
    )

    expected_streamed = scale_dev.nbytes + scale_audit.nbytes + code_dev.nbytes + code_audit.nbytes + legal.nbytes
    assert cert.hash_input_bytes_streamed == expected_streamed
    assert cert.input_copy_bytes == expected_streamed
    assert "dtype_policy" in cert.theorem_contract


def test_solve_hashes_and_copies_inputs_once_for_noncontiguous_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    original_validate = v19._validate_problem
    original_array_digest = v19._array_digest
    calls = {"validate": 0, "array_digest": 0}

    def counted_validate(**kwargs: Any) -> Any:
        calls["validate"] += 1
        return original_validate(**kwargs)

    def counted_array_digest(array: np.ndarray) -> Any:
        calls["array_digest"] += 1
        return original_array_digest(array)

    monkeypatch.setattr(v19, "_validate_problem", counted_validate)
    monkeypatch.setattr(v19, "_array_digest", counted_array_digest)

    base_scale_dev = np.array([[0.0, -1.0], [0.0, 1.0], [0.0, -2.0]], dtype=np.float32)
    base_scale_audit = np.zeros_like(base_scale_dev)
    scale_dev = base_scale_dev[::-1]
    scale_audit = base_scale_audit[::-1]
    code_dev_base = np.zeros((3, 2, 2, 2), dtype=np.float32)
    code_audit_base = np.zeros_like(code_dev_base)
    legal_base = np.ones_like(code_dev_base, dtype=bool)
    code_dev = code_dev_base[::-1]
    code_audit = code_audit_base[::-1]
    legal = legal_base[::-1]
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=incumbent_audit,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        subgradient_steps=1,
        chunk_group_size=2,
    )

    expected_streamed = scale_dev.nbytes + scale_audit.nbytes + code_dev.nbytes + code_audit.nbytes + legal.nbytes
    assert calls == {"validate": 1, "array_digest": 5}
    assert cert.input_copy_bytes == expected_streamed
    assert cert.hash_input_bytes_streamed == expected_streamed


@pytest.mark.parametrize("seed", range(50))
def test_packbits_stream_matches_numpy_for_random_chunk_boundaries(seed: int) -> None:
    rng = np.random.default_rng(seed)
    shape = tuple(int(x) for x in rng.integers(1, 6, size=int(rng.integers(1, 5))))
    mask = rng.random(size=shape) > 0.5
    flat = mask.reshape(-1)
    stream = _PackBitsStream(shape)
    offset = 0
    while offset < flat.size:
        step = int(rng.integers(1, 17))
        stream.add(flat[offset : offset + step])
        offset += step
    observed = stream.finish()
    expected = pack_bool_mask(mask)
    assert observed == expected
    assert observed.packed_hex == np.packbits(flat, bitorder="little").tobytes().hex()
    np.testing.assert_array_equal(unpack_bool_mask(observed), mask)


def test_packbits_stream_large_mask_payload_is_linear_and_packed() -> None:
    rng = np.random.default_rng(999)
    mask = rng.random(size=(257, 263)) > 0.7
    stream = _PackBitsStream(tuple(int(x) for x in mask.shape))
    flat = mask.reshape(-1)
    for start in range(0, flat.size, 997):
        stream.add(flat[start : start + 997])
    compact = stream.finish()

    assert compact.true_count == int(np.count_nonzero(mask))
    assert len(bytes.fromhex(compact.packed_hex)) == math.ceil(mask.size / 8)
    np.testing.assert_array_equal(unpack_bool_mask(compact), mask)


def test_validator_rejects_incumbent_support_mask_tamper() -> None:
    scale_dev = np.array([[0.0, 0.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.zeros((1, 2, 1, 1), dtype=float)
    code_audit = np.zeros_like(code_dev)
    legal = np.ones_like(code_dev, dtype=bool)
    incumbent_action = np.zeros_like(legal, dtype=bool)
    incumbent_action[0, 1, 0, 0] = True
    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        incumbent_action_mask=incumbent_action,
        improvement_epsilon=1e-9,
        subgradient_steps=1,
    )
    payload = dataclasses.asdict(cert)
    payload["incumbent_action_support_mask"] = dataclasses.asdict(solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        improvement_epsilon=1e-9,
        subgradient_steps=1,
    ).incumbent_action_support_mask)
    with pytest.raises(ValueError, match="hash mismatch|independent rebuild"):
        validate_raw_fold_safe_screening_certificate(
            payload,
            scale_dev_costs=scale_dev,
            scale_audit_costs=scale_audit,
            code_dev_costs=code_dev,
            code_audit_costs=code_audit,
            legal_mask=legal,
        )


def test_validator_rejects_hash_tamper_resigned_payload_and_input_tamper() -> None:
    scale_dev = np.array([[0.0, -1.0]])
    scale_audit = np.zeros((1, 2), dtype=float)
    code_dev = np.array([[[[-2.0]], [[-3.0]]]])
    code_audit = np.zeros_like(code_dev)
    legal = np.ones_like(code_dev, dtype=bool)
    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=1,
        scale_budget=1,
        audit_threshold=0.0,
        incumbent_dev_cost=0.0,
        incumbent_audit_cost=0.0,
        subgradient_steps=2,
    )

    payload = dataclasses.asdict(cert)
    payload["incumbent_dev_cost"] = -999.0
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_raw_fold_safe_screening_certificate(
            payload,
            scale_dev_costs=scale_dev,
            scale_audit_costs=scale_audit,
            code_dev_costs=code_dev,
            code_audit_costs=code_audit,
            legal_mask=legal,
        )

    resigned = dataclasses.asdict(cert)
    resigned["reason"] = "forged"
    observed = dataclasses.replace(cert, reason="forged", decision_hash="", certificate_hash="")
    resigned["decision_hash"] = _decision_hash(observed)
    observed = dataclasses.replace(observed, decision_hash=str(resigned["decision_hash"]))
    resigned["certificate_hash"] = _certificate_hash(observed)
    with pytest.raises(ValueError, match="independent rebuild"):
        validate_raw_fold_safe_screening_certificate(
            resigned,
            scale_dev_costs=scale_dev,
            scale_audit_costs=scale_audit,
            code_dev_costs=code_dev,
            code_audit_costs=code_audit,
            legal_mask=legal,
        )

    tampered_code_dev = code_dev.copy()
    tampered_code_dev[0, 0, 0, 0] = -20.0
    with pytest.raises(ValueError, match="independent rebuild"):
        validate_raw_fold_safe_screening_certificate(
            dataclasses.asdict(cert),
            scale_dev_costs=scale_dev,
            scale_audit_costs=scale_audit,
            code_dev_costs=tampered_code_dev,
            code_audit_costs=code_audit,
            legal_mask=legal,
        )
