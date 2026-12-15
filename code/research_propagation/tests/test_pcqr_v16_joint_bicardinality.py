from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import random
from typing import Any

import pytest

from research_propagation.pcqr_v16_joint_bicardinality import (  # type: ignore[import-untyped]
    CodeEvent,
    GroupProblem,
    JointSelection,
    _certificate_hash,
    _prefix_options,
    _selection_from_options,
    _selection_hash,
    exact_dp,
    solve_joint_bicardinality,
    validate_joint_certificate,
)


def _e(event_id: str, cost: float, *, code_index: int | None = None, direction: int = 1) -> CodeEvent:
    if code_index is None:
        code_index = int.from_bytes(hashlib.sha256(event_id.encode("utf-8")).digest()[:8], "big")
    return CodeEvent(event_id=event_id, code_index=code_index, direction=direction, cost=cost)  # type: ignore[arg-type]


def _bruteforce(groups: tuple[GroupProblem, ...], *, code_budget: int, scale_budget: int) -> JointSelection:
    option_lists = tuple(_prefix_options(group) for group in groups)
    feasible = []
    for combo in itertools.product(*option_lists):
        code = sum(option.code_count for option in combo)
        scale = sum(option.scale_count for option in combo)
        if code <= code_budget and scale <= scale_budget:
            feasible.append(_selection_from_options(combo))
    assert feasible
    return min(
        feasible,
        key=lambda selection: (
            selection.objective,
            selection.code_count,
            selection.scale_count,
            selection.scale_group_ids,
            selection.event_ids,
        ),
    )


def test_synergy_trap_requires_joint_scale_code_decision() -> None:
    groups = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=2.0,
            off_events=(_e("g0/off/a", 1.0),),
            on_events=(_e("g0/on/a", -5.0),),
        ),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=1)

    assert cert.incumbent.objective == 0.0
    assert cert.dp_optimum.objective == -3.0
    assert cert.dp_optimum.scale_group_ids == ("g0",)
    assert cert.dp_optimum.event_ids == ("g0/on/a",)
    assert cert.theorem_contract["joint_objective_le_sequential_incumbent"] is True


@pytest.mark.parametrize("seed", range(8))
def test_exact_dp_matches_bruteforce_on_small_random_instances(seed: int) -> None:
    rng = random.Random(seed)
    groups = []
    for group_index in range(4):
        off_count = rng.randint(0, 3)
        on_count = rng.randint(0, 3)
        groups.append(
            GroupProblem(
                group_id=f"g{group_index}",
                scale_activation_cost=float(rng.randint(-2, 3)),
                off_events=tuple(_e(f"g{group_index}/off/{i}", float(rng.randint(-4, 5))) for i in range(off_count)),
                on_events=tuple(_e(f"g{group_index}/on/{i}", float(rng.randint(-4, 5))) for i in range(on_count)),
            )
        )
    group_tuple = tuple(groups)
    code_budget = rng.randint(0, 4)
    scale_budget = rng.randint(0, 3)

    cert = solve_joint_bicardinality(group_tuple, code_budget=code_budget, scale_budget=scale_budget)
    brute = _bruteforce(group_tuple, code_budget=code_budget, scale_budget=scale_budget)

    assert cert.dp_optimum == brute
    assert validate_joint_certificate(dataclasses.asdict(cert), group_tuple) == cert


def test_exhaustive_tiny_binary_cost_alignment() -> None:
    costs = (-1.0, 0.0, 2.0)
    for scale_cost, off_cost, on_cost in itertools.product(costs, repeat=3):
        groups = (
            GroupProblem(
                group_id="g0",
                scale_activation_cost=scale_cost,
                off_events=(_e("g0/off/0", off_cost),),
                on_events=(_e("g0/on/0", on_cost),),
            ),
            GroupProblem(
                group_id="g1",
                scale_activation_cost=-scale_cost,
                off_events=(_e("g1/off/0", on_cost),),
                on_events=(_e("g1/on/0", off_cost),),
            ),
        )
        for code_budget in (0, 1, 2):
            for scale_budget in (0, 1, 2):
                cert = solve_joint_bicardinality(groups, code_budget=code_budget, scale_budget=scale_budget)
                brute = _bruteforce(groups, code_budget=code_budget, scale_budget=scale_budget)
                assert cert.dp_optimum == brute


def test_safe_screening_deletes_decoy_but_preserves_original_optimum() -> None:
    groups = (
        GroupProblem(
            group_id="good",
            scale_activation_cost=0.0,
            off_events=(_e("good/off/win", -4.0),),
            on_events=(_e("good/on/noop", 10.0),),
        ),
        GroupProblem(
            group_id="decoy",
            scale_activation_cost=50.0,
            off_events=(_e("decoy/off/bad", 60.0),),
            on_events=(_e("decoy/on/worse", 70.0),),
        ),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=1)
    brute = _bruteforce(groups, code_budget=1, scale_budget=1)

    assert cert.screened_option_count > 0
    assert cert.dp_optimum == brute
    assert cert.dp_optimum.event_ids == ("good/off/win",)


def test_tie_breaking_is_stable_by_event_id_and_zero_route_is_available() -> None:
    groups = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=0.0,
            off_events=(_e("b", -1.0), _e("a", -1.0)),
            on_events=(),
        ),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=0)
    zero = solve_joint_bicardinality(groups, code_budget=0, scale_budget=0)

    assert cert.dp_optimum.event_ids == ("a",)
    assert zero.dp_optimum.objective == 0.0
    assert zero.dp_optimum.event_ids == ()
    assert zero.dp_optimum.scale_group_ids == ()


def test_code_and_scale_budget_boundaries() -> None:
    groups = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=-3.0,
            off_events=(_e("g0/off/code", -10.0),),
            on_events=(_e("g0/on/code", -20.0),),
        ),
    )

    no_scale = solve_joint_bicardinality(groups, code_budget=1, scale_budget=0)
    no_code = solve_joint_bicardinality(groups, code_budget=0, scale_budget=1)

    assert no_scale.dp_optimum.scale_group_ids == ()
    assert no_scale.dp_optimum.event_ids == ("g0/off/code",)
    assert no_scale.dp_optimum.objective == -10.0
    assert no_code.dp_optimum.scale_group_ids == ("g0",)
    assert no_code.dp_optimum.event_ids == ()
    assert no_code.dp_optimum.objective == -3.0


def test_selection_binds_physical_code_index_and_direction() -> None:
    groups = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=0.0,
            off_events=(_e("move", -2.0, code_index=17, direction=-1),),
            on_events=(),
        ),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=0)

    assert cert.dp_optimum.code_indices == (17,)
    assert cert.dp_optimum.code_directions == (-1,)


def test_rejects_duplicate_or_cross_group_physical_coordinates_and_bad_direction() -> None:
    duplicate = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=0.0,
            off_events=(
                _e("left", -1.0, code_index=4, direction=-1),
                _e("right", -2.0, code_index=4, direction=1),
            ),
            on_events=(),
        ),
    )
    with pytest.raises(ValueError, match="duplicate physical code coordinate"):
        solve_joint_bicardinality(duplicate, code_budget=1, scale_budget=0)

    cross_group = (
        GroupProblem("g0", 0.0, (_e("g0/e", -1.0, code_index=9),), ()),
        GroupProblem("g1", 0.0, (_e("g1/e", -1.0, code_index=9),), ()),
    )
    with pytest.raises(ValueError, match="multiple groups"):
        solve_joint_bicardinality(cross_group, code_budget=1, scale_budget=0)

    invalid_direction = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=0.0,
            off_events=(CodeEvent("bad", 0, 0, -1.0),),  # type: ignore[arg-type]
            on_events=(),
        ),
    )
    with pytest.raises(ValueError, match="direction"):
        solve_joint_bicardinality(invalid_direction, code_budget=1, scale_budget=0)


def test_profile_construction_is_truncated_at_global_code_budget() -> None:
    off_events = tuple(_e(f"off/e{i}", float(-i), code_index=i) for i in range(10))
    on_events = tuple(_e(f"on/e{i}", float(-i), code_index=i) for i in range(10))
    cert = solve_joint_bicardinality(
        (GroupProblem(group_id="g0", scale_activation_cost=0.0, off_events=off_events, on_events=on_events),),
        code_budget=2,
        scale_budget=0,
    )

    assert cert.total_option_count == 6


def test_exact_dp_elides_trivial_zero_groups_without_changing_selection_order() -> None:
    groups = tuple(
        GroupProblem(group_id=f"z{i:04d}", scale_activation_cost=10.0, off_events=(), on_events=())
        for i in range(1000)
    ) + (
        GroupProblem(
            group_id="active",
            scale_activation_cost=0.0,
            off_events=(_e("active/move", -1.0, code_index=5000),),
            on_events=(),
        ),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=0)

    assert cert.dp_optimum.event_ids == ("active/move",)
    assert len(cert.dp_optimum.option_ids) == len(groups)
    assert cert.complexity["trivial_zero_groups_elided_from_dp"] == 1000
    assert cert.complexity["active_dp_groups"] == 1


def test_exact_dp_accepts_equal_or_under_budget_not_exact_budget() -> None:
    groups = (
        GroupProblem(group_id="g0", scale_activation_cost=0.0, off_events=(_e("bad", 5.0),), on_events=()),
    )

    direct = exact_dp(tuple(_prefix_options(group) for group in groups), code_budget=1, scale_budget=0)

    assert direct.code_count == 0
    assert direct.objective == 0.0


def test_sub_femtoscale_objective_difference_is_not_treated_as_a_tie() -> None:
    groups = (
        GroupProblem(
            group_id="g0",
            scale_activation_cost=0.0,
            off_events=(_e("z_better", -4e-16), _e("a_worse", 0.0)),
            on_events=(),
        ),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=0)

    assert cert.dp_optimum.objective == -4e-16
    assert cert.dp_optimum.event_ids == ("z_better",)


def test_custom_screen_tolerance_is_bound_into_rebuild() -> None:
    groups = (
        GroupProblem(group_id="g0", scale_activation_cost=2.0, off_events=(_e("good", -3.0),), on_events=()),
    )

    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=0, screen_tol=0.125)

    assert cert.screen_tol == 0.125
    assert validate_joint_certificate(dataclasses.asdict(cert), groups) == cert


def test_validator_rejects_hash_tamper_and_resigned_payload_tamper() -> None:
    groups = (
        GroupProblem(group_id="g0", scale_activation_cost=1.0, off_events=(_e("g0/off/a", -2.0),), on_events=()),
    )
    cert = solve_joint_bicardinality(groups, code_budget=1, scale_budget=1)
    payload: dict[str, Any] = dataclasses.asdict(cert)
    payload["dp_optimum"]["objective"] = -123.0

    with pytest.raises(ValueError, match="selection hash mismatch|certificate hash mismatch"):
        validate_joint_certificate(payload, groups)

    resigned = dataclasses.asdict(cert)
    resigned["dp_optimum"]["objective"] = -123.0
    unsigned_selection = JointSelection(
        objective=float(resigned["dp_optimum"]["objective"]),
        code_count=int(resigned["dp_optimum"]["code_count"]),
        scale_count=int(resigned["dp_optimum"]["scale_count"]),
        scale_group_ids=tuple(resigned["dp_optimum"]["scale_group_ids"]),
        event_ids=tuple(resigned["dp_optimum"]["event_ids"]),
        code_indices=tuple(resigned["dp_optimum"]["code_indices"]),
        code_directions=tuple(resigned["dp_optimum"]["code_directions"]),
        option_ids=tuple(resigned["dp_optimum"]["option_ids"]),
        selection_hash="",
    )
    resigned["dp_optimum"]["selection_hash"] = _selection_hash(unsigned_selection)
    observed = dataclasses.replace(
        cert,
        dp_optimum=dataclasses.replace(unsigned_selection, selection_hash=resigned["dp_optimum"]["selection_hash"]),
        certificate_hash="",
    )
    resigned["certificate_hash"] = _certificate_hash(observed)

    with pytest.raises(ValueError, match="independent rebuild"):
        validate_joint_certificate(resigned, groups)


def test_rejects_non_finite_inputs() -> None:
    with pytest.raises(ValueError, match="finite"):
        solve_joint_bicardinality(
            (GroupProblem(group_id="g0", scale_activation_cost=math.inf, off_events=(), on_events=()),),
            code_budget=0,
            scale_budget=0,
        )
    with pytest.raises(ValueError, match="finite"):
        solve_joint_bicardinality(
            (
                GroupProblem(
                    group_id="g0",
                    scale_activation_cost=0.0,
                    off_events=(_e("bad", math.nan),),
                    on_events=(),
                ),
            ),
            code_budget=0,
            scale_budget=0,
        )
