from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import random
from typing import Any

import pytest

from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldGroup,
    FoldSelection,
    PhysicalEvent,
    _certificate_hash,
    _selection_hash,
    build_local_prefixes,
    selection_from_options,
    solve_fold_certified_projection,
    validate_fold_certificate,
)


def _e(
    event_id: str,
    dev_cost: float,
    audit_cost: float = 0.0,
    *,
    code_index: int | None = None,
    direction: int = 1,
) -> PhysicalEvent:
    if code_index is None:
        code_index = int.from_bytes(hashlib.sha256(event_id.encode("utf-8")).digest()[:8], "big")
    return PhysicalEvent(
        event_id=event_id,
        code_index=code_index,
        direction=direction,  # type: ignore[arg-type]
        dev_cost=dev_cost,
        audit_cost=audit_cost,
    )


def _bruteforce(
    groups: tuple[FoldGroup, ...],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> FoldSelection:
    option_lists = tuple(build_local_prefixes(group, max_code_count=code_budget) for group in groups)
    feasible = []
    for combo in itertools.product(*option_lists):
        selection = selection_from_options(combo)
        if (
            selection.code_count <= code_budget
            and selection.scale_count <= scale_budget
            and selection.audit_cost <= audit_threshold
        ):
            feasible.append(selection)
    assert feasible
    return min(
        feasible,
        key=lambda selection: (
            selection.dev_cost,
            selection.audit_cost,
            selection.code_count,
            selection.scale_count,
            selection.scale_group_ids,
            selection.event_ids,
        ),
    )


def test_audit_harmful_dev_optimum_is_rejected_by_fold_certificate() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("g0/on/harmful", -5.0, 100.0),),
        ),
    )

    cert = solve_fold_certified_projection(groups, code_budget=1, scale_budget=1)

    assert cert.incumbent.dev_cost == 0.0
    assert cert.incumbent.audit_cost == 0.0
    assert cert.status == "incumbent_fallback"
    assert cert.selected == cert.incumbent
    assert cert.selected.audit_cost <= cert.audit_threshold


def test_robust_scale_code_synergy_is_accepted_when_audit_safe() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("g0/on/win", -5.0, 0.0),),
        ),
    )

    cert = solve_fold_certified_projection(groups, code_budget=1, scale_budget=1)

    assert cert.status == "optimal"
    assert cert.selected.dev_cost == -3.0
    assert cert.selected.audit_cost == 0.0
    assert cert.selected.scale_group_ids == ("g0",)
    assert cert.selected.event_ids == ("g0/on/win",)


def test_no_robust_synergy_falls_back_to_incumbent() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("g0/on/too_weak", -1.0, 0.0),),
        ),
    )

    cert = solve_fold_certified_projection(groups, code_budget=1, scale_budget=1)

    assert cert.status == "incumbent_fallback"
    assert cert.fallback_reason == "no_strictly_better_certified_dev_solution"
    assert cert.selected == cert.incumbent


@pytest.mark.parametrize("seed", range(10))
def test_certified_dp_matches_bruteforce_on_small_random_instances(seed: int) -> None:
    rng = random.Random(seed)
    groups = []
    for group_index in range(4):
        off_count = rng.randint(0, 3)
        on_count = rng.randint(0, 3)
        groups.append(
            FoldGroup(
                group_id=f"g{group_index}",
                scale_dev_cost=float(rng.randint(-2, 3)),
                scale_audit_cost=float(rng.randint(-1, 3)),
                off_events=tuple(
                    _e(
                        f"g{group_index}/off/{i}",
                        float(rng.randint(-4, 5)),
                        float(rng.randint(-2, 5)),
                    )
                    for i in range(off_count)
                ),
                on_events=tuple(
                    _e(
                        f"g{group_index}/on/{i}",
                        float(rng.randint(-4, 5)),
                        float(rng.randint(-2, 5)),
                    )
                    for i in range(on_count)
                ),
            )
        )
    group_tuple = tuple(groups)
    code_budget = rng.randint(0, 4)
    scale_budget = rng.randint(0, 3)
    epsilon = float(rng.randint(0, 2))

    cert = solve_fold_certified_projection(
        group_tuple, code_budget=code_budget, scale_budget=scale_budget, audit_epsilon=epsilon
    )
    brute = _bruteforce(
        group_tuple,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=cert.audit_threshold,
    )
    expected = brute if brute.dev_cost < cert.incumbent.dev_cost - 1e-12 else cert.incumbent

    assert cert.selected == expected
    assert validate_fold_certificate(dataclasses.asdict(cert), group_tuple) == cert


def test_dominance_and_ties_prefer_lower_audit_then_event_id() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("b", -1.0, 0.0), _e("a", -1.0, 0.0)),
        ),
        FoldGroup(
            group_id="g1",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("audit_bad", -1.0, 1.0), _e("audit_good", -1.0, 0.0)),
        ),
    )

    cert = solve_fold_certified_projection(groups, code_budget=1, scale_budget=0, audit_epsilon=10.0)

    assert cert.selected.event_ids == ("a",)
    assert cert.selected.audit_cost == 0.0


def test_epsilon_boundary_controls_audit_feasibility() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("boundary", -5.0, 0.25),),
        ),
    )

    rejected = solve_fold_certified_projection(groups, code_budget=1, scale_budget=1, audit_epsilon=0.249)
    accepted = solve_fold_certified_projection(groups, code_budget=1, scale_budget=1, audit_epsilon=0.25)

    assert rejected.status == "incumbent_fallback"
    assert accepted.status == "optimal"
    assert accepted.selected.event_ids == ("boundary",)


def test_intermediate_audit_violation_can_be_repaired_by_later_negative_audit_option() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("early_synergy", -5.0, 10.0),),
        ),
        FoldGroup(
            group_id="g1",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("late_audit_repair", 1.0, -20.0),),
        ),
    )

    cert = solve_fold_certified_projection(groups, code_budget=2, scale_budget=1)

    assert cert.incumbent.dev_cost == 0.0
    assert cert.audit_threshold == 0.0
    assert cert.status == "optimal"
    assert cert.selected.dev_cost == -2.0
    assert cert.selected.audit_cost == -10.0
    assert cert.selected.event_ids == ("early_synergy", "late_audit_repair")


def test_code_and_scale_budget_zero_boundaries() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=-3.0,
            scale_audit_cost=0.0,
            off_events=(_e("off", -10.0, 0.0),),
            on_events=(_e("on", -20.0, 0.0),),
        ),
    )

    no_scale = solve_fold_certified_projection(groups, code_budget=1, scale_budget=0)
    no_code = solve_fold_certified_projection(groups, code_budget=0, scale_budget=1)

    assert no_scale.selected.scale_group_ids == ()
    assert no_scale.selected.event_ids == ("off",)
    assert no_code.selected.scale_group_ids == ("g0",)
    assert no_code.selected.event_ids == ()


def test_frontier_cap_fallback_returns_incumbent_not_approximation() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("candidate", -1.0, 1.0),),
        ),
    )

    cert = solve_fold_certified_projection(groups, code_budget=1, scale_budget=0, max_frontier_states=1)

    assert cert.status == "frontier_cap_fallback"
    assert cert.fallback_reason == "frontier_state_hard_cap_exceeded"
    assert cert.selected == cert.incumbent
    assert max(cert.frontier_counts) > cert.max_frontier_states


def test_physical_coordinate_and_direction_validation() -> None:
    ok = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("left", -1.0, 0.0, code_index=7, direction=-1),),
        ),
    )
    cert = solve_fold_certified_projection(ok, code_budget=1, scale_budget=0)
    assert cert.selected.code_indices == (7,)
    assert cert.selected.code_directions == (-1,)

    duplicate = (
        FoldGroup(
            "g0",
            0.0,
            0.0,
            (_e("x", -1.0, code_index=1), _e("y", -2.0, code_index=1)),
            (),
        ),
    )
    with pytest.raises(ValueError, match="duplicate physical code coordinate"):
        solve_fold_certified_projection(duplicate, code_budget=1, scale_budget=0)

    cross_group = (
        FoldGroup("g0", 0.0, 0.0, (_e("g0/x", -1.0, code_index=2),), ()),
        FoldGroup("g1", 0.0, 0.0, (_e("g1/x", -1.0, code_index=2),), ()),
    )
    with pytest.raises(ValueError, match="multiple groups"):
        solve_fold_certified_projection(cross_group, code_budget=1, scale_budget=0)

    with pytest.raises(ValueError, match="direction"):
        solve_fold_certified_projection(
            (FoldGroup("g0", 0.0, 0.0, (PhysicalEvent("bad", 0, 0, -1.0, 0.0),), ()),),  # type: ignore[arg-type]
            code_budget=1,
            scale_budget=0,
        )


def test_nonfinite_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        solve_fold_certified_projection((FoldGroup("g0", math.inf, 0.0, (), ()),), code_budget=0, scale_budget=0)
    with pytest.raises(ValueError, match="finite"):
        solve_fold_certified_projection(
            (FoldGroup("g0", 0.0, 0.0, (_e("bad", math.nan),), ()),),
            code_budget=0,
            scale_budget=0,
        )
    with pytest.raises(ValueError, match="finite"):
        solve_fold_certified_projection(
            (FoldGroup("g0", 0.0, 0.0, (_e("bad", -1.0, math.inf),), ()),),
            code_budget=0,
            scale_budget=0,
        )


def test_validator_rejects_hash_tamper_and_resigned_payload_tamper() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("win", -5.0, 0.0),),
        ),
    )
    cert = solve_fold_certified_projection(groups, code_budget=1, scale_budget=1)
    payload: dict[str, Any] = dataclasses.asdict(cert)
    payload["selected"]["dev_cost"] = -123.0

    with pytest.raises(ValueError, match="selection hash mismatch|certificate hash mismatch"):
        validate_fold_certificate(payload, groups)

    resigned = dataclasses.asdict(cert)
    resigned["selected"]["dev_cost"] = -123.0
    unsigned_selection = FoldSelection(
        dev_cost=float(resigned["selected"]["dev_cost"]),
        audit_cost=float(resigned["selected"]["audit_cost"]),
        code_count=int(resigned["selected"]["code_count"]),
        scale_count=int(resigned["selected"]["scale_count"]),
        scale_group_ids=tuple(resigned["selected"]["scale_group_ids"]),
        event_ids=tuple(resigned["selected"]["event_ids"]),
        code_indices=tuple(resigned["selected"]["code_indices"]),
        code_directions=tuple(resigned["selected"]["code_directions"]),
        option_ids=tuple(resigned["selected"]["option_ids"]),
        selection_hash="",
    )
    resigned["selected"]["selection_hash"] = _selection_hash(unsigned_selection)
    observed = dataclasses.replace(
        cert,
        selected=dataclasses.replace(unsigned_selection, selection_hash=resigned["selected"]["selection_hash"]),
        certificate_hash="",
    )
    resigned["certificate_hash"] = _certificate_hash(observed)

    with pytest.raises(ValueError, match="independent rebuild"):
        validate_fold_certificate(resigned, groups)
