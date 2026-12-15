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
    build_local_prefixes,
    selection_from_options,
)
from research_propagation.pcqr_v18_fold_dominance_precertificate import (  # type: ignore[import-untyped]
    _certificate_hash,
    _decision_hash,
    solve_fold_dominance_precertificate,
    validate_fold_dominance_precertificate,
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


def _bruteforce_best(
    groups: tuple[FoldGroup, ...],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> FoldSelection:
    option_lists = tuple(build_local_prefixes(group, max_code_count=code_budget) for group in groups)
    feasible: list[FoldSelection] = []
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


def test_certified_skip_when_every_v17_menu_option_is_non_improving() -> None:
    groups = (
        FoldGroup("g0", 1.0, 0.0, (_e("g0/off", 2.0),), (_e("g0/on", 3.0),)),
        FoldGroup("g1", 0.5, 0.0, (_e("g1/off", 1.0),), ()),
    )

    cert = solve_fold_dominance_precertificate(groups, code_budget=2, scale_budget=1, subgradient_steps=4)

    assert cert.decision == "certified_skip"
    assert cert.certified_lower_bound >= cert.incumbent_dev_cost - cert.improvement_epsilon
    assert validate_fold_dominance_precertificate(dataclasses.asdict(cert), groups) == cert


@pytest.mark.parametrize("seed", range(100))
def test_certified_skip_has_no_false_skip_against_bruteforce(seed: int) -> None:
    rng = random.Random(seed)
    groups = []
    code_index = 0
    for group_index in range(3):
        off_events: list[PhysicalEvent] = []
        on_events: list[PhysicalEvent] = []
        for menu_name, sink in (("off", off_events), ("on", on_events)):
            for event_index in range(rng.randint(0, 2)):
                sink.append(
                    _e(
                        f"g{group_index}/{menu_name}/{event_index}",
                        float(rng.randint(-3, 4)),
                        float(rng.randint(-2, 3)),
                        code_index=code_index,
                    )
                )
                code_index += 1
        groups.append(
            FoldGroup(
                group_id=f"g{group_index}",
                scale_dev_cost=float(rng.randint(-1, 2)),
                scale_audit_cost=float(rng.randint(-1, 2)),
                off_events=tuple(off_events),
                on_events=tuple(on_events),
            )
        )
    group_tuple = tuple(groups)
    cert = solve_fold_dominance_precertificate(
        group_tuple,
        code_budget=rng.randint(0, 3),
        scale_budget=rng.randint(0, 2),
        audit_epsilon=float(rng.randint(0, 2)),
        subgradient_steps=8,
    )
    brute = _bruteforce_best(
        group_tuple,
        code_budget=cert.code_budget,
        scale_budget=cert.scale_budget,
        audit_threshold=cert.audit_threshold,
    )

    if cert.decision == "certified_skip":
        assert brute.dev_cost >= cert.incumbent_dev_cost - cert.improvement_epsilon - 1e-10
    assert validate_fold_dominance_precertificate(dataclasses.asdict(cert), group_tuple) == cert


def test_synergy_candidate_survives_when_precertificate_cannot_exclude_improvement() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("synergy", -5.0, 0.0),),
        ),
    )

    cert = solve_fold_dominance_precertificate(groups, code_budget=1, scale_budget=1, subgradient_steps=4)

    assert cert.decision == "survivor"
    assert cert.certified_lower_bound < cert.incumbent_dev_cost


def test_negative_later_audit_repair_is_not_pruned_by_prefix_audit_violation() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=2.0,
            scale_audit_cost=0.0,
            on_events=(_e("early_dev_win_audit_bad", -7.0, 10.0),),
        ),
        FoldGroup(
            group_id="g1",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("late_audit_repair", 1.0, -20.0),),
        ),
    )

    cert = solve_fold_dominance_precertificate(groups, code_budget=2, scale_budget=1, subgradient_steps=4)
    brute = _bruteforce_best(groups, code_budget=2, scale_budget=1, audit_threshold=cert.audit_threshold)

    assert brute.event_ids == ("early_dev_win_audit_bad", "late_audit_repair")
    assert brute.dev_cost < cert.incumbent_dev_cost
    assert cert.decision == "survivor"


def test_negative_incumbent_audit_threshold_keeps_dual_bound_valid() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("incumbent_event", -3.0, -5.0),),
        ),
        FoldGroup(
            group_id="g1",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(_e("audit_infeasible_decoy", -2.0, 4.0),),
        ),
    )

    cert = solve_fold_dominance_precertificate(groups, code_budget=1, scale_budget=0, subgradient_steps=12)
    brute = _bruteforce_best(
        groups,
        code_budget=cert.code_budget,
        scale_budget=cert.scale_budget,
        audit_threshold=cert.audit_threshold,
    )

    assert cert.audit_threshold == pytest.approx(-5.0)
    assert brute.event_ids == ("incumbent_event",)
    if cert.decision == "certified_skip":
        assert brute.dev_cost >= cert.incumbent_dev_cost - cert.improvement_epsilon - 1e-10


def test_loose_lagrange_bound_returns_survivor_instead_of_claiming_optimality() -> None:
    groups = (
        FoldGroup("g0", 2.0, 0.0, (), (_e("a", -5.0, 0.0),)),
        FoldGroup("g1", 2.0, 0.0, (), (_e("b", -5.0, 0.0),)),
    )

    cert = solve_fold_dominance_precertificate(groups, code_budget=1, scale_budget=1, subgradient_steps=0)
    brute = _bruteforce_best(groups, code_budget=1, scale_budget=1, audit_threshold=cert.audit_threshold)

    assert brute.dev_cost < cert.incumbent_dev_cost
    assert cert.decision == "survivor"


def test_nonfinite_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        solve_fold_dominance_precertificate((FoldGroup("g0", math.nan, 0.0, (), ()),), code_budget=0, scale_budget=0)
    with pytest.raises(ValueError, match="finite"):
        solve_fold_dominance_precertificate((FoldGroup("g0", 0.0, math.inf, (), ()),), code_budget=0, scale_budget=0)
    with pytest.raises(ValueError, match="finite"):
        solve_fold_dominance_precertificate(
            (FoldGroup("g0", 0.0, 0.0, (_e("bad", -1.0, math.nan),), ()),), code_budget=1, scale_budget=0
        )


def test_tie_at_incumbent_boundary_can_be_certified_skip() -> None:
    groups = (
        FoldGroup("g0", 0.0, 0.0, (_e("tie", 0.0, 0.0),), ()),
    )

    cert = solve_fold_dominance_precertificate(groups, code_budget=1, scale_budget=0, subgradient_steps=1)

    assert cert.decision == "certified_skip"
    assert cert.certified_lower_bound <= cert.incumbent_dev_cost


def test_validator_rejects_hash_tamper_and_resigned_payload_tamper() -> None:
    groups = (
        FoldGroup("g0", 1.0, 0.0, (_e("safe", 1.0),), ()),
    )
    cert = solve_fold_dominance_precertificate(groups, code_budget=1, scale_budget=0, subgradient_steps=2)

    payload: dict[str, Any] = dataclasses.asdict(cert)
    payload["certified_lower_bound"] = 123.0
    with pytest.raises(ValueError, match="decision hash mismatch|certificate hash mismatch"):
        validate_fold_dominance_precertificate(payload, groups)

    resigned = dataclasses.asdict(cert)
    resigned["reason"] = "forged"
    observed = dataclasses.replace(cert, reason="forged", decision_hash="", certificate_hash="")
    resigned["decision_hash"] = _decision_hash(observed)
    observed = dataclasses.replace(observed, decision_hash=str(resigned["decision_hash"]))
    resigned["certificate_hash"] = _certificate_hash(observed)

    with pytest.raises(ValueError, match="independent rebuild"):
        validate_fold_dominance_precertificate(resigned, groups)
