#!/usr/bin/env python3
"""PCQR-V20 factorized anytime screening CPU Gate-A runner.

This runner is synthetic and CPU-only.  It turns the V20 unit-level theorem
checks into a reproducible receipt:

* V20 factorized certificates match V19 explicit action-cost certificates;
* exhaustive raw enumeration confirms no strict improver is screened;
* V17 dev-best event prefix closure and incumbent preservation are rebuilt; and
* factorized accounting reports source, avoided explicit, auxiliary, pass, wall,
  RSS, and actual screening metrics for increasing group counts.

The receipt is not model accuracy, SOTA, or ICLR-readiness evidence.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import resource
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from research_propagation import pcqr_v19_raw_fold_safe_screening as v19  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-not-found,import-untyped]
    FoldGroup,
    FoldSelection,
    PhysicalEvent,
    build_local_prefixes,
    selection_from_options,
)
from research_propagation.pcqr_v20_factorized_anytime_screening import (  # type: ignore[import-not-found,import-untyped]
    VERSION as CORE_VERSION,
    explicit_action_costs,
    explicit_legal_mask,
    solve_factorized_anytime_screening,
    unpack_bool_mask,
    validate_factorized_anytime_screening_certificate,
)


RUNNER_VERSION = "pcqr_v20_factorized_gate_a_runner_v1"
DEFAULT_EXHAUSTIVE_CASES = 240
DEFAULT_SUBGRADIENT_STEPS = 4
DEFAULT_CHUNK_GROUP_SIZE = 2
DEFAULT_BENCHMARK_GROUPS = (8, 16, 32, 64)
DEFAULT_BENCHMARK_COORDINATES = 128
DEFAULT_BENCHMARK_STEPS = 2


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(payload: Any) -> str:
    return _sha256_bytes(_normal_json(payload).encode("utf-8"))


def _source_paths() -> dict[str, Path]:
    base = Path(__file__).resolve().parent
    return {
        "runner": Path(__file__).resolve(),
        "runner_test": base / "tests" / "test_run_pcqr_v20_factorized_gate_a.py",
        "core": base / "pcqr_v20_factorized_anytime_screening.py",
        "core_test": base / "tests" / "test_pcqr_v20_factorized_anytime_screening.py",
    }


def source_hashes() -> dict[str, str]:
    paths = _source_paths()
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Gate-A source manifest is incomplete: {missing}")
    if any(path.suffix == ".pyc" for path in paths.values()):
        raise ValueError("Gate-A source manifest must not include pyc files")
    hashes = {name: _sha256_bytes(path.read_bytes()) for name, path in paths.items()}
    return hashes


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if usage < 10_000_000:
        return int(usage * 1024)
    return int(usage)


def _hash_label(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _incumbent(scale_dev: npt.NDArray[np.float64], scale_audit: npt.NDArray[np.float64]) -> tuple[float, float]:
    return float(np.sum(scale_dev[:, 0])), float(np.sum(scale_audit[:, 0]))


def _incumbent_masks(group_count: int, coordinate_count: int) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    state = np.zeros((group_count, 2), dtype=np.bool_)
    state[:, 0] = True
    action = np.zeros((group_count, 2, coordinate_count, 2), dtype=np.bool_)
    return state, action


def _event_order_keys(group_count: int, coordinate_count: int) -> npt.NDArray[np.int64]:
    return np.arange(group_count * 2 * coordinate_count, dtype=np.int64).reshape(group_count, 2, coordinate_count)


def _expanded(problem: Mapping[str, Any]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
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


def _validation_kwargs(problem: Mapping[str, Any]) -> dict[str, Any]:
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


def _random_factorized_problem(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    group_count = int(rng.integers(1, 4))
    coordinate_count = int(rng.integers(1, 4))
    scale_dev = np.zeros((group_count, 2), dtype=np.float64)
    scale_audit = np.zeros((group_count, 2), dtype=np.float64)
    scale_dev[:, 1] = rng.integers(0, 5, size=group_count).astype(np.float64)
    scale_audit[:, 1] = rng.integers(-2, 4, size=group_count).astype(np.float64)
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
            if not (bool(legal_minus[group_index, coordinate_index]) or bool(legal_plus[group_index, coordinate_index])):
                legal_minus[group_index, coordinate_index] = True
    code_budget = int(rng.integers(0, group_count * coordinate_count + 1))
    scale_budget = int(rng.integers(0, group_count + 1))
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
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
        "legal_minus": np.ascontiguousarray(legal_minus, dtype=np.bool_),
        "legal_plus": np.ascontiguousarray(legal_plus, dtype=np.bool_),
        "code_budget": code_budget,
        "scale_budget": scale_budget,
        "audit_threshold": incumbent_audit + float(rng.integers(0, 6)),
        "incumbent_dev_cost": incumbent_dev,
        "incumbent_audit_cost": incumbent_audit,
        "incumbent_selection_hash": _hash_label(f"v20-gate-a-selection-{seed}"),
        "incumbent_projected_step_hash": _hash_label(f"v20-gate-a-step-{seed}"),
    }


def _bruteforce_feasible(
    scale_dev: npt.NDArray[np.float64],
    scale_audit: npt.NDArray[np.float64],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> tuple[float, list[tuple[tuple[int, tuple[int | None, ...]], ...]]]:
    group_count, _, coordinate_count, direction_count = code_dev.shape
    choices_by_group: list[list[tuple[int, tuple[int | None, ...], int, int, float, float]]] = []
    for group_index in range(group_count):
        group_choices: list[tuple[int, tuple[int | None, ...], int, int, float, float]] = []
        for state_index in range(2):
            per_coordinate: list[list[int | None]] = [[None] for _ in range(coordinate_count)]
            for coordinate_index in range(coordinate_count):
                for direction_index in range(direction_count):
                    if bool(legal[group_index, state_index, coordinate_index, direction_index]):
                        per_coordinate[coordinate_index].append(direction_index)
            for directions in itertools.product(*per_coordinate):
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

    optimum = math.inf
    feasible: list[tuple[tuple[int, tuple[int | None, ...]], ...]] = []
    for combo in itertools.product(*choices_by_group):
        code_count = sum(item[2] for item in combo)
        scale_count = sum(item[3] for item in combo)
        audit = sum(item[5] for item in combo)
        if code_count > code_budget or scale_count > scale_budget or audit > audit_threshold:
            continue
        dev = sum(item[4] for item in combo)
        optimum = min(optimum, float(dev))
        feasible.append(tuple((item[0], item[1]) for item in combo))
    if not math.isfinite(optimum):
        raise AssertionError("synthetic generator must keep the all-off incumbent feasible")
    return optimum, feasible


def _solution_costs(
    solution: tuple[tuple[int, tuple[int | None, ...]], ...],
    *,
    scale_dev: npt.NDArray[np.float64],
    scale_audit: npt.NDArray[np.float64],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
) -> tuple[float, float, int, int]:
    dev = 0.0
    audit = 0.0
    code_count = 0
    scale_count = 0
    for group_index, (state_index, directions) in enumerate(solution):
        dev += float(scale_dev[group_index, state_index])
        audit += float(scale_audit[group_index, state_index])
        scale_count += int(state_index == 1)
        for coordinate_index, direction in enumerate(directions):
            if direction is None:
                continue
            code_count += 1
            dev += float(code_dev[group_index, state_index, coordinate_index, direction])
            audit += float(code_audit[group_index, state_index, coordinate_index, direction])
    return dev, audit, code_count, scale_count


def _direction_sign(direction_index: int) -> int:
    return -1 if direction_index == 0 else 1


def _v17_event_id(*, key: int, group_index: int, state_index: int, coordinate_index: int, direction_index: int) -> str:
    return f"{key:020d}/g{group_index}/s{state_index}/c{coordinate_index}/d{direction_index}"


def _best_negative_event_table(
    *,
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    event_order_keys: npt.NDArray[np.int64],
) -> dict[tuple[int, int, int], PhysicalEvent]:
    group_count, _, coordinate_count, _ = code_dev.shape
    events: dict[tuple[int, int, int], PhysicalEvent] = {}
    for group_index in range(group_count):
        for state_index in range(2):
            for coordinate_index in range(coordinate_count):
                candidates: list[tuple[float, int, PhysicalEvent]] = []
                key = int(event_order_keys[group_index, state_index, coordinate_index])
                for direction_index in range(2):
                    if not bool(legal[group_index, state_index, coordinate_index, direction_index]):
                        continue
                    dev = float(code_dev[group_index, state_index, coordinate_index, direction_index])
                    if dev >= 0.0:
                        continue
                    event = PhysicalEvent(
                        event_id=_v17_event_id(
                            key=key,
                            group_index=group_index,
                            state_index=state_index,
                            coordinate_index=coordinate_index,
                            direction_index=direction_index,
                        ),
                        code_index=group_index * coordinate_count + coordinate_index,
                        direction=_direction_sign(direction_index),  # type: ignore[arg-type]
                        dev_cost=dev,
                        audit_cost=float(code_audit[group_index, state_index, coordinate_index, direction_index]),
                    )
                    candidates.append((dev, direction_index, event))
                if candidates:
                    events[(group_index, state_index, coordinate_index)] = min(candidates, key=lambda item: (item[0], item[1]))[2]
    return events


def _fold_groups_from_best_events(
    *,
    scale_dev: npt.NDArray[np.float64],
    scale_audit: npt.NDArray[np.float64],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    event_order_keys: npt.NDArray[np.int64],
) -> tuple[FoldGroup, ...]:
    best = _best_negative_event_table(
        code_dev=code_dev,
        code_audit=code_audit,
        legal=legal,
        event_order_keys=event_order_keys,
    )
    group_count, _, coordinate_count, _ = code_dev.shape
    groups: list[FoldGroup] = []
    for group_index in range(group_count):
        lane_events: list[tuple[PhysicalEvent, ...]] = []
        for state_index in range(2):
            events = tuple(
                sorted(
                    (
                        best[(group_index, state_index, coordinate_index)]
                        for coordinate_index in range(coordinate_count)
                        if (group_index, state_index, coordinate_index) in best
                    ),
                    key=lambda event: (event.dev_cost, event.event_id, event.code_index, event.direction),
                )
            )
            lane_events.append(events)
        groups.append(
            FoldGroup(
                group_id=f"g{group_index}",
                scale_dev_cost=float(scale_dev[group_index, 1]),
                scale_audit_cost=float(scale_audit[group_index, 1]),
                off_events=lane_events[0],
                on_events=lane_events[1],
            )
        )
    return tuple(groups)


def _reduced_prefix_groups_from_keep(
    groups: Sequence[FoldGroup],
    keep_by_event_id: Mapping[str, bool],
) -> tuple[FoldGroup, ...]:
    reduced: list[FoldGroup] = []
    for group in groups:
        lanes: list[tuple[PhysicalEvent, ...]] = []
        for events in (group.off_events, group.on_events):
            prefix: list[PhysicalEvent] = []
            for event in sorted(events, key=lambda item: (item.dev_cost, item.event_id, item.code_index, item.direction)):
                if not bool(keep_by_event_id.get(event.event_id, False)):
                    break
                prefix.append(event)
            lanes.append(tuple(prefix))
        reduced.append(
            FoldGroup(
                group_id=group.group_id,
                scale_dev_cost=group.scale_dev_cost,
                scale_audit_cost=group.scale_audit_cost,
                off_events=lanes[0],
                on_events=lanes[1],
            )
        )
    return tuple(reduced)


def _keep_mapping_from_mask(
    *,
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    event_order_keys: npt.NDArray[np.int64],
    event_keep: npt.NDArray[np.bool_],
) -> dict[str, bool]:
    best = _best_negative_event_table(
        code_dev=code_dev,
        code_audit=code_audit,
        legal=legal,
        event_order_keys=event_order_keys,
    )
    keep: dict[str, bool] = {}
    for (group_index, state_index, coordinate_index), event in best.items():
        keep[event.event_id] = bool(event_keep[group_index, state_index, coordinate_index])
    return keep


def _selection_route(selection: Any) -> dict[str, Any]:
    return {
        "dev_cost": float(selection.dev_cost),
        "audit_cost": float(selection.audit_cost),
        "code_count": int(selection.code_count),
        "scale_count": int(selection.scale_count),
        "scale_group_ids": list(selection.scale_group_ids),
        "event_ids": list(selection.event_ids),
        "code_indices": list(selection.code_indices),
        "code_directions": list(selection.code_directions),
        "option_ids": list(selection.option_ids),
        "selection_hash": str(selection.selection_hash),
    }


def _selection_key(selection: FoldSelection) -> tuple[float, float, int, int, tuple[str, ...], tuple[str, ...]]:
    return (
        float(selection.dev_cost),
        float(selection.audit_cost),
        int(selection.code_count),
        int(selection.scale_count),
        tuple(selection.scale_group_ids),
        tuple(selection.event_ids),
    )


def _all_off_selection(groups: Sequence[FoldGroup]) -> FoldSelection:
    options = []
    for group in groups:
        off_zero = next(
            option
            for option in build_local_prefixes(group, max_code_count=0)
            if option.scale_state == 0 and option.code_count == 0
        )
        options.append(off_zero)
    selection = selection_from_options(tuple(options))
    if _selection_key(selection)[:4] != (0.0, 0.0, 0, 0) or tuple(selection.event_ids) != ():
        raise AssertionError("V17 frozen all-off identity is not zero")
    return selection


def _solve_v17_prefix_menu_against_frozen_all_off(
    groups: Sequence[FoldGroup],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> FoldSelection:
    all_off = _all_off_selection(groups)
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
    if not feasible:
        raise AssertionError("all-off V17 identity must be feasible")
    best = min(feasible, key=_selection_key)
    return best if best.dev_cost < all_off.dev_cost - 1e-12 else all_off


def _check_v17_differential(
    *,
    problem: Mapping[str, Any],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    event_order_keys: npt.NDArray[np.int64],
    prefix_event_keep: npt.NDArray[np.bool_],
) -> dict[str, Any]:
    groups = _fold_groups_from_best_events(
        scale_dev=problem["scale_dev_costs"],
        scale_audit=problem["scale_audit_costs"],
        code_dev=code_dev,
        code_audit=code_audit,
        legal=legal,
        event_order_keys=event_order_keys,
    )
    reduced = _reduced_prefix_groups_from_keep(
        groups,
        _keep_mapping_from_mask(
            code_dev=code_dev,
            code_audit=code_audit,
            legal=legal,
            event_order_keys=event_order_keys,
            event_keep=prefix_event_keep,
        ),
    )
    full = _solve_v17_prefix_menu_against_frozen_all_off(
        groups,
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    reduced_selection = _solve_v17_prefix_menu_against_frozen_all_off(
        reduced,
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    full_all_off = _all_off_selection(groups)
    reduced_all_off = _all_off_selection(reduced)
    if _selection_route(full_all_off) != _selection_route(reduced_all_off):
        raise AssertionError("full and reduced V17 frozen all-off identities differ")
    if _selection_route(full) != _selection_route(reduced_selection):
        raise AssertionError("V20 prefix reduction changed the V17 selected strict-improvement route")
    return {
        "full_status": "optimal" if full.dev_cost < 0.0 else "all_off_fallback",
        "reduced_status": "optimal" if reduced_selection.dev_cost < 0.0 else "all_off_fallback",
        "frozen_all_off": _selection_route(full_all_off),
        "full_selected": _selection_route(full),
        "reduced_selected": _selection_route(reduced_selection),
        "full_option_count": sum(len(build_local_prefixes(group, max_code_count=int(problem["code_budget"]))) for group in groups),
        "reduced_option_count": sum(
            len(build_local_prefixes(group, max_code_count=int(problem["code_budget"]))) for group in reduced
        ),
        "removed_option_count": sum(len(build_local_prefixes(group, max_code_count=int(problem["code_budget"]))) for group in groups)
        - sum(len(build_local_prefixes(group, max_code_count=int(problem["code_budget"]))) for group in reduced),
    }


def _assert_prefix_closure(
    *,
    code_dev: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    event_order_keys: npt.NDArray[np.int64],
    event_survivor: npt.NDArray[np.bool_],
    event_keep: npt.NDArray[np.bool_],
) -> None:
    group_count, _, coordinate_count, _ = code_dev.shape
    for group_index in range(group_count):
        for state_index in range(2):
            ordered: list[tuple[float, int, int, int]] = []
            for coordinate_index in range(coordinate_count):
                legal_costs = [
                    (float(code_dev[group_index, state_index, coordinate_index, direction_index]), direction_index)
                    for direction_index in range(2)
                    if bool(legal[group_index, state_index, coordinate_index, direction_index])
                    and float(code_dev[group_index, state_index, coordinate_index, direction_index]) < 0.0
                ]
                if not legal_costs:
                    if bool(event_survivor[group_index, state_index, coordinate_index]) or bool(
                        event_keep[group_index, state_index, coordinate_index]
                    ):
                        raise AssertionError("non-negative or illegal coordinate cannot be a V17 best event")
                    continue
                best_cost, best_direction = min(legal_costs, key=lambda item: item[0])
                ordered.append((best_cost, int(event_order_keys[group_index, state_index, coordinate_index]), coordinate_index, best_direction))
            ordered.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            expected = np.zeros(coordinate_count, dtype=np.bool_)
            for _, _, coordinate_index, _ in ordered:
                survived = bool(event_survivor[group_index, state_index, coordinate_index])
                if not survived:
                    break
                expected[coordinate_index] = True
            observed = event_keep[group_index, state_index]
            if not bool(np.array_equal(observed, expected)):
                raise AssertionError("prefix keep mask is not exactly the maximal contiguous survivor prefix")


def _check_case(seed: int, *, subgradient_steps: int, chunk_group_size: int) -> dict[str, Any]:
    problem = _random_factorized_problem(seed)
    group_count = int(problem["scale_dev_costs"].shape[0])
    coordinate_count = int(problem["dev_diag"].shape[1])
    incumbent_state, incumbent_action = _incumbent_masks(group_count, coordinate_count)
    event_keys = _event_order_keys(group_count, coordinate_count)
    code_dev, code_audit, legal = _expanded(problem)
    if not bool(np.all(problem["scale_dev_costs"][:, 0] == 0.0)):
        raise AssertionError("random fixture must keep scale_dev[:,0] at the all-off zero baseline")
    if not bool(np.all(problem["scale_audit_costs"][:, 0] == 0.0)):
        raise AssertionError("random fixture must keep scale_audit[:,0] at the all-off zero baseline")

    cert = solve_factorized_anytime_screening(
        **problem,
        incumbent_state_mask=incumbent_state,
        incumbent_action_mask=incumbent_action,
        event_order_keys=event_keys,
        subgradient_steps=subgradient_steps,
        chunk_group_size=chunk_group_size,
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
        incumbent_state_mask=incumbent_state,
        incumbent_action_mask=incumbent_action,
        subgradient_steps=subgradient_steps,
        chunk_group_size=chunk_group_size,
    )
    optimum, feasible = _bruteforce_feasible(
        problem["scale_dev_costs"],
        problem["scale_audit_costs"],
        code_dev,
        code_audit,
        legal,
        code_budget=problem["code_budget"],
        scale_budget=problem["scale_budget"],
        audit_threshold=problem["audit_threshold"],
    )

    if cert.best_dual.raw_lower_bound != raw.best_dual.raw_lower_bound:
        raise AssertionError(f"seed {seed} V20/V19 raw lower bound mismatch")
    if cert.best_dual.certified_lower_bound != raw.best_dual.certified_lower_bound:
        raise AssertionError(f"seed {seed} V20/V19 certified lower bound mismatch")
    if cert.best_dual.active_direction_hash != raw.best_dual.active_direction_hash:
        raise AssertionError(f"seed {seed} V20/V19 active direction hash mismatch")
    if (cert.decision == "certified_skip") != (raw.decision == "certified_skip"):
        raise AssertionError(f"seed {seed} V20/V19 skip decision mismatch")

    strict_state = unpack_bool_mask(cert.strict_state_survivor_mask)
    strict_action = unpack_bool_mask(cert.strict_action_survivor_mask)
    np.testing.assert_array_equal(strict_state, v19.unpack_bool_mask(raw.strict_state_survivor_mask))
    np.testing.assert_array_equal(strict_action, v19.unpack_bool_mask(raw.strict_action_survivor_mask))
    if cert.best_dual.certified_lower_bound > optimum + 1e-9:
        raise AssertionError(f"seed {seed} dual lower bound exceeds brute-force optimum")
    if cert.decision == "certified_skip" and optimum < problem["incumbent_dev_cost"] - cert.improvement_epsilon - 1e-9:
        raise AssertionError(f"seed {seed} certified skip hides a strict improvement")

    strict_improver_count = 0
    for solution in feasible:
        dev, audit, code_count, scale_count = _solution_costs(
            solution,
            scale_dev=problem["scale_dev_costs"],
            scale_audit=problem["scale_audit_costs"],
            code_dev=code_dev,
            code_audit=code_audit,
        )
        if (
            code_count > problem["code_budget"]
            or scale_count > problem["scale_budget"]
            or audit > problem["audit_threshold"]
            or dev >= problem["incumbent_dev_cost"] - cert.improvement_epsilon
        ):
            continue
        strict_improver_count += 1
        for group_index, (state_index, directions) in enumerate(solution):
            if not bool(strict_state[group_index, state_index]):
                raise AssertionError(f"seed {seed} strict improver state support was screened")
            for coordinate_index, direction in enumerate(directions):
                if direction is not None and not bool(strict_action[group_index, state_index, coordinate_index, direction]):
                    raise AssertionError(f"seed {seed} strict improver action support was screened")

    adapter_state = unpack_bool_mask(cert.adapter_state_keep_mask)
    adapter_action = unpack_bool_mask(cert.adapter_action_keep_mask)
    if not bool(np.all(adapter_state[incumbent_state])):
        raise AssertionError(f"seed {seed} adapter state mask dropped incumbent support")
    if not bool(np.all(adapter_action[incumbent_action])):
        raise AssertionError(f"seed {seed} adapter action mask dropped incumbent support")
    _assert_prefix_closure(
        code_dev=code_dev,
        legal=legal,
        event_order_keys=event_keys,
        event_survivor=unpack_bool_mask(cert.prefix_event_survivor_mask),
        event_keep=unpack_bool_mask(cert.prefix_event_keep_mask),
    )
    v17_diff = _check_v17_differential(
        problem=problem,
        code_dev=code_dev,
        code_audit=code_audit,
        legal=legal,
        event_order_keys=event_keys,
        prefix_event_keep=unpack_bool_mask(cert.prefix_event_keep_mask),
    )
    rebuilt = validate_factorized_anytime_screening_certificate(
        dataclasses.asdict(cert),
        **_validation_kwargs(problem),
        event_order_keys=event_keys,
    )
    if rebuilt != cert:
        raise AssertionError(f"seed {seed} certificate rebuild mismatch")

    return {
        "seed": seed,
        "decision": cert.decision,
        "problem_shape": {
            "groups": group_count,
            "coordinates": coordinate_count,
            "directions": 2,
        },
        "optimum": optimum,
        "incumbent_dev_cost": problem["incumbent_dev_cost"],
        "certified_lower_bound": cert.best_dual.certified_lower_bound,
        "strict_improver_count": strict_improver_count,
        "strict_state_true_count": cert.strict_state_survivor_mask.true_count,
        "strict_action_true_count": cert.strict_action_survivor_mask.true_count,
        "prefix_event_count": cert.prefix_event_count,
        "prefix_event_keep_count": cert.prefix_event_keep_count,
        "prefix_screened_event_count": cert.prefix_screened_event_count,
        "v17_full_status": v17_diff["full_status"],
        "v17_removed_option_count": v17_diff["removed_option_count"],
        "certificate_hash": cert.certificate_hash,
    }


def run_exhaustive_suite(*, case_count: int, subgradient_steps: int, chunk_group_size: int) -> dict[str, Any]:
    if case_count < 200:
        raise ValueError("case_count must be at least 200 for Gate-A")
    started = time.perf_counter()
    cases = [_check_case(seed, subgradient_steps=subgradient_steps, chunk_group_size=chunk_group_size) for seed in range(case_count)]
    certified_skips = sum(1 for case in cases if case["decision"] == "certified_skip")
    certified_reduces = sum(1 for case in cases if case["decision"] == "certified_reduce")
    prefix_screened_cases = sum(1 for case in cases if int(case["prefix_screened_event_count"]) > 0)
    strict_improver_cases = sum(1 for case in cases if int(case["strict_improver_count"]) > 0)
    v17_route_cases = sum(1 for case in cases if str(case["v17_full_status"]) == "optimal")
    v17_removed_option_cases = sum(1 for case in cases if int(case["v17_removed_option_count"]) > 0)
    return {
        "status": "pass",
        "case_count": case_count,
        "subgradient_steps": subgradient_steps,
        "chunk_group_size": chunk_group_size,
        "certified_skip_count": certified_skips,
        "certified_reduce_count": certified_reduces,
        "survivor_count": case_count - certified_skips,
        "strict_improver_case_count": strict_improver_cases,
        "prefix_screened_case_count": prefix_screened_cases,
        "v17_strict_route_case_count": v17_route_cases,
        "v17_removed_option_case_count": v17_removed_option_cases,
        "wall_seconds": time.perf_counter() - started,
        "case_hash": _sha256_json(cases),
    }


def _benchmark_problem(*, group_count: int, coordinate_count: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    scale_dev = np.zeros((group_count, 2), dtype=np.float64)
    scale_audit = np.zeros((group_count, 2), dtype=np.float64)
    scale_dev[:, 1] = rng.uniform(0.0, 0.5, size=group_count).astype(np.float64)
    scale_audit[:, 1] = rng.normal(loc=0.0, scale=0.10, size=group_count).astype(np.float64)
    problem: dict[str, Any] = {
        "scale_dev_costs": scale_dev,
        "scale_audit_costs": scale_audit,
        "dev_diag": rng.uniform(0.1, 2.0, size=(group_count, coordinate_count)).astype(np.float64),
        "dev_target": rng.normal(loc=0.0, scale=0.5, size=(group_count, coordinate_count)).astype(np.float64),
        "dev_cross": rng.normal(loc=0.0, scale=0.4, size=(group_count, coordinate_count)).astype(np.float64),
        "audit_diag": rng.uniform(0.1, 1.5, size=(group_count, coordinate_count)).astype(np.float64),
        "audit_target": rng.normal(loc=0.0, scale=0.25, size=(group_count, coordinate_count)).astype(np.float64),
        "audit_cross": rng.normal(loc=0.0, scale=0.15, size=(group_count, coordinate_count)).astype(np.float64),
        "dev_state_residual": rng.normal(loc=0.0, scale=0.75, size=(group_count, 2)).astype(np.float64),
        "audit_state_residual": rng.normal(loc=0.0, scale=0.30, size=(group_count, 2)).astype(np.float64),
        "legal_minus": rng.random(size=(group_count, coordinate_count)) > 0.20,
        "legal_plus": rng.random(size=(group_count, coordinate_count)) > 0.20,
    }
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    problem.update(
        {
            "code_budget": max(1, group_count * coordinate_count // 8),
            "scale_budget": max(1, group_count // 4),
            "audit_threshold": incumbent_audit + float(group_count) * 0.5,
            "incumbent_dev_cost": incumbent_dev,
            "incumbent_audit_cost": incumbent_audit,
            "incumbent_selection_hash": _hash_label(f"v20-benchmark-selection-{seed}"),
            "incumbent_projected_step_hash": _hash_label(f"v20-benchmark-step-{seed}"),
        }
    )
    return problem


def run_linear_scaling_benchmark(
    *,
    group_counts: Sequence[int],
    coordinate_count: int,
    subgradient_steps: int,
    chunk_group_size: int,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for index, group_count in enumerate(group_counts):
        problem = _benchmark_problem(group_count=group_count, coordinate_count=coordinate_count, seed=20_000 + group_count + index)
        if not bool(np.all(problem["scale_dev_costs"][:, 0] == 0.0)):
            raise AssertionError("benchmark fixture must keep scale_dev[:,0] at the all-off zero baseline")
        if not bool(np.all(problem["scale_audit_costs"][:, 0] == 0.0)):
            raise AssertionError("benchmark fixture must keep scale_audit[:,0] at the all-off zero baseline")
        event_keys = _event_order_keys(group_count, coordinate_count)
        incumbent_state, incumbent_action = _incumbent_masks(group_count, coordinate_count)
        before_rss = _rss_bytes()
        started = time.perf_counter()
        cert = solve_factorized_anytime_screening(
            **problem,
            incumbent_state_mask=incumbent_state,
            incumbent_action_mask=incumbent_action,
            event_order_keys=event_keys,
            subgradient_steps=subgradient_steps,
            chunk_group_size=chunk_group_size,
        )
        solve_wall = time.perf_counter() - started
        after_rss = _rss_bytes()
        validate_started = time.perf_counter()
        rebuilt = validate_factorized_anytime_screening_certificate(
            dataclasses.asdict(cert),
            **_validation_kwargs(problem),
            event_order_keys=event_keys,
        )
        validate_wall = time.perf_counter() - validate_started
        legal_actions = max(1, cert.legal_forced_action_count)
        state_count = max(1, group_count * 2)
        prefix_events = max(1, cert.prefix_event_count)
        records.append(
            {
                "group_count": group_count,
                "coordinate_count": coordinate_count,
                "direction_count": 2,
                "source_tensor_bytes": cert.source_tensor_bytes,
                "source_reused_bytes": cert.source_reused_bytes,
                "avoided_explicit_action_bytes": cert.avoided_explicit_action_bytes,
                "event_identity_payload_bytes": cert.event_identity_payload_bytes,
                "auxiliary_mask_bytes": cert.auxiliary_mask_bytes,
                "auxiliary_persistent_bytes": cert.auxiliary_persistent_bytes,
                "net_tensor_bytes_saved": cert.net_tensor_bytes_saved,
                "net_new_bytes_saved": cert.net_new_bytes_saved,
                "wall_seconds": solve_wall,
                "rss_before_bytes": before_rss,
                "rss_after_ru_maxrss_bytes": after_rss,
                "rss_delta_ru_maxrss_bytes": max(0, after_rss - before_rss),
                "dual_evaluation_count": cert.dual_evaluation_count,
                "max_dual_evaluations": cert.max_dual_evaluations,
                "dense_action_cell_count": cert.dense_action_cell_count,
                "legal_forced_action_count": cert.legal_forced_action_count,
                "dual_cell_visits": cert.dual_cell_visits,
                "forced_cell_visits": cert.forced_cell_visits,
                "global_full_scan_count": cert.global_full_scan_count,
                "total_input_pass_count": cert.total_input_pass_count,
                "warm_start_span_pass_count": cert.warm_start_span_pass_count,
                "dual_bound_pass_count": cert.dual_bound_pass_count,
                "forced_pass_count": cert.forced_pass_count,
                "hash_input_pass_count": cert.hash_input_pass_count,
                "prefix_closure_pass_count": cert.prefix_closure_pass_count,
                "strict_state_screening_rate": cert.strict_screened_state_count / state_count,
                "strict_action_screening_rate": cert.strict_screened_action_count / legal_actions,
                "adapter_state_screening_rate": cert.adapter_screened_state_count / state_count,
                "adapter_action_screening_rate": cert.adapter_screened_action_count / legal_actions,
                "prefix_event_screening_rate": cert.prefix_screened_event_count / prefix_events,
                "prefix_event_count": cert.prefix_event_count,
                "prefix_event_keep_count": cert.prefix_event_keep_count,
                "prefix_screened_event_count": cert.prefix_screened_event_count,
                "mask_payload_bytes": cert.mask_payload_bytes,
                "hash_input_bytes_streamed": cert.hash_input_bytes_streamed,
                "input_copy_bytes": cert.input_copy_bytes,
                "validator_rebuild": {
                    "status": "pass",
                    "wall_seconds": validate_wall,
                    "certificate_hash": rebuilt.certificate_hash,
                },
            }
        )
    return {
        "status": "pass",
        "benchmark_note": "synthetic CPU scaling only; not a Qwen, SOTA, or ICLR-quality claim",
        "group_counts": list(group_counts),
        "coordinate_count": coordinate_count,
        "records": records,
    }


def _parse_group_counts(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    counts = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if any(count <= 0 for count in counts):
        raise ValueError("benchmark group counts must be positive")
    return counts


def _receipt_hash_payload(receipt: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(receipt)
    payload.pop("selfhash", None)
    return payload


def add_receipt_selfhash(receipt: Mapping[str, Any]) -> dict[str, Any]:
    signed = dict(receipt)
    signed["selfhash"] = _sha256_json(_receipt_hash_payload(signed))
    return signed


def validate_receipt_selfhash(receipt: Mapping[str, Any]) -> None:
    observed = str(receipt.get("selfhash", ""))
    expected = _sha256_json(_receipt_hash_payload(receipt))
    if observed != expected:
        raise ValueError("receipt selfhash mismatch")


def validate_gate_a_receipt(receipt: Mapping[str, Any]) -> None:
    validate_receipt_selfhash(receipt)
    observed_sources = receipt.get("source_sha256")
    if not isinstance(observed_sources, Mapping):
        raise ValueError("receipt source_sha256 must be a mapping")
    for key, value in observed_sources.items():
        if str(key).endswith("pyc") or str(value).endswith(".pyc") or ".pyc" in str(value):
            raise ValueError("receipt source_sha256 must not include pyc key/path entries")
    expected_sources = source_hashes()
    if dict(observed_sources) != expected_sources:
        raise ValueError("receipt source_sha256 does not match current source files")


def run_gate_a(
    *,
    output_dir: Path | None = None,
    exhaustive_cases: int = DEFAULT_EXHAUSTIVE_CASES,
    exhaustive_steps: int = DEFAULT_SUBGRADIENT_STEPS,
    benchmark_group_counts: Sequence[int] = DEFAULT_BENCHMARK_GROUPS,
    benchmark_coordinates: int = DEFAULT_BENCHMARK_COORDINATES,
    benchmark_steps: int = DEFAULT_BENCHMARK_STEPS,
    chunk_group_size: int = DEFAULT_CHUNK_GROUP_SIZE,
) -> dict[str, Any]:
    started = time.perf_counter()
    exhaustive = run_exhaustive_suite(
        case_count=exhaustive_cases,
        subgradient_steps=exhaustive_steps,
        chunk_group_size=chunk_group_size,
    )
    benchmark = run_linear_scaling_benchmark(
        group_counts=benchmark_group_counts,
        coordinate_count=benchmark_coordinates,
        subgradient_steps=benchmark_steps,
        chunk_group_size=chunk_group_size,
    )
    receipt = {
        "runner_version": RUNNER_VERSION,
        "core_version": CORE_VERSION,
        "source_sha256": source_hashes(),
        "config": {
            "exhaustive_cases": exhaustive_cases,
            "exhaustive_steps": exhaustive_steps,
            "benchmark_group_counts": list(benchmark_group_counts),
            "benchmark_coordinates": benchmark_coordinates,
            "benchmark_steps": benchmark_steps,
            "chunk_group_size": chunk_group_size,
            "device": "cpu",
        },
        "checks": {
            "exhaustive_factorized_vs_explicit_safety_suite": exhaustive,
            "factorized_linear_scaling_synthetic_benchmark": benchmark,
        },
        "total_wall_seconds": time.perf_counter() - started,
        "status": "pass" if exhaustive["status"] == "pass" and benchmark["status"] == "pass" else "fail",
        "claim_scope": "CPU synthetic Gate-A theorem/software safety only; not Qwen accuracy, SOTA, or ICLR acceptance evidence",
    }
    signed = add_receipt_selfhash(receipt)
    validate_gate_a_receipt(signed)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "result.json").write_text(_normal_json(signed) + "\n", encoding="utf-8")
    return signed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exhaustive-cases", type=int, default=DEFAULT_EXHAUSTIVE_CASES)
    parser.add_argument("--exhaustive-steps", type=int, default=DEFAULT_SUBGRADIENT_STEPS)
    parser.add_argument("--benchmark-groups", type=str, default=",".join(str(x) for x in DEFAULT_BENCHMARK_GROUPS))
    parser.add_argument("--benchmark-coordinates", type=int, default=DEFAULT_BENCHMARK_COORDINATES)
    parser.add_argument("--benchmark-steps", type=int, default=DEFAULT_BENCHMARK_STEPS)
    parser.add_argument("--chunk-group-size", type=int, default=DEFAULT_CHUNK_GROUP_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    group_counts = _parse_group_counts(args.benchmark_groups)
    receipt = run_gate_a(
        output_dir=args.output_dir,
        exhaustive_cases=args.exhaustive_cases,
        exhaustive_steps=args.exhaustive_steps,
        benchmark_group_counts=group_counts,
        benchmark_coordinates=args.benchmark_coordinates,
        benchmark_steps=args.benchmark_steps,
        chunk_group_size=args.chunk_group_size,
    )
    return 0 if receipt["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
