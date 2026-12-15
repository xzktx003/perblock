from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast


SCALE_OFF = 0
SCALE_ON = 1
Cost = float
Status = Literal["optimal", "incumbent_fallback", "frontier_cap_fallback"]


@dataclass(frozen=True)
class PhysicalEvent:
    """One physical code-coordinate event with development and audit costs."""

    event_id: str
    code_index: int
    direction: Literal[-1, 1]
    dev_cost: Cost
    audit_cost: Cost


@dataclass(frozen=True)
class FoldGroup:
    """A group/block with scale-off and scale-on physical-event menus."""

    group_id: str
    scale_dev_cost: Cost
    scale_audit_cost: Cost
    off_events: tuple[PhysicalEvent, ...] = ()
    on_events: tuple[PhysicalEvent, ...] = ()


@dataclass(frozen=True)
class LocalOption:
    group_id: str
    scale_state: Literal[0, 1]
    code_count: int
    scale_count: int
    dev_cost: Cost
    audit_cost: Cost
    event_ids: tuple[str, ...]
    code_indices: tuple[int, ...]
    code_directions: tuple[int, ...]
    option_id: str


@dataclass(frozen=True)
class FoldSelection:
    dev_cost: Cost
    audit_cost: Cost
    code_count: int
    scale_count: int
    scale_group_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    code_indices: tuple[int, ...]
    code_directions: tuple[int, ...]
    option_ids: tuple[str, ...]
    selection_hash: str


@dataclass(frozen=True)
class FoldCertificate:
    version: str
    problem_hash: str
    dev_profile_hash: str
    audit_profile_hash: str
    code_budget: int
    scale_budget: int
    audit_epsilon: float
    audit_threshold: float
    audit_gap_to_incumbent: float
    status: Status
    fallback_reason: str | None
    group_count: int
    total_option_count: int
    frontier_counts: tuple[int, ...]
    max_frontier_states: int
    incumbent: FoldSelection
    selected: FoldSelection
    theorem_contract: Mapping[str, Any]
    complexity: Mapping[str, Any]
    certificate_hash: str


@dataclass(frozen=True)
class _Node:
    option: LocalOption
    parent: _Node | None


@dataclass(frozen=True)
class _State:
    dev_cost: Cost
    audit_cost: Cost
    code_count: int
    scale_count: int
    node: _Node | None


VERSION = "pcqr_v17_fold_certified_projection_v2"
_EPS = 1e-12
_DEFAULT_FRONTIER_CAP = 1_000_000


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _validate_budgets(code_budget: int, scale_budget: int) -> None:
    if isinstance(code_budget, bool) or not isinstance(code_budget, int):
        raise TypeError("code_budget must be an integer")
    if isinstance(scale_budget, bool) or not isinstance(scale_budget, int):
        raise TypeError("scale_budget must be an integer")
    if code_budget < 0 or scale_budget < 0:
        raise ValueError("budgets must be non-negative")


def _validate_frontier_cap(max_frontier_states: int) -> None:
    if isinstance(max_frontier_states, bool) or not isinstance(max_frontier_states, int):
        raise TypeError("max_frontier_states must be an integer")
    if max_frontier_states < 1:
        raise ValueError("max_frontier_states must be positive")


def _validate_event(
    event: PhysicalEvent,
    *,
    seen_event_ids: set[str],
    seen_state_coordinates: set[int],
    coordinate_owners: dict[int, str],
    group_id: str,
    where: str,
) -> PhysicalEvent:
    if not isinstance(event.event_id, str) or not event.event_id:
        raise ValueError(f"{where} event_id must be a non-empty string")
    if event.event_id in seen_event_ids:
        raise ValueError(f"duplicate event_id: {event.event_id}")
    seen_event_ids.add(event.event_id)
    if isinstance(event.code_index, bool) or not isinstance(event.code_index, int) or event.code_index < 0:
        raise ValueError(f"{where} code_index must be a non-negative integer")
    if event.code_index in seen_state_coordinates:
        raise ValueError(f"duplicate physical code coordinate in {where}: {event.code_index}")
    seen_state_coordinates.add(event.code_index)
    owner = coordinate_owners.setdefault(event.code_index, group_id)
    if owner != group_id:
        raise ValueError(f"physical code coordinate {event.code_index} appears in multiple groups")
    if event.direction not in (-1, 1):
        raise ValueError(f"{where} direction must be -1 or +1")
    return PhysicalEvent(
        event_id=event.event_id,
        code_index=event.code_index,
        direction=event.direction,
        dev_cost=_require_finite(float(event.dev_cost), f"{where} dev_cost"),
        audit_cost=_require_finite(float(event.audit_cost), f"{where} audit_cost"),
    )


def _validate_groups(groups: Sequence[FoldGroup]) -> tuple[FoldGroup, ...]:
    seen_groups: set[str] = set()
    seen_event_ids: set[str] = set()
    coordinate_owners: dict[int, str] = {}
    validated: list[FoldGroup] = []
    for group in groups:
        if not isinstance(group.group_id, str) or not group.group_id:
            raise ValueError("group_id must be a non-empty string")
        if group.group_id in seen_groups:
            raise ValueError(f"duplicate group_id: {group.group_id}")
        seen_groups.add(group.group_id)
        off_coordinates: set[int] = set()
        on_coordinates: set[int] = set()
        off = tuple(
            _validate_event(
                event,
                seen_event_ids=seen_event_ids,
                seen_state_coordinates=off_coordinates,
                coordinate_owners=coordinate_owners,
                group_id=group.group_id,
                where=f"{group.group_id}/off",
            )
            for event in group.off_events
        )
        on = tuple(
            _validate_event(
                event,
                seen_event_ids=seen_event_ids,
                seen_state_coordinates=on_coordinates,
                coordinate_owners=coordinate_owners,
                group_id=group.group_id,
                where=f"{group.group_id}/on",
            )
            for event in group.on_events
        )
        validated.append(
            FoldGroup(
                group_id=group.group_id,
                scale_dev_cost=_require_finite(float(group.scale_dev_cost), f"{group.group_id} scale_dev_cost"),
                scale_audit_cost=_require_finite(float(group.scale_audit_cost), f"{group.group_id} scale_audit_cost"),
                off_events=off,
                on_events=on,
            )
        )
    return tuple(validated)


def problem_hash(groups: Sequence[FoldGroup], *, code_budget: int, scale_budget: int, audit_epsilon: float) -> str:
    """Stable hash over the V17 discrete certified-projection problem."""

    _validate_budgets(code_budget, scale_budget)
    epsilon = _require_finite(float(audit_epsilon), "audit_epsilon")
    if epsilon < 0.0:
        raise ValueError("audit_epsilon must be non-negative")
    validated = _validate_groups(groups)
    return _sha256_json(
        {
            "version": VERSION,
            "code_budget": int(code_budget),
            "scale_budget": int(scale_budget),
            "audit_epsilon": epsilon,
            "groups": [dataclasses.asdict(group) for group in validated],
        }
    )


def _event_sort_key(event: PhysicalEvent) -> tuple[float, str, int, int]:
    return (event.dev_cost, event.event_id, event.code_index, event.direction)


def build_local_prefixes(group: FoldGroup, *, max_code_count: int | None = None) -> tuple[LocalOption, ...]:
    """Build the frozen V16-style local prefix menu sorted by development cost.

    V17's exactness is over this frozen development-profile menu.  It does not
    re-open all possible directions/orders once physical events have been supplied.
    """

    if max_code_count is not None:
        if isinstance(max_code_count, bool) or not isinstance(max_code_count, int):
            raise TypeError("max_code_count must be an integer or None")
        if max_code_count < 0:
            raise ValueError("max_code_count must be non-negative")
    options: list[LocalOption] = []
    for state, events, scale_dev, scale_audit in (
        (SCALE_OFF, group.off_events, 0.0, 0.0),
        (SCALE_ON, group.on_events, group.scale_dev_cost, group.scale_audit_cost),
    ):
        scale_state = cast(Literal[0, 1], state)
        ordered = tuple(sorted(events, key=_event_sort_key))
        retained = ordered if max_code_count is None else ordered[:max_code_count]
        total_dev = float(scale_dev)
        total_audit = float(scale_audit)
        event_ids: list[str] = []
        code_indices: list[int] = []
        code_directions: list[int] = []
        options.append(
            LocalOption(
                group_id=group.group_id,
                scale_state=scale_state,
                code_count=0,
                scale_count=int(scale_state == SCALE_ON),
                dev_cost=total_dev,
                audit_cost=total_audit,
                event_ids=(),
                code_indices=(),
                code_directions=(),
                option_id=f"{group.group_id}:s{state}:b0",
            )
        )
        for count, event in enumerate(retained, start=1):
            total_dev = math.fsum((total_dev, event.dev_cost))
            total_audit = math.fsum((total_audit, event.audit_cost))
            event_ids.append(event.event_id)
            code_indices.append(event.code_index)
            code_directions.append(event.direction)
            options.append(
                LocalOption(
                    group_id=group.group_id,
                    scale_state=scale_state,
                    code_count=count,
                    scale_count=int(scale_state == SCALE_ON),
                    dev_cost=total_dev,
                    audit_cost=total_audit,
                    event_ids=tuple(event_ids),
                    code_indices=tuple(code_indices),
                    code_directions=tuple(code_directions),
                    option_id=f"{group.group_id}:s{state}:b{count}",
                )
            )
    return tuple(options)


def _option_key(option: LocalOption) -> tuple[float, float, int, int, tuple[str, ...], str]:
    return (
        option.dev_cost,
        option.audit_cost,
        option.scale_state,
        option.code_count,
        option.event_ids,
        option.option_id,
    )


def _profiles_hash(group_options: Sequence[Sequence[LocalOption]], *, field: Literal["dev", "audit"]) -> str:
    payload = []
    for options in group_options:
        group_payload = []
        for option in options:
            group_payload.append(
                {
                    "option_id": option.option_id,
                    "group_id": option.group_id,
                    "scale_state": option.scale_state,
                    "code_count": option.code_count,
                    "scale_count": option.scale_count,
                    "cost": option.dev_cost if field == "dev" else option.audit_cost,
                    "event_ids": option.event_ids,
                    "code_indices": option.code_indices,
                    "code_directions": option.code_directions,
                }
            )
        payload.append(group_payload)
    return _sha256_json(payload)


def _selection_hash(selection: FoldSelection) -> str:
    payload = dataclasses.asdict(dataclasses.replace(selection, selection_hash=""))
    return _sha256_json(payload)


def _certificate_hash(certificate: FoldCertificate) -> str:
    payload = dataclasses.asdict(dataclasses.replace(certificate, certificate_hash=""))
    return _sha256_json(payload)


def _options_from_node(node: _Node | None) -> tuple[LocalOption, ...]:
    reversed_options: list[LocalOption] = []
    while node is not None:
        reversed_options.append(node.option)
        node = node.parent
    return tuple(reversed(reversed_options))


def selection_from_options(options: Sequence[LocalOption]) -> FoldSelection:
    dev_cost = math.fsum(option.dev_cost for option in options)
    audit_cost = math.fsum(option.audit_cost for option in options)
    code_count = sum(option.code_count for option in options)
    scale_group_ids = tuple(option.group_id for option in options if option.scale_state == SCALE_ON)
    event_ids = tuple(event_id for option in options for event_id in option.event_ids)
    code_indices = tuple(index for option in options for index in option.code_indices)
    code_directions = tuple(direction for option in options for direction in option.code_directions)
    option_ids = tuple(option.option_id for option in options)
    unsigned = FoldSelection(
        dev_cost=float(dev_cost),
        audit_cost=float(audit_cost),
        code_count=int(code_count),
        scale_count=len(scale_group_ids),
        scale_group_ids=scale_group_ids,
        event_ids=event_ids,
        code_indices=code_indices,
        code_directions=code_directions,
        option_ids=option_ids,
        selection_hash="",
    )
    return dataclasses.replace(unsigned, selection_hash=_selection_hash(unsigned))


def _selection_key(selection: FoldSelection) -> tuple[float, float, int, int, tuple[str, ...], tuple[str, ...]]:
    return (
        selection.dev_cost,
        selection.audit_cost,
        selection.code_count,
        selection.scale_count,
        selection.scale_group_ids,
        selection.event_ids,
    )


def _state_signature(state: _State) -> tuple[tuple[str, ...], tuple[str, ...]]:
    options = _options_from_node(state.node)
    return (
        tuple(option.group_id for option in options if option.scale_state == SCALE_ON),
        tuple(event_id for option in options for event_id in option.event_ids),
    )


def _state_key(state: _State) -> tuple[float, float, int, int, tuple[str, ...], tuple[str, ...]]:
    scale_group_ids, event_ids = _state_signature(state)
    return (state.dev_cost, state.audit_cost, state.code_count, state.scale_count, scale_group_ids, event_ids)


def sequential_scale_first_incumbent(
    groups: Sequence[FoldGroup], *, code_budget: int, scale_budget: int
) -> FoldSelection:
    """Exact V10-style dev incumbent: scale first, then code under fixed states."""

    _validate_budgets(code_budget, scale_budget)
    validated = _validate_groups(groups)
    scale_candidates = sorted(
        (group for group in validated if group.scale_dev_cost < 0.0),
        key=lambda group: (group.scale_dev_cost, group.group_id),
    )[:scale_budget]
    scaled = {group.group_id for group in scale_candidates}
    chosen: dict[str, LocalOption] = {}
    code_events: list[tuple[float, str, str, PhysicalEvent]] = []
    for group in validated:
        state = SCALE_ON if group.group_id in scaled else SCALE_OFF
        scale_state = cast(Literal[0, 1], state)
        events = group.on_events if state == SCALE_ON else group.off_events
        scale_dev = group.scale_dev_cost if state == SCALE_ON else 0.0
        scale_audit = group.scale_audit_cost if state == SCALE_ON else 0.0
        chosen[group.group_id] = LocalOption(
            group_id=group.group_id,
            scale_state=scale_state,
            code_count=0,
            scale_count=int(state == SCALE_ON),
            dev_cost=float(scale_dev),
            audit_cost=float(scale_audit),
            event_ids=(),
            code_indices=(),
            code_directions=(),
            option_id=f"{group.group_id}:s{state}:b0",
        )
        for event in sorted(events, key=_event_sort_key):
            if event.dev_cost < 0.0:
                code_events.append((event.dev_cost, event.event_id, group.group_id, event))
    by_group_events: dict[str, list[PhysicalEvent]] = {group.group_id: [] for group in validated}
    for _, _, group_id, event in sorted(code_events, key=lambda item: (item[0], item[1]))[:code_budget]:
        by_group_events[group_id].append(event)
    for group in validated:
        events = tuple(sorted(by_group_events[group.group_id], key=_event_sort_key))
        if not events:
            continue
        previous = chosen[group.group_id]
        chosen[group.group_id] = dataclasses.replace(
            previous,
            code_count=len(events),
            dev_cost=math.fsum((previous.dev_cost, *(event.dev_cost for event in events))),
            audit_cost=math.fsum((previous.audit_cost, *(event.audit_cost for event in events))),
            event_ids=tuple(event.event_id for event in events),
            code_indices=tuple(event.code_index for event in events),
            code_directions=tuple(event.direction for event in events),
            option_id=f"{group.group_id}:s{previous.scale_state}:seq{len(events)}",
        )
    return selection_from_options(tuple(chosen[group.group_id] for group in validated))


def _is_dominated(candidate: _State, existing: _State) -> bool:
    if existing.dev_cost > candidate.dev_cost or existing.audit_cost > candidate.audit_cost:
        return False
    if existing.dev_cost < candidate.dev_cost or existing.audit_cost < candidate.audit_cost:
        return True
    return _state_signature(existing) <= _state_signature(candidate)


def _prune_frontier(states: Sequence[_State]) -> tuple[_State, ...]:
    frontier: list[_State] = []
    for candidate in sorted(states, key=_state_key):
        if any(_is_dominated(candidate, existing) for existing in frontier):
            continue
        frontier = [existing for existing in frontier if not _is_dominated(existing, candidate)]
        frontier.append(candidate)
    return tuple(frontier)


def _insert_nondominated(frontier: list[_State], candidate: _State) -> int:
    """Insert one state into an exact frontier and return its size delta."""

    if any(_is_dominated(candidate, existing) for existing in frontier):
        return 0
    retained = [existing for existing in frontier if not _is_dominated(existing, candidate)]
    removed = len(frontier) - len(retained)
    retained.append(candidate)
    retained.sort(key=_state_key)
    frontier[:] = retained
    return 1 - removed


def certified_pareto_dp(
    group_options: Sequence[Sequence[LocalOption]],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    max_frontier_states: int = _DEFAULT_FRONTIER_CAP,
) -> tuple[FoldSelection | None, tuple[int, ...], bool]:
    """Pareto-frontier DP minimizing dev cost under code/scale/audit constraints."""

    _validate_budgets(code_budget, scale_budget)
    threshold = _require_finite(float(audit_threshold), "audit_threshold")
    _validate_frontier_cap(max_frontier_states)
    states: dict[tuple[int, int], tuple[_State, ...]] = {
        (0, 0): (_State(dev_cost=0.0, audit_cost=0.0, code_count=0, scale_count=0, node=None),)
    }
    frontier_counts: list[int] = []
    for options in group_options:
        next_buckets: dict[tuple[int, int], list[_State]] = {}
        total_frontier = 0
        for (used_code, used_scale), bucket in states.items():
            for prefix in bucket:
                for option in options:
                    code = used_code + option.code_count
                    scale = used_scale + option.scale_count
                    if code > code_budget or scale > scale_budget:
                        continue
                    audit = math.fsum((prefix.audit_cost, option.audit_cost))
                    candidate = _State(
                        dev_cost=math.fsum((prefix.dev_cost, option.dev_cost)),
                        audit_cost=audit,
                        code_count=code,
                        scale_count=scale,
                        node=_Node(option=option, parent=prefix.node),
                    )
                    target_bucket = next_buckets.setdefault((code, scale), [])
                    total_frontier += _insert_nondominated(target_bucket, candidate)
                    if total_frontier > max_frontier_states:
                        frontier_counts.append(total_frontier)
                        return None, tuple(frontier_counts), True
        states = {key: tuple(bucket) for key, bucket in next_buckets.items()}
        frontier_counts.append(total_frontier)
    all_states = tuple(state for bucket in states.values() for state in bucket)
    feasible_states = tuple(state for state in all_states if state.audit_cost <= threshold)
    if not feasible_states:
        return None, tuple(frontier_counts), False
    best = min(feasible_states, key=_state_key)
    return selection_from_options(_options_from_node(best.node)), tuple(frontier_counts), False


def solve_fold_certified_projection(
    groups: Sequence[FoldGroup],
    *,
    code_budget: int,
    scale_budget: int,
    audit_epsilon: float = 0.0,
    max_frontier_states: int = _DEFAULT_FRONTIER_CAP,
) -> FoldCertificate:
    """Solve V17 fold-certified projection on the frozen dev-prefix profile menu."""

    _validate_budgets(code_budget, scale_budget)
    epsilon = _require_finite(float(audit_epsilon), "audit_epsilon")
    if epsilon < 0.0:
        raise ValueError("audit_epsilon must be non-negative")
    _validate_frontier_cap(max_frontier_states)
    validated = _validate_groups(groups)
    options = tuple(tuple(sorted(build_local_prefixes(group, max_code_count=code_budget), key=_option_key)) for group in validated)
    incumbent = sequential_scale_first_incumbent(validated, code_budget=code_budget, scale_budget=scale_budget)
    audit_threshold = math.fsum((incumbent.audit_cost, epsilon))
    best, frontier_counts, capped = certified_pareto_dp(
        options,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        max_frontier_states=max_frontier_states,
    )
    if capped:
        selected = incumbent
        status: Status = "frontier_cap_fallback"
        fallback_reason: str | None = "frontier_state_hard_cap_exceeded"
    elif best is None or best.dev_cost >= incumbent.dev_cost - _EPS:
        selected = incumbent
        status = "incumbent_fallback"
        fallback_reason = "no_strictly_better_certified_dev_solution"
    else:
        selected = best
        status = "optimal"
        fallback_reason = None
    total_option_count = sum(len(group) for group in options)
    unsigned = FoldCertificate(
        version=VERSION,
        problem_hash=problem_hash(validated, code_budget=code_budget, scale_budget=scale_budget, audit_epsilon=epsilon),
        dev_profile_hash=_profiles_hash(options, field="dev"),
        audit_profile_hash=_profiles_hash(options, field="audit"),
        code_budget=int(code_budget),
        scale_budget=int(scale_budget),
        audit_epsilon=epsilon,
        audit_threshold=float(audit_threshold),
        audit_gap_to_incumbent=float(selected.audit_cost - incumbent.audit_cost),
        status=status,
        fallback_reason=fallback_reason,
        group_count=len(validated),
        total_option_count=total_option_count,
        frontier_counts=frontier_counts,
        max_frontier_states=int(max_frontier_states),
        incumbent=incumbent,
        selected=selected,
        theorem_contract={
            "exactness_scope": (
                "exact over the frozen V16-style development-cost prefix menu; "
                "not over all possible event directions or within-group orderings"
            ),
            "audit_certificate": "selected audit cost is <= V10 incumbent audit cost + audit_epsilon unless hard-cap fallback returns the incumbent",
            "frontier_cap_policy": "if the exact Pareto frontier exceeds max_frontier_states, return the V10 incumbent; no approximate state is certified",
            "incumbent_always_feasible": selected == incumbent or incumbent.audit_cost <= audit_threshold,
        },
        complexity={
            "local_options": total_option_count,
            "dp_time": "pseudo-polynomial in groups, B, K, local options, and retained nondominated audit/dev frontier states",
            "dp_space": "streamed exact frontiers are hard-capped; retained states use persistent backpointers",
            "code_budget": int(code_budget),
            "scale_budget": int(scale_budget),
        },
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=_certificate_hash(unsigned))


def _selection_from_mapping(payload: Mapping[str, Any]) -> FoldSelection:
    observed = FoldSelection(
        dev_cost=float(payload["dev_cost"]),
        audit_cost=float(payload["audit_cost"]),
        code_count=int(payload["code_count"]),
        scale_count=int(payload["scale_count"]),
        scale_group_ids=tuple(str(x) for x in payload["scale_group_ids"]),
        event_ids=tuple(str(x) for x in payload["event_ids"]),
        code_indices=tuple(int(x) for x in payload["code_indices"]),
        code_directions=tuple(int(x) for x in payload["code_directions"]),
        option_ids=tuple(str(x) for x in payload["option_ids"]),
        selection_hash=str(payload["selection_hash"]),
    )
    if observed.selection_hash != _selection_hash(observed):
        raise ValueError("selection hash mismatch")
    return observed


def certificate_from_mapping(payload: Mapping[str, Any]) -> FoldCertificate:
    status = str(payload["status"])
    if status not in {"optimal", "incumbent_fallback", "frontier_cap_fallback"}:
        raise ValueError(f"unsupported status: {status}")
    observed = FoldCertificate(
        version=str(payload["version"]),
        problem_hash=str(payload["problem_hash"]),
        dev_profile_hash=str(payload["dev_profile_hash"]),
        audit_profile_hash=str(payload["audit_profile_hash"]),
        code_budget=int(payload["code_budget"]),
        scale_budget=int(payload["scale_budget"]),
        audit_epsilon=float(payload["audit_epsilon"]),
        audit_threshold=float(payload["audit_threshold"]),
        audit_gap_to_incumbent=float(payload["audit_gap_to_incumbent"]),
        status=cast(Status, status),
        fallback_reason=(None if payload["fallback_reason"] is None else str(payload["fallback_reason"])),
        group_count=int(payload["group_count"]),
        total_option_count=int(payload["total_option_count"]),
        frontier_counts=tuple(int(x) for x in payload["frontier_counts"]),
        max_frontier_states=int(payload["max_frontier_states"]),
        incumbent=_selection_from_mapping(payload["incumbent"]),
        selected=_selection_from_mapping(payload["selected"]),
        theorem_contract=dict(payload["theorem_contract"]),
        complexity=dict(payload["complexity"]),
        certificate_hash=str(payload["certificate_hash"]),
    )
    if observed.version != VERSION:
        raise ValueError(f"unsupported certificate version: {observed.version}")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    return observed


def validate_fold_certificate(certificate: FoldCertificate | Mapping[str, Any], groups: Sequence[FoldGroup]) -> FoldCertificate:
    """Independently rebuild the V17 certificate and reject re-signed tamper."""

    observed = certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    if observed.incumbent.selection_hash != _selection_hash(observed.incumbent):
        raise ValueError("incumbent selection hash mismatch")
    if observed.selected.selection_hash != _selection_hash(observed.selected):
        raise ValueError("selected selection hash mismatch")
    rebuilt = solve_fold_certified_projection(
        groups,
        code_budget=observed.code_budget,
        scale_budget=observed.scale_budget,
        audit_epsilon=observed.audit_epsilon,
        max_frontier_states=observed.max_frontier_states,
    )
    if observed != rebuilt:
        raise ValueError("fold certificate differs from independent rebuild")
    return observed
