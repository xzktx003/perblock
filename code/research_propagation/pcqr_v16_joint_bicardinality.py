from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast


SCALE_OFF = 0
SCALE_ON = 1
Cost = float


@dataclass(frozen=True)
class CodeEvent:
    """One already-oriented code-coordinate event under one scale state."""

    event_id: str
    code_index: int
    direction: Literal[-1, 1]
    cost: Cost


@dataclass(frozen=True)
class GroupProblem:
    """A single block/group with scale-off and scale-on code-event menus."""

    group_id: str
    scale_activation_cost: Cost
    off_events: tuple[CodeEvent, ...] = ()
    on_events: tuple[CodeEvent, ...] = ()


@dataclass(frozen=True)
class LocalOption:
    group_id: str
    scale_state: Literal[0, 1]
    code_count: int
    scale_count: int
    cost: Cost
    event_ids: tuple[str, ...]
    code_indices: tuple[int, ...]
    code_directions: tuple[int, ...]
    option_id: str
    screened: bool = False
    forced_dual_lower_bound: Cost | None = None


@dataclass(frozen=True)
class DualBound:
    lambda_code: Cost
    mu_scale: Cost
    lower_bound: Cost


@dataclass(frozen=True)
class ScreeningAudit:
    original_profile_hash: str
    decision_hash: str
    retained_profile_hash: str
    forced_bound_min: Cost | None
    forced_bound_max: Cost | None
    max_roundoff_guard: Cost


@dataclass(frozen=True)
class JointSelection:
    objective: Cost
    code_count: int
    scale_count: int
    scale_group_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    code_indices: tuple[int, ...]
    code_directions: tuple[int, ...]
    option_ids: tuple[str, ...]
    selection_hash: str


@dataclass(frozen=True)
class JointCertificate:
    version: str
    problem_hash: str
    code_budget: int
    scale_budget: int
    screen_tol: float
    group_count: int
    total_option_count: int
    screened_option_count: int
    retained_option_count: int
    incumbent: JointSelection
    best_dual_bound: DualBound
    screening_audit: ScreeningAudit
    dp_optimum: JointSelection
    joint_vs_sequential_gap: Cost
    theorem_contract: Mapping[str, Any]
    complexity: Mapping[str, Any]
    certificate_hash: str


@dataclass(frozen=True)
class _DPNode:
    option: LocalOption
    parent: _DPNode | None


@dataclass(frozen=True)
class _DPState:
    objective: Cost
    code_count: int
    scale_count: int
    node: _DPNode | None


VERSION = "pcqr_v16_joint_bicardinality_v4"
_INF = float("inf")
_EPS = 1e-12
_DUAL_STEPS_PER_START = 12


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _selection_hash(selection: JointSelection) -> str:
    payload = dataclasses.asdict(dataclasses.replace(selection, selection_hash=""))
    return _sha256_json(payload)


def _certificate_hash(certificate: JointCertificate) -> str:
    payload = dataclasses.asdict(dataclasses.replace(certificate, certificate_hash=""))
    return _sha256_json(payload)


def _options_hash(group_options: Sequence[Sequence[LocalOption]]) -> str:
    return _sha256_json(
        [[dataclasses.asdict(option) for option in options] for options in group_options]
    )


def problem_hash(groups: Sequence[GroupProblem], *, code_budget: int, scale_budget: int) -> str:
    """Stable hash over the discrete optimization problem, excluding solver outputs."""

    _validate_budgets(code_budget, scale_budget)
    validated = _validate_groups(groups)
    return _sha256_json(
        {
            "version": VERSION,
            "code_budget": int(code_budget),
            "scale_budget": int(scale_budget),
            "groups": [
                {
                    "group_id": group.group_id,
                    "scale_activation_cost": float(group.scale_activation_cost),
                    "off_events": [dataclasses.asdict(event) for event in group.off_events],
                    "on_events": [dataclasses.asdict(event) for event in group.on_events],
                }
                for group in validated
            ],
        }
    )


def _validate_budgets(code_budget: int, scale_budget: int) -> None:
    if isinstance(code_budget, bool) or not isinstance(code_budget, int):
        raise TypeError("code_budget must be an integer")
    if isinstance(scale_budget, bool) or not isinstance(scale_budget, int):
        raise TypeError("scale_budget must be an integer")
    if code_budget < 0 or scale_budget < 0:
        raise ValueError("budgets must be non-negative")


def _validate_event(
    event: CodeEvent,
    seen_ids: set[str],
    seen_state_coordinates: set[int],
    coordinate_owners: dict[int, str],
    group_id: str,
    where: str,
) -> CodeEvent:
    if not isinstance(event.event_id, str) or not event.event_id:
        raise ValueError(f"{where} event_id must be a non-empty string")
    if event.event_id in seen_ids:
        raise ValueError(f"duplicate event_id: {event.event_id}")
    seen_ids.add(event.event_id)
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
    return CodeEvent(
        event_id=event.event_id,
        code_index=event.code_index,
        direction=event.direction,
        cost=_require_finite(float(event.cost), f"{where} cost"),
    )


def _validate_groups(groups: Sequence[GroupProblem]) -> tuple[GroupProblem, ...]:
    seen_groups: set[str] = set()
    seen_events: set[str] = set()
    coordinate_owners: dict[int, str] = {}
    validated: list[GroupProblem] = []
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
                seen_events,
                off_coordinates,
                coordinate_owners,
                group.group_id,
                f"{group.group_id}/off",
            )
            for event in group.off_events
        )
        on = tuple(
            _validate_event(
                event,
                seen_events,
                on_coordinates,
                coordinate_owners,
                group.group_id,
                f"{group.group_id}/on",
            )
            for event in group.on_events
        )
        validated.append(
            GroupProblem(
                group_id=group.group_id,
                scale_activation_cost=_require_finite(
                    float(group.scale_activation_cost), f"{group.group_id} scale_activation_cost"
                ),
                off_events=off,
                on_events=on,
            )
        )
    return tuple(validated)


def _prefix_options(group: GroupProblem, *, max_code_count: int | None = None) -> tuple[LocalOption, ...]:
    if max_code_count is not None:
        if isinstance(max_code_count, bool) or not isinstance(max_code_count, int):
            raise TypeError("max_code_count must be an integer or None")
        if max_code_count < 0:
            raise ValueError("max_code_count must be non-negative")
    options: list[LocalOption] = []
    for state, events, activation in (
        (SCALE_OFF, group.off_events, 0.0),
        (SCALE_ON, group.on_events, group.scale_activation_cost),
    ):
        scale_state = cast(Literal[0, 1], state)
        ordered = tuple(
            sorted(events, key=lambda event: (event.cost, event.event_id, event.code_index, event.direction))
        )
        total = float(activation)
        selected: list[str] = []
        selected_indices: list[int] = []
        selected_directions: list[int] = []
        scale_count = int(scale_state == SCALE_ON)
        options.append(
            LocalOption(
                group_id=group.group_id,
                scale_state=scale_state,
                code_count=0,
                scale_count=scale_count,
                cost=total,
                event_ids=(),
                code_indices=(),
                code_directions=(),
                option_id=f"{group.group_id}:s{state}:b0",
            )
        )
        retained_events = ordered if max_code_count is None else ordered[:max_code_count]
        for count, event in enumerate(retained_events, start=1):
            total += event.cost
            selected.append(event.event_id)
            selected_indices.append(event.code_index)
            selected_directions.append(event.direction)
            options.append(
                LocalOption(
                    group_id=group.group_id,
                    scale_state=scale_state,
                    code_count=count,
                    scale_count=scale_count,
                    cost=total,
                    event_ids=tuple(selected),
                    code_indices=tuple(selected_indices),
                    code_directions=tuple(selected_directions),
                    option_id=f"{group.group_id}:s{state}:b{count}",
                )
            )
    return tuple(options)


def _selection_from_options(options: Sequence[LocalOption]) -> JointSelection:
    objective = 0.0
    for option in options:
        objective = math.fsum((objective, option.cost))
    code_count = sum(option.code_count for option in options)
    scale_group_ids = tuple(option.group_id for option in options if option.scale_state == SCALE_ON)
    event_ids = tuple(event_id for option in options for event_id in option.event_ids)
    code_indices = tuple(index for option in options for index in option.code_indices)
    code_directions = tuple(direction for option in options for direction in option.code_directions)
    option_ids = tuple(option.option_id for option in options)
    unsigned = JointSelection(
        objective=float(objective),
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


def _selection_key(selection: JointSelection) -> tuple[float, int, int, tuple[str, ...], tuple[str, ...]]:
    return (
        selection.objective,
        selection.code_count,
        selection.scale_count,
        selection.scale_group_ids,
        selection.event_ids,
    )


def _option_key(option: LocalOption) -> tuple[float, int, int, tuple[str, ...], str]:
    return (option.cost, option.scale_state, option.code_count, option.event_ids, option.option_id)


def _options_from_node(node: _DPNode | None) -> tuple[LocalOption, ...]:
    reversed_options: list[LocalOption] = []
    while node is not None:
        reversed_options.append(node.option)
        node = node.parent
    return tuple(reversed(reversed_options))


def _dp_state_key(state: _DPState) -> tuple[float, int, int, tuple[str, ...], tuple[str, ...]]:
    options = _options_from_node(state.node)
    return (
        state.objective,
        state.code_count,
        state.scale_count,
        tuple(option.group_id for option in options if option.scale_state == SCALE_ON),
        tuple(event_id for option in options for event_id in option.event_ids),
    )


def _is_trivial_zero_group(options: Sequence[LocalOption]) -> bool:
    if len(options) != 1:
        return False
    option = options[0]
    return (
        option.scale_state == SCALE_OFF
        and option.code_count == 0
        and option.scale_count == 0
        and option.cost == 0.0
        and not option.event_ids
    )


def sequential_scale_first_incumbent(
    groups: Sequence[GroupProblem], *, code_budget: int, scale_budget: int
) -> JointSelection:
    """V10-style feasible incumbent: decide scale supports first, then add code events."""

    _validate_budgets(code_budget, scale_budget)
    validated = _validate_groups(groups)
    scale_candidates = sorted(
        (group for group in validated if group.scale_activation_cost < 0.0),
        key=lambda group: (group.scale_activation_cost, group.group_id),
    )[:scale_budget]
    scaled = {group.group_id for group in scale_candidates}
    group_by_id = {group.group_id: group for group in validated}
    chosen: dict[str, LocalOption] = {}
    code_events: list[tuple[float, str, str, CodeEvent]] = []
    for group in validated:
        state = SCALE_ON if group.group_id in scaled else SCALE_OFF
        events = group.on_events if state == SCALE_ON else group.off_events
        activation = group.scale_activation_cost if state == SCALE_ON else 0.0
        chosen[group.group_id] = LocalOption(
            group_id=group.group_id,
            scale_state=cast(Literal[0, 1], state),
            code_count=0,
            scale_count=int(state == SCALE_ON),
            cost=float(activation),
            event_ids=(),
            code_indices=(),
            code_directions=(),
            option_id=f"{group.group_id}:s{state}:b0",
        )
        for event in events:
            if event.cost < 0.0:
                code_events.append((event.cost, event.event_id, group.group_id, event))
    for _, _, group_id, event in sorted(code_events, key=lambda item: (item[0], item[1]))[:code_budget]:
        previous = chosen[group_id]
        event_ids = tuple(sorted((*previous.event_ids, event.event_id)))
        selected_group = group_by_id[group_id]
        events_by_id = {
            candidate.event_id: candidate
            for candidate in (
                selected_group.on_events if previous.scale_state == SCALE_ON else selected_group.off_events
            )
        }
        chosen[group_id] = dataclasses.replace(
            previous,
            code_count=len(event_ids),
            cost=previous.cost + event.cost,
            event_ids=event_ids,
            code_indices=tuple(events_by_id[event_id].code_index for event_id in event_ids),
            code_directions=tuple(events_by_id[event_id].direction for event_id in event_ids),
            option_id=f"{group_id}:s{previous.scale_state}:seq{len(event_ids)}",
        )
    return _selection_from_options(tuple(chosen[group.group_id] for group in validated))


def _local_lagrangian(option: LocalOption, lambda_code: float, mu_scale: float) -> float:
    return option.cost + lambda_code * option.code_count + mu_scale * option.scale_count


def lagrange_dual_bound(
    group_options: Sequence[Sequence[LocalOption]], *, code_budget: int, scale_budget: int, lambda_code: float, mu_scale: float
) -> DualBound:
    _require_finite(lambda_code, "lambda_code")
    _require_finite(mu_scale, "mu_scale")
    if lambda_code < 0.0 or mu_scale < 0.0:
        raise ValueError("dual multipliers must be non-negative")
    lower = -lambda_code * code_budget - mu_scale * scale_budget
    for options in group_options:
        if not options:
            raise ValueError("each group must have at least one local option")
        lower += min(_local_lagrangian(option, lambda_code, mu_scale) for option in options)
    return DualBound(lambda_code=float(lambda_code), mu_scale=float(mu_scale), lower_bound=float(lower))


def _dual_start_points(groups: Sequence[GroupProblem]) -> tuple[tuple[float, float], ...]:
    """Return a constant-size deterministic set of dual warm starts."""

    magnitudes: list[float] = []
    for group in groups:
        magnitudes.append(abs(group.scale_activation_cost))
        magnitudes.extend(abs(event.cost) for event in group.off_events)
        magnitudes.extend(abs(event.cost) for event in group.on_events)
    nonzero = sorted(value for value in magnitudes if value > 0.0 and math.isfinite(value))
    scales: tuple[float, ...]
    if not nonzero:
        scales = (1.0,)
    else:
        scales = (nonzero[len(nonzero) // 2], nonzero[-1])
    starts = {(0.0, 0.0)}
    for scale in scales:
        starts.update(((scale, 0.0), (0.0, scale), (scale, scale)))
    return tuple(sorted(starts))


def _dual_value_and_usage(
    group_options: Sequence[Sequence[LocalOption]],
    *,
    code_budget: int,
    scale_budget: int,
    lambda_code: float,
    mu_scale: float,
) -> tuple[DualBound, int, int]:
    lower = -lambda_code * code_budget - mu_scale * scale_budget
    used_code = 0
    used_scale = 0
    for options in group_options:
        chosen = min(
            options,
            key=lambda option: (
                _local_lagrangian(option, lambda_code, mu_scale),
                option.code_count,
                option.scale_count,
                option.option_id,
            ),
        )
        lower += _local_lagrangian(chosen, lambda_code, mu_scale)
        used_code += chosen.code_count
        used_scale += chosen.scale_count
    return (
        DualBound(lambda_code=float(lambda_code), mu_scale=float(mu_scale), lower_bound=float(lower)),
        used_code,
        used_scale,
    )


def _best_dual(
    group_options: Sequence[Sequence[LocalOption]], groups: Sequence[GroupProblem], *, code_budget: int, scale_budget: int
) -> tuple[DualBound, int]:
    """Find a valid dual bound with a bounded deterministic projected-subgradient search.

    The search need not find the dual optimum: every visited non-negative multiplier
    gives a valid lower bound.  A fixed iteration budget keeps the work linear in the
    number of local profiles rather than quadratic in their distinct costs.
    """

    best = DualBound(lambda_code=0.0, mu_scale=0.0, lower_bound=-_INF)
    evaluations = 0
    starts = _dual_start_points(groups)
    nonzero_starts = [max(lambda_code, mu_scale) for lambda_code, mu_scale in starts if lambda_code or mu_scale]
    base_step = min(nonzero_starts) if nonzero_starts else 1.0
    for start_lambda, start_mu in starts:
        lambda_code = start_lambda
        mu_scale = start_mu
        for step_index in range(1, _DUAL_STEPS_PER_START + 1):
            bound, used_code, used_scale = _dual_value_and_usage(
                group_options,
                code_budget=code_budget,
                scale_budget=scale_budget,
                lambda_code=lambda_code,
                mu_scale=mu_scale,
            )
            evaluations += 1
            if (bound.lower_bound, -bound.lambda_code, -bound.mu_scale) > (
                best.lower_bound,
                -best.lambda_code,
                -best.mu_scale,
            ):
                best = bound
            code_gradient = used_code - code_budget
            scale_gradient = used_scale - scale_budget
            norm = max(1, abs(code_gradient), abs(scale_gradient))
            step_size = base_step / math.sqrt(step_index)
            lambda_code = max(0.0, lambda_code + step_size * code_gradient / norm)
            mu_scale = max(0.0, mu_scale + step_size * scale_gradient / norm)
    return best, evaluations


def _forced_dual_lower_bound(
    group_options: Sequence[Sequence[LocalOption]],
    *,
    forced_group_index: int,
    forced_option: LocalOption,
    code_budget: int,
    scale_budget: int,
    lambda_code: float,
    mu_scale: float,
) -> float:
    total = _local_lagrangian(forced_option, lambda_code, mu_scale)
    for index, options in enumerate(group_options):
        if index == forced_group_index:
            continue
        total += min(_local_lagrangian(option, lambda_code, mu_scale) for option in options)
    total -= lambda_code * code_budget + mu_scale * scale_budget
    return float(total)


def _screen_options(
    group_options: Sequence[Sequence[LocalOption]],
    *,
    incumbent: JointSelection,
    dual: DualBound,
    code_budget: int,
    scale_budget: int,
    tol: float,
) -> tuple[tuple[tuple[LocalOption, ...], ...], ScreeningAudit]:
    local_minima = tuple(
        min(_local_lagrangian(option, dual.lambda_code, dual.mu_scale) for option in options)
        for options in group_options
    )
    common = math.fsum(local_minima) - dual.lambda_code * code_budget - dual.mu_scale * scale_budget
    common_l1_bound = (
        math.fsum(abs(value) for value in local_minima)
        + abs(dual.lambda_code * code_budget)
        + abs(dual.mu_scale * scale_budget)
    )
    screened: list[tuple[LocalOption, ...]] = []
    annotated_groups: list[tuple[LocalOption, ...]] = []
    forced_bounds: list[float] = []
    roundoff_guards: list[float] = []
    for group_index, options in enumerate(group_options):
        retained: list[LocalOption] = []
        annotated_options: list[LocalOption] = []
        for option in options:
            option_lagrangian = _local_lagrangian(option, dual.lambda_code, dual.mu_scale)
            lower = (
                common
                - local_minima[group_index]
                + option_lagrangian
            )
            roundoff_guard = (
                64.0
                * sys.float_info.epsilon
                * (len(group_options) + 8)
                * (
                    common_l1_bound
                    + abs(local_minima[group_index])
                    + abs(option_lagrangian)
                    + abs(incumbent.objective)
                    + 1.0
                )
            )
            is_screened = lower > incumbent.objective + tol + roundoff_guard
            annotated = dataclasses.replace(option, screened=is_screened, forced_dual_lower_bound=lower)
            annotated_options.append(annotated)
            forced_bounds.append(lower)
            roundoff_guards.append(roundoff_guard)
            if not is_screened:
                retained.append(annotated)
        if not retained:
            raise RuntimeError("safe screening removed every local option for a group")
        screened.append(tuple(retained))
        annotated_groups.append(tuple(annotated_options))
    retained_groups = tuple(screened)
    audit = ScreeningAudit(
        original_profile_hash=_options_hash(group_options),
        decision_hash=_options_hash(tuple(annotated_groups)),
        retained_profile_hash=_options_hash(retained_groups),
        forced_bound_min=min(forced_bounds) if forced_bounds else None,
        forced_bound_max=max(forced_bounds) if forced_bounds else None,
        max_roundoff_guard=max(roundoff_guards, default=0.0),
    )
    return retained_groups, audit


def exact_dp(group_options: Sequence[Sequence[LocalOption]], *, code_budget: int, scale_budget: int) -> JointSelection:
    """Deterministic exact DP over retained local options."""

    _validate_budgets(code_budget, scale_budget)
    original_options = tuple(tuple(options) for options in group_options)
    if any(not options for options in original_options):
        raise ValueError("each group must have at least one local option")
    active_options = tuple(options for options in original_options if not _is_trivial_zero_group(options))
    states: dict[tuple[int, int], _DPState] = {
        (0, 0): _DPState(
            objective=0.0,
            code_count=0,
            scale_count=0,
            node=None,
        )
    }
    for options in active_options:
        next_states: dict[tuple[int, int], _DPState] = {}
        for (used_code, used_scale), prefix in states.items():
            for option in options:
                code = used_code + option.code_count
                scale = used_scale + option.scale_count
                if code > code_budget or scale > scale_budget:
                    continue
                candidate = _DPState(
                    objective=math.fsum((prefix.objective, option.cost)),
                    code_count=code,
                    scale_count=scale,
                    node=_DPNode(option=option, parent=prefix.node),
                )
                current = next_states.get((code, scale))
                if current is None or candidate.objective < current.objective:
                    next_states[(code, scale)] = candidate
                elif candidate.objective == current.objective and _dp_state_key(candidate) < _dp_state_key(current):
                    next_states[(code, scale)] = candidate
        states = next_states
    if not states:
        raise RuntimeError("no feasible route survived DP")
    best = min(states.values(), key=_dp_state_key)
    selected_active = {option.group_id: option for option in _options_from_node(best.node)}
    merged = tuple(
        options[0] if _is_trivial_zero_group(options) else selected_active[options[0].group_id]
        for options in original_options
    )
    return _selection_from_options(merged)


def solve_joint_bicardinality(
    groups: Sequence[GroupProblem], *, code_budget: int, scale_budget: int, screen_tol: float = 1e-9
) -> JointCertificate:
    """Solve and certify the joint scale/code bicardinality projection exactly after safe screening."""

    _validate_budgets(code_budget, scale_budget)
    tol = _require_finite(float(screen_tol), "screen_tol")
    if tol < 0.0:
        raise ValueError("screen_tol must be non-negative")
    validated = _validate_groups(groups)
    options = tuple(
        tuple(sorted(_prefix_options(group, max_code_count=code_budget), key=_option_key)) for group in validated
    )
    incumbent = sequential_scale_first_incumbent(validated, code_budget=code_budget, scale_budget=scale_budget)
    dual, dual_evaluations = _best_dual(
        options, validated, code_budget=code_budget, scale_budget=scale_budget
    )
    retained, screening_audit = _screen_options(
        options, incumbent=incumbent, dual=dual, code_budget=code_budget, scale_budget=scale_budget, tol=tol
    )
    dp = exact_dp(retained, code_budget=code_budget, scale_budget=scale_budget)
    total_option_count = sum(len(group) for group in options)
    retained_count = sum(len(group) for group in retained)
    contract = {
        "dp_equals_original_discrete_optimum": True,
        "safe_screening_rule": (
            "forced_option_lagrange_lower_bound_strictly_greater_than_"
            "incumbent_plus_tol_plus_roundoff_guard"
        ),
        "floating_screening_guard": "64*machine_epsilon*(G+8)*L1_magnitude_bound",
        "screen_does_not_delete_any_solution_reaching_incumbent": True,
        "joint_objective_le_sequential_incumbent": dp.objective <= incumbent.objective + max(tol, _EPS),
    }
    unsigned = JointCertificate(
        version=VERSION,
        problem_hash=problem_hash(validated, code_budget=code_budget, scale_budget=scale_budget),
        code_budget=int(code_budget),
        scale_budget=int(scale_budget),
        screen_tol=tol,
        group_count=len(validated),
        total_option_count=total_option_count,
        screened_option_count=total_option_count - retained_count,
        retained_option_count=retained_count,
        incumbent=incumbent,
        best_dual_bound=dual,
        screening_audit=screening_audit,
        dp_optimum=dp,
        joint_vs_sequential_gap=float(dp.objective - incumbent.objective),
        theorem_contract=contract,
        complexity={
            "local_options": total_option_count,
            "trivial_zero_groups_elided_from_dp": sum(_is_trivial_zero_group(group) for group in retained),
            "active_dp_groups": sum(not _is_trivial_zero_group(group) for group in retained),
            "dual_start_count": len(_dual_start_points(validated)),
            "dual_steps_per_start": _DUAL_STEPS_PER_START,
            "dual_evaluations": dual_evaluations,
            "dual_search_time": "O(T * P), where T is the fixed dual-evaluation budget and P is total local options",
            "forced_screening_time": "O(P) after one cached local-minimum pass",
            "dp_time": "O(G * B * K * L_retained)",
            "dp_working_table_space": "O(B * K)",
            "dp_backpointer_space": "O(G * B * K) in the reference implementation",
            "code_budget": int(code_budget),
            "scale_budget": int(scale_budget),
        },
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=_certificate_hash(unsigned))


def validate_joint_certificate(certificate: JointCertificate | Mapping[str, Any], groups: Sequence[GroupProblem]) -> JointCertificate:
    """Independently rebuild the certificate and reject resigned or stale payloads."""

    observed = certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    rebuilt = solve_joint_bicardinality(
        groups,
        code_budget=observed.code_budget,
        scale_budget=observed.scale_budget,
        screen_tol=observed.screen_tol,
    )
    if observed != rebuilt:
        raise ValueError("joint certificate differs from independent rebuild")
    if observed.problem_hash != problem_hash(groups, code_budget=observed.code_budget, scale_budget=observed.scale_budget):
        raise ValueError("problem hash mismatch")
    return observed


def _selection_from_mapping(payload: Mapping[str, Any]) -> JointSelection:
    return JointSelection(
        objective=float(payload["objective"]),
        code_count=int(payload["code_count"]),
        scale_count=int(payload["scale_count"]),
        scale_group_ids=tuple(str(x) for x in payload["scale_group_ids"]),
        event_ids=tuple(str(x) for x in payload["event_ids"]),
        code_indices=tuple(int(x) for x in payload["code_indices"]),
        code_directions=tuple(int(x) for x in payload["code_directions"]),
        option_ids=tuple(str(x) for x in payload["option_ids"]),
        selection_hash=str(payload["selection_hash"]),
    )


def certificate_from_mapping(payload: Mapping[str, Any]) -> JointCertificate:
    dual_payload = payload["best_dual_bound"]
    screening_payload = payload["screening_audit"]
    observed = JointCertificate(
        version=str(payload["version"]),
        problem_hash=str(payload["problem_hash"]),
        code_budget=int(payload["code_budget"]),
        scale_budget=int(payload["scale_budget"]),
        screen_tol=float(payload["screen_tol"]),
        group_count=int(payload["group_count"]),
        total_option_count=int(payload["total_option_count"]),
        screened_option_count=int(payload["screened_option_count"]),
        retained_option_count=int(payload["retained_option_count"]),
        incumbent=_selection_from_mapping(payload["incumbent"]),
        best_dual_bound=DualBound(
            lambda_code=float(dual_payload["lambda_code"]),
            mu_scale=float(dual_payload["mu_scale"]),
            lower_bound=float(dual_payload["lower_bound"]),
        ),
        screening_audit=ScreeningAudit(
            original_profile_hash=str(screening_payload["original_profile_hash"]),
            decision_hash=str(screening_payload["decision_hash"]),
            retained_profile_hash=str(screening_payload["retained_profile_hash"]),
            forced_bound_min=(
                None
                if screening_payload["forced_bound_min"] is None
                else float(screening_payload["forced_bound_min"])
            ),
            forced_bound_max=(
                None
                if screening_payload["forced_bound_max"] is None
                else float(screening_payload["forced_bound_max"])
            ),
            max_roundoff_guard=float(screening_payload["max_roundoff_guard"]),
        ),
        dp_optimum=_selection_from_mapping(payload["dp_optimum"]),
        joint_vs_sequential_gap=float(payload["joint_vs_sequential_gap"]),
        theorem_contract=dict(payload["theorem_contract"]),
        complexity=dict(payload["complexity"]),
        certificate_hash=str(payload["certificate_hash"]),
    )
    if observed.version != VERSION:
        raise ValueError(f"unsupported certificate version: {observed.version}")
    if observed.incumbent.selection_hash != _selection_hash(observed.incumbent):
        raise ValueError("incumbent selection hash mismatch")
    if observed.dp_optimum.selection_hash != _selection_hash(observed.dp_optimum):
        raise ValueError("dp optimum selection hash mismatch")
    return observed
