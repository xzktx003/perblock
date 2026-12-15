from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    VERSION as V17_VERSION,
    FoldGroup,
    FoldSelection,
    LocalOption,
    _profiles_hash,
    build_local_prefixes,
    problem_hash,
    sequential_scale_first_incumbent,
)


Decision = Literal["certified_skip", "survivor"]
VERSION = "pcqr_v18_fold_dominance_precertificate_v1"
_EPS = 1e-12
_DEFAULT_SUBGRADIENT_STEPS = 48
_WARM_START_COUNT = 8


@dataclass(frozen=True)
class DualPoint:
    lambda_code: float
    mu_scale: float
    nu_audit: float
    raw_lower_bound: float
    conservative_guard: float
    certified_lower_bound: float
    active_code_count: int
    active_scale_count: int
    active_audit_cost: float
    active_dev_cost: float
    active_option_ids: tuple[str, ...]


@dataclass(frozen=True)
class FoldDominancePreCertificate:
    version: str
    v17_version: str
    problem_hash: str
    dev_profile_hash: str
    audit_profile_hash: str
    code_budget: int
    scale_budget: int
    audit_epsilon: float
    audit_threshold: float
    improvement_epsilon: float
    decision: Decision
    reason: str
    certified_lower_bound: float
    raw_lower_bound: float
    conservative_guard: float
    incumbent_dev_cost: float
    incumbent_audit_cost: float
    incumbent_selection_hash: str
    multipliers: tuple[float, float, float]
    evaluation_count: int
    group_count: int
    total_option_count: int
    theorem_contract: Mapping[str, Any]
    decision_hash: str
    certificate_hash: str


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _validate_nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _validate_nonnegative_float(value: float, name: str) -> float:
    observed = _require_finite(float(value), name)
    if observed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return observed


def _dual_key(point: DualPoint) -> tuple[float, float, float, tuple[str, ...]]:
    return (
        -point.certified_lower_bound,
        point.raw_lower_bound,
        point.conservative_guard,
        point.active_option_ids,
    )


def _warm_start_multipliers(group_options: Sequence[Sequence[LocalOption]]) -> tuple[tuple[float, float, float], ...]:
    dev_span = 0.0
    audit_span = 0.0
    for options in group_options:
        dev_values = tuple(option.dev_cost for option in options)
        audit_values = tuple(option.audit_cost for option in options)
        if dev_values:
            dev_span = max(dev_span, max(dev_values) - min(dev_values))
        if audit_values:
            audit_span = max(audit_span, max(audit_values) - min(audit_values))
    scale = max(1.0, dev_span, audit_span)
    starts = (
        (0.0, 0.0, 0.0),
        (scale, 0.0, 0.0),
        (0.0, scale, 0.0),
        (0.0, 0.0, scale),
        (scale, scale, 0.0),
        (scale, 0.0, scale),
        (0.0, scale, scale),
        (scale, scale, scale),
    )
    if len(starts) != _WARM_START_COUNT:
        raise AssertionError("warm-start count must stay fixed for reproducible certificates")
    return starts


def _roundoff_guard(
    *,
    group_options: Sequence[Sequence[LocalOption]],
    chosen_options: Sequence[LocalOption],
    lambda_code: float,
    mu_scale: float,
    nu_audit: float,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    evaluation_index: int,
) -> float:
    magnitude = abs(lambda_code * code_budget) + abs(mu_scale * scale_budget) + abs(nu_audit * audit_threshold)
    for options in group_options:
        for option in options:
            magnitude += abs(option.dev_cost)
            magnitude += abs(lambda_code * option.code_count)
            magnitude += abs(mu_scale * option.scale_count)
            magnitude += abs(nu_audit * option.audit_cost)
    for option in chosen_options:
        magnitude += abs(option.dev_cost)
        magnitude += abs(option.audit_cost)
        magnitude += abs(option.code_count)
        magnitude += abs(option.scale_count)
    return float((64.0 + evaluation_index + sum(len(options) for options in group_options)) * math.ulp(1.0) * max(1.0, magnitude))


def _evaluate_dual(
    group_options: Sequence[Sequence[LocalOption]],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    lambda_code: float,
    mu_scale: float,
    nu_audit: float,
    evaluation_index: int,
) -> DualPoint:
    lambda_code = max(0.0, _require_finite(float(lambda_code), "lambda_code"))
    mu_scale = max(0.0, _require_finite(float(mu_scale), "mu_scale"))
    nu_audit = max(0.0, _require_finite(float(nu_audit), "nu_audit"))
    chosen: list[LocalOption] = []
    adjusted_minima: list[float] = []
    for options in group_options:
        if not options:
            raise ValueError("each group must have at least one local option")
        option = min(
            options,
            key=lambda candidate: (
                candidate.dev_cost
                + lambda_code * candidate.code_count
                + mu_scale * candidate.scale_count
                + nu_audit * candidate.audit_cost,
                candidate.option_id,
            ),
        )
        chosen.append(option)
        adjusted_minima.append(
            option.dev_cost
            + lambda_code * option.code_count
            + mu_scale * option.scale_count
            + nu_audit * option.audit_cost
        )
    raw = math.fsum(adjusted_minima) - lambda_code * code_budget - mu_scale * scale_budget - nu_audit * audit_threshold
    guard = _roundoff_guard(
        group_options=group_options,
        chosen_options=chosen,
        lambda_code=lambda_code,
        mu_scale=mu_scale,
        nu_audit=nu_audit,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        evaluation_index=evaluation_index,
    )
    return DualPoint(
        lambda_code=float(lambda_code),
        mu_scale=float(mu_scale),
        nu_audit=float(nu_audit),
        raw_lower_bound=float(raw),
        conservative_guard=guard,
        certified_lower_bound=float(raw - guard),
        active_code_count=sum(option.code_count for option in chosen),
        active_scale_count=sum(option.scale_count for option in chosen),
        active_audit_cost=float(math.fsum(option.audit_cost for option in chosen)),
        active_dev_cost=float(math.fsum(option.dev_cost for option in chosen)),
        active_option_ids=tuple(option.option_id for option in chosen),
    )


def _projected_subgradient_search(
    group_options: Sequence[Sequence[LocalOption]],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    step_count: int,
) -> tuple[DualPoint, int]:
    if isinstance(step_count, bool) or not isinstance(step_count, int):
        raise TypeError("step_count must be an integer")
    if step_count < 0:
        raise ValueError("step_count must be non-negative")
    warm_starts = _warm_start_multipliers(group_options)
    evaluation_count = 0
    best: DualPoint | None = None
    for start in warm_starts:
        lamb, mu, nu = start
        base_step = max(1.0, lamb, mu, nu)
        for step in range(step_count + 1):
            evaluation_count += 1
            point = _evaluate_dual(
                group_options,
                code_budget=code_budget,
                scale_budget=scale_budget,
                audit_threshold=audit_threshold,
                lambda_code=lamb,
                mu_scale=mu,
                nu_audit=nu,
                evaluation_index=evaluation_count,
            )
            if best is None or _dual_key(point) < _dual_key(best):
                best = point
            if step == step_count:
                continue
            rate = base_step / math.sqrt(float(step + 1))
            lamb = max(0.0, lamb + rate * (point.active_code_count - code_budget))
            mu = max(0.0, mu + rate * (point.active_scale_count - scale_budget))
            nu = max(0.0, nu + rate * (point.active_audit_cost - audit_threshold))
    if best is None:
        raise AssertionError("at least one dual point must be evaluated")
    return best, evaluation_count


def _decision_hash(certificate: FoldDominancePreCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("decision_hash")
    payload.pop("certificate_hash")
    return _sha256_json(payload)


def _certificate_hash(certificate: FoldDominancePreCertificate) -> str:
    payload = dataclasses.asdict(dataclasses.replace(certificate, certificate_hash=""))
    return _sha256_json(payload)


def solve_fold_dominance_precertificate(
    groups: Sequence[FoldGroup],
    *,
    code_budget: int,
    scale_budget: int,
    audit_epsilon: float = 0.0,
    improvement_epsilon: float = _EPS,
    subgradient_steps: int = _DEFAULT_SUBGRADIENT_STEPS,
) -> FoldDominancePreCertificate:
    code_budget = _validate_nonnegative_int(code_budget, "code_budget")
    scale_budget = _validate_nonnegative_int(scale_budget, "scale_budget")
    audit_epsilon = _validate_nonnegative_float(audit_epsilon, "audit_epsilon")
    improvement_epsilon = _validate_nonnegative_float(improvement_epsilon, "improvement_epsilon")
    incumbent: FoldSelection = sequential_scale_first_incumbent(groups, code_budget=code_budget, scale_budget=scale_budget)
    audit_threshold = float(math.fsum((incumbent.audit_cost, audit_epsilon)))
    group_options = tuple(
        tuple(sorted(build_local_prefixes(group, max_code_count=code_budget), key=lambda option: option.option_id))
        for group in groups
    )
    best, evaluation_count = _projected_subgradient_search(
        group_options,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        step_count=subgradient_steps,
    )
    certified_skip = best.certified_lower_bound >= incumbent.dev_cost - improvement_epsilon
    decision: Decision = "certified_skip" if certified_skip else "survivor"
    reason = (
        "lagrange_lower_bound_excludes_strict_incumbent_improvement"
        if certified_skip
        else "lagrange_lower_bound_is_too_loose_or_allows_improvement"
    )
    unsigned = FoldDominancePreCertificate(
        version=VERSION,
        v17_version=V17_VERSION,
        problem_hash=problem_hash(groups, code_budget=code_budget, scale_budget=scale_budget, audit_epsilon=audit_epsilon),
        dev_profile_hash=_profiles_hash(group_options, field="dev"),
        audit_profile_hash=_profiles_hash(group_options, field="audit"),
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_epsilon=audit_epsilon,
        audit_threshold=audit_threshold,
        improvement_epsilon=improvement_epsilon,
        decision=decision,
        reason=reason,
        certified_lower_bound=best.certified_lower_bound,
        raw_lower_bound=best.raw_lower_bound,
        conservative_guard=best.conservative_guard,
        incumbent_dev_cost=incumbent.dev_cost,
        incumbent_audit_cost=incumbent.audit_cost,
        incumbent_selection_hash=incumbent.selection_hash,
        multipliers=(best.lambda_code, best.mu_scale, best.nu_audit),
        evaluation_count=evaluation_count,
        group_count=len(group_options),
        total_option_count=sum(len(options) for options in group_options),
        theorem_contract={
            "scope": "lower bound is valid only for the frozen V17 local prefix menu and supplied audit costs",
            "guarantee": (
                "certified_skip proves no strictly better development-cost solution exists within the frozen V17 menu "
                "under the supplied code, scale, and audit-threshold constraints"
            ),
            "non_guarantee": "does not certify true NLL, held-out quality, or options outside the V17 menu",
            "dual_policy": "fixed warm starts plus fixed-step projected subgradient; every visited nonnegative multiplier is a legal lower bound",
            "roundoff_policy": "certified lower bound subtracts a conservative floating-point guard",
        },
        decision_hash="",
        certificate_hash="",
    )
    decided = dataclasses.replace(unsigned, decision_hash=_decision_hash(unsigned))
    return dataclasses.replace(decided, certificate_hash=_certificate_hash(decided))


def certificate_from_mapping(payload: Mapping[str, Any]) -> FoldDominancePreCertificate:
    decision = str(payload["decision"])
    if decision not in {"certified_skip", "survivor"}:
        raise ValueError(f"unsupported decision: {decision}")
    observed = FoldDominancePreCertificate(
        version=str(payload["version"]),
        v17_version=str(payload["v17_version"]),
        problem_hash=str(payload["problem_hash"]),
        dev_profile_hash=str(payload["dev_profile_hash"]),
        audit_profile_hash=str(payload["audit_profile_hash"]),
        code_budget=int(payload["code_budget"]),
        scale_budget=int(payload["scale_budget"]),
        audit_epsilon=float(payload["audit_epsilon"]),
        audit_threshold=float(payload["audit_threshold"]),
        improvement_epsilon=float(payload["improvement_epsilon"]),
        decision=cast(Decision, decision),
        reason=str(payload["reason"]),
        certified_lower_bound=float(payload["certified_lower_bound"]),
        raw_lower_bound=float(payload["raw_lower_bound"]),
        conservative_guard=float(payload["conservative_guard"]),
        incumbent_dev_cost=float(payload["incumbent_dev_cost"]),
        incumbent_audit_cost=float(payload["incumbent_audit_cost"]),
        incumbent_selection_hash=str(payload["incumbent_selection_hash"]),
        multipliers=tuple(float(x) for x in payload["multipliers"]),  # type: ignore[arg-type]
        evaluation_count=int(payload["evaluation_count"]),
        group_count=int(payload["group_count"]),
        total_option_count=int(payload["total_option_count"]),
        theorem_contract=dict(payload["theorem_contract"]),
        decision_hash=str(payload["decision_hash"]),
        certificate_hash=str(payload["certificate_hash"]),
    )
    if observed.version != VERSION:
        raise ValueError(f"unsupported certificate version: {observed.version}")
    if len(observed.multipliers) != 3:
        raise ValueError("multipliers must contain lambda, mu, and nu")
    if observed.evaluation_count < _WARM_START_COUNT or observed.evaluation_count % _WARM_START_COUNT != 0:
        raise ValueError("evaluation_count is inconsistent with the fixed warm-start schedule")
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    return observed


def validate_fold_dominance_precertificate(
    certificate: FoldDominancePreCertificate | Mapping[str, Any],
    groups: Sequence[FoldGroup],
) -> FoldDominancePreCertificate:
    observed = certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.decision_hash != _decision_hash(observed):
        raise ValueError("decision hash mismatch")
    if observed.certificate_hash != _certificate_hash(observed):
        raise ValueError("certificate hash mismatch")
    rebuilt = solve_fold_dominance_precertificate(
        groups,
        code_budget=observed.code_budget,
        scale_budget=observed.scale_budget,
        audit_epsilon=observed.audit_epsilon,
        improvement_epsilon=observed.improvement_epsilon,
        subgradient_steps=(observed.evaluation_count // _WARM_START_COUNT) - 1,
    )
    if observed != rebuilt:
        raise ValueError("fold dominance pre-certificate differs from independent rebuild")
    return observed
