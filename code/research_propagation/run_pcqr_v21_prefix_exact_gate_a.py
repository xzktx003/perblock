#!/usr/bin/env python3
"""PCQR-V21 prefix-exact candidate-free screening CPU Gate-A runner.

This runner is synthetic and CPU-only.  It upgrades V21 unit-level checks into a
reproducible receipt:

* V21 factorized profiles match the V17 explicit prefix menu option-by-option;
* exhaustive prefix routes prove certified suffix deletion preserves every
  strict incumbent improver and the full/reduced exact V17 route;
* anti-compaction and audit-repair counterexamples remain safe;
* common-grid V21 prefix bounds dominate V20 raw point bounds pointwise; and
* receipt source hashes, signed schema, accounting, and tamper semantics are
  self-validated.

The benchmark section includes two fair synthetic controls.  They are measured
comparisons, not pass/fail advantages: if a control is better, the receipt keeps
that result.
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
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from research_propagation import pcqr_v20_factorized_anytime_screening as v20  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldGroup,
    LocalOption,
    build_local_prefixes,
    selection_from_options,
)
from research_propagation.pcqr_v21_prefix_exact_candidate_free_screening import (  # type: ignore[import-untyped]
    VERSION as CORE_VERSION,
    _LaneProfile,
    _build_profiles,
    _evaluate_dual_grid,
    _profile_options,
    _validate_problem,
    explicit_action_costs,
    factorized_to_v17_fold_groups,
    make_frozen_incumbent,
    solve_prefix_exact_candidate_free_screening,
    source_problem_hash_from_inputs,
    validate_prefix_exact_candidate_free_screening_certificate,
)


RUNNER_VERSION = "pcqr_v21_prefix_exact_gate_a_runner_v1"
DEFAULT_EXHAUSTIVE_CASES = 240
DEFAULT_CHUNK_GROUP_SIZE = 2
DEFAULT_BENCHMARK_GROUPS = (8, 16, 32, 64)
DEFAULT_BENCHMARK_COORDINATES = 128

_HASH_A = hashlib.sha256(b"v21-gate-a-selection").hexdigest()
_HASH_B = hashlib.sha256(b"v21-gate-a-projected-step").hexdigest()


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
        "runner_test": base / "tests" / "test_run_pcqr_v21_prefix_exact_gate_a.py",
        "core": base / "pcqr_v21_prefix_exact_candidate_free_screening.py",
        "core_test": base / "tests" / "test_pcqr_v21_prefix_exact_candidate_free_screening.py",
        "v17_core": base / "pcqr_v17_fold_certified_projection.py",
        "v18_core": base / "pcqr_v18_fold_dominance_precertificate.py",
        "v20_core": base / "pcqr_v20_factorized_anytime_screening.py",
    }


def source_hashes() -> dict[str, str]:
    paths = _source_paths()
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Gate-A source manifest is incomplete: {missing}")
    if any(path.suffix == ".pyc" for path in paths.values()):
        raise ValueError("Gate-A source manifest must not include pyc files")
    return {name: _sha256_bytes(path.read_bytes()) for name, path in paths.items()}


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage * 1024) if usage < 10_000_000 else int(usage)


def _source_kwargs(problem: Mapping[str, Any]) -> dict[str, Any]:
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
    payload = {key: problem[key] for key in keys}
    if "event_order_keys" in problem:
        payload["event_order_keys"] = problem["event_order_keys"]
    return payload


def _v20_source_kwargs(problem: Mapping[str, Any]) -> dict[str, Any]:
    payload = _source_kwargs(problem)
    payload.pop("event_order_keys", None)
    return payload


def _event_order_keys(group_count: int, coordinate_count: int) -> npt.NDArray[np.int64]:
    return np.arange(group_count * 2 * coordinate_count, dtype=np.int64).reshape(group_count, 2, coordinate_count)


def _dual_grid() -> tuple[tuple[float, float, float], ...]:
    return ((0.0, 0.0, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 1.0), (1.0, 1.0, 0.0))


def _random_problem(seed: int, *, group_count: int | None = None, coordinate_count: int | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    groups = int(group_count if group_count is not None else rng.integers(1, 4))
    coordinates = int(coordinate_count if coordinate_count is not None else rng.integers(1, 5))
    scale_dev = np.zeros((groups, 2), dtype=np.float64)
    scale_audit = np.zeros((groups, 2), dtype=np.float64)
    scale_dev[:, 1] = rng.integers(0, 4, size=groups).astype(np.float64) / 2.0
    scale_audit[:, 1] = rng.integers(-2, 4, size=groups).astype(np.float64) / 3.0
    legal_minus = rng.random(size=(groups, coordinates)) > 0.15
    legal_plus = rng.random(size=(groups, coordinates)) > 0.15
    for group_index in range(groups):
        for coordinate_index in range(coordinates):
            if not (bool(legal_minus[group_index, coordinate_index]) or bool(legal_plus[group_index, coordinate_index])):
                legal_minus[group_index, coordinate_index] = True
    problem: dict[str, Any] = {
        "scale_dev_costs": scale_dev,
        "scale_audit_costs": scale_audit,
        "dev_diag": rng.integers(1, 7, size=(groups, coordinates)).astype(np.float64),
        "dev_target": rng.integers(-4, 5, size=(groups, coordinates)).astype(np.float64) / 3.0,
        "dev_cross": rng.integers(-3, 4, size=(groups, coordinates)).astype(np.float64) / 2.0,
        "audit_diag": rng.integers(1, 6, size=(groups, coordinates)).astype(np.float64),
        "audit_target": rng.integers(-3, 4, size=(groups, coordinates)).astype(np.float64) / 2.0,
        "audit_cross": rng.integers(-4, 5, size=(groups, coordinates)).astype(np.float64) / 3.0,
        "dev_state_residual": rng.integers(-5, 6, size=(groups, 2)).astype(np.float64) / 2.0,
        "audit_state_residual": rng.integers(-5, 6, size=(groups, 2)).astype(np.float64) / 3.0,
        "legal_minus": np.ascontiguousarray(legal_minus, dtype=np.bool_),
        "legal_plus": np.ascontiguousarray(legal_plus, dtype=np.bool_),
        "code_budget": int(rng.integers(0, groups * coordinates + 1)),
        "scale_budget": int(rng.integers(0, groups + 1)),
        "incumbent_dev_cost": 0.0,
        "incumbent_audit_cost": 0.0,
    }
    problem["audit_threshold"] = float(rng.integers(0, 5))
    problem["event_order_keys"] = _event_order_keys(groups, coordinates)
    return problem


def _benchmark_problem(*, group_count: int, coordinate_count: int, seed: int) -> dict[str, Any]:
    problem = _random_problem(seed, group_count=group_count, coordinate_count=coordinate_count)
    problem["code_budget"] = max(1, group_count * coordinate_count // 8)
    problem["scale_budget"] = max(1, group_count // 4)
    problem["audit_threshold"] = float(group_count) * 0.5
    return problem


def _frozen(problem: Mapping[str, Any]) -> Any:
    group_count = int(np.asarray(problem["scale_dev_costs"]).shape[0])
    prefix = np.zeros((group_count, 2), dtype=np.int64)
    states = np.zeros((group_count, 2), dtype=np.bool_)
    states[:, 0] = True
    source_hash = source_problem_hash_from_inputs(
        **_source_kwargs(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    return make_frozen_incumbent(
        selection_hash=_HASH_A,
        projected_step_hash=_HASH_B,
        source_problem_hash=source_hash,
        audit_threshold=float(problem["audit_threshold"]),
        incumbent_dev_cost=float(problem["incumbent_dev_cost"]),
        incumbent_audit_cost=float(problem["incumbent_audit_cost"]),
        incumbent_prefix_len=prefix,
        selected_state_mask=states,
    )


def _profiles(problem: Mapping[str, Any]) -> list[list[_LaneProfile]]:
    validated = _validate_problem(**_source_kwargs(problem))
    profiles, _digest, _chunk_peak = _build_profiles(
        validated,
        code_budget=int(problem["code_budget"]),
        chunk_group_size=DEFAULT_CHUNK_GROUP_SIZE,
    )
    return list(profiles)


def _bruteforce_prefix_routes(
    profiles: Sequence[Sequence[_LaneProfile]],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
    keep_limits: Sequence[Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    choices: list[list[tuple[int, int, int, float, float]]] = []
    for group_index, lanes in enumerate(profiles):
        group_choices = []
        for state_index, profile in enumerate(lanes):
            limit = profile.full_prefix_count
            if keep_limits is not None:
                limit = min(limit, int(keep_limits[group_index][state_index]))
            for prefix_len, (dev, audit) in enumerate(zip(profile.dev_prefix, profile.audit_prefix, strict=True)):
                if prefix_len > limit:
                    continue
                group_choices.append((state_index, prefix_len, int(state_index == 1), float(dev), float(audit)))
        choices.append(group_choices)
    routes: list[dict[str, Any]] = []
    for combo in itertools.product(*choices):
        code = sum(item[1] for item in combo)
        scale = sum(item[2] for item in combo)
        audit = math.fsum(item[4] for item in combo)
        if code > code_budget or scale > scale_budget or audit > audit_threshold:
            continue
        dev = math.fsum(item[3] for item in combo)
        signature = tuple((int(item[0]), int(item[1])) for item in combo)
        routes.append({"dev": float(dev), "audit": float(audit), "code": int(code), "scale": int(scale), "signature": signature})
    return routes


def _best_route_dynamic(
    choices: Sequence[Sequence[tuple[int, int, int, int, float, float]]],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> Mapping[str, Any]:
    frontier: list[dict[str, Any]] = [{"dev": 0.0, "audit": 0.0, "code": 0, "scale": 0, "signature": ()}]
    for group_choices in choices:
        expanded: list[dict[str, Any]] = []
        for route in frontier:
            route_signature = cast(tuple[tuple[int, int], ...], route["signature"])
            for state_index, prefix_len, code_count, scale_count, dev, audit in group_choices:
                new_code = int(route["code"]) + code_count
                new_scale = int(route["scale"]) + scale_count
                if new_code > code_budget or new_scale > scale_budget:
                    continue
                expanded.append(
                    {
                        "dev": float(route["dev"]) + dev,
                        "audit": float(route["audit"]) + audit,
                        "code": new_code,
                        "scale": new_scale,
                        "signature": route_signature + ((state_index, prefix_len),),
                    }
                )
        buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for route in expanded:
            buckets.setdefault((int(route["code"]), int(route["scale"])), []).append(route)
        frontier = []
        for routes in buckets.values():
            best_dev = math.inf
            for route in sorted(
                routes,
                key=lambda item: (
                    float(item["audit"]),
                    float(item["dev"]),
                    cast(tuple[tuple[int, int], ...], item["signature"]),
                ),
            ):
                dev = float(route["dev"])
                if dev < best_dev - 1e-12:
                    frontier.append(route)
                    best_dev = dev
    feasible = [route for route in frontier if float(route["audit"]) <= audit_threshold]
    return _best_route(feasible)


def _profile_choices(profiles: Sequence[Sequence[_LaneProfile]]) -> list[list[tuple[int, int, int, int, float, float]]]:
    choices: list[list[tuple[int, int, int, int, float, float]]] = []
    for lanes in profiles:
        group_choices = []
        for state_index, profile in enumerate(lanes):
            for prefix_len, (dev, audit) in enumerate(zip(profile.dev_prefix, profile.audit_prefix, strict=True)):
                group_choices.append((state_index, prefix_len, prefix_len, int(state_index == 1), float(dev), float(audit)))
        choices.append(group_choices)
    return choices


def _route_key(route: Mapping[str, Any]) -> tuple[float, float, int, int, tuple[tuple[int, int], ...]]:
    signature = cast(Sequence[Sequence[int]], route["signature"])
    return (
        float(route["dev"]),
        float(route["audit"]),
        int(route["code"]),
        int(route["scale"]),
        tuple((int(pair[0]), int(pair[1])) for pair in signature),
    )


def _best_route(routes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not routes:
        raise AssertionError("all-off prefix route must be feasible")
    return min(routes, key=_route_key)


def _assert_factorized_v17_option_differential(problem: Mapping[str, Any], profiles: Sequence[Sequence[_LaneProfile]]) -> int:
    groups = factorized_to_v17_fold_groups(**_source_kwargs(problem))
    compared = 0
    for group_index, group in enumerate(groups):
        options = build_local_prefixes(group, max_code_count=int(problem["code_budget"]))
        by_state_prefix = {(int(option.scale_state), int(option.code_count)): option for option in options}
        for state_index, profile in enumerate(profiles[group_index]):
            for prefix_len, (dev, audit) in enumerate(zip(profile.dev_prefix, profile.audit_prefix, strict=True)):
                option = by_state_prefix[(state_index, prefix_len)]
                if not math.isclose(option.dev_cost, float(dev), rel_tol=0.0, abs_tol=1e-12) or not math.isclose(
                    option.audit_cost, float(audit), rel_tol=0.0, abs_tol=1e-12
                ):
                    raise AssertionError("V21 profile differs from V17 prefix option costs")
                if prefix_len:
                    if tuple(option.code_indices) != tuple(int(x) for x in profile.code_indices[:prefix_len]):
                        raise AssertionError("V21 profile differs from V17 prefix code order")
                    if tuple(option.code_directions) != tuple(int(x) for x in profile.directions[:prefix_len]):
                        raise AssertionError("V21 profile differs from V17 prefix directions")
                compared += 1
    return compared


def _assert_route_safety(problem: Mapping[str, Any], cert: Any, profiles: Sequence[Sequence[_LaneProfile]]) -> dict[str, Any]:
    full_routes = _bruteforce_prefix_routes(
        profiles,
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    reduced_routes = _bruteforce_prefix_routes(
        profiles,
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
        keep_limits=cert.kept_event_count,
    )
    full_best = _best_route(full_routes)
    reduced_best = _best_route(reduced_routes)
    if _route_key(full_best) != _route_key(reduced_best):
        raise AssertionError("full and reduced exact prefix routes differ")
    strict_routes = [route for route in full_routes if float(route["dev"]) < float(problem["incumbent_dev_cost"]) - cert.improvement_epsilon]
    keep = np.asarray(cert.kept_event_count, dtype=np.int64)
    for route in strict_routes:
        for group_index, (state_index, prefix_len) in enumerate(route["signature"]):
            if int(prefix_len) > int(keep[group_index, state_index]):
                raise AssertionError("certified suffix deletion removed a strict incumbent improver")
    if cert.decision == "certified_skip" and strict_routes:
        raise AssertionError("certified skip hides a strict incumbent improver")
    groups = factorized_to_v17_fold_groups(**_source_kwargs(problem))
    all_off = selection_from_options(
        tuple(
            next(option for option in build_local_prefixes(group, max_code_count=0) if option.scale_state == 0 and option.code_count == 0)
            for group in groups
        )
    )
    if all_off.dev_cost != 0.0 or all_off.audit_cost != 0.0 or all_off.code_count != 0 or all_off.scale_count != 0:
        raise AssertionError("frozen all-off incumbent identity changed")
    return {
        "full_route_count": len(full_routes),
        "reduced_route_count": len(reduced_routes),
        "strict_improver_count": len(strict_routes),
        "full_best": _json_route(full_best),
        "reduced_best": _json_route(reduced_best),
        "frozen_all_off_selection_hash": all_off.selection_hash,
    }


def _json_route(route: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dev": float(route["dev"]),
        "audit": float(route["audit"]),
        "code": int(route["code"]),
        "scale": int(route["scale"]),
        "signature": [list(pair) for pair in route["signature"]],
    }


def _anti_compaction_problem() -> dict[str, Any]:
    problem = {
        "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
        "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
        "dev_diag": np.array([[4.0, 4.0]], dtype=np.float64),
        "dev_target": np.array([[1.0, 1.0]], dtype=np.float64),
        "dev_cross": np.zeros((1, 2), dtype=np.float64),
        "audit_diag": np.array([[0.1, 10.0]], dtype=np.float64),
        "audit_target": np.array([[-10.0, 10.0]], dtype=np.float64),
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
        "event_order_keys": _event_order_keys(1, 2),
    }
    return problem


def _check_case(seed: int, *, dual_grid: tuple[tuple[float, float, float], ...], chunk_group_size: int) -> dict[str, Any]:
    problem = _random_problem(seed)
    profiles = _profiles(problem)
    option_count = _assert_factorized_v17_option_differential(problem, profiles)
    cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
        frozen_incumbent=_frozen(problem),
        dual_grid=dual_grid,
        chunk_group_size=chunk_group_size,
    )
    rebuilt = validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(problem))
    route = _assert_route_safety(problem, cert, profiles)
    for point in dual_grid:
        raw = v20.evaluate_fixed_multipliers(
            **_v20_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            lambda_code=point[0],
            mu_scale=point[1],
            nu_audit=point[2],
            chunk_group_size=chunk_group_size,
        )
        point_cert = solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=(point,),
            chunk_group_size=chunk_group_size,
        )
        if point_cert.best_dual.raw_lower_bound < raw.raw_lower_bound - 1e-9:
            raise AssertionError("common-grid V21 prefix bound is below V20 raw point bound")
    return {
        "seed": seed,
        "decision": cert.decision,
        "option_count": option_count,
        "certificate_hash": rebuilt.certificate_hash,
        "route": route,
        "suffix_reduction": cert.suffix_certificate_reduction_count,
        "budget_cap_reduction": cert.budget_cap_deterministic_reduction_count,
        "candidate_object_count": cert.candidate_object_count,
        "source_read_pass_count": cert.total_source_read_pass_count,
        "dual_prefix_cell_visits": cert.dual_prefix_cell_visits,
        "auxiliary_persistent_bytes": cert.auxiliary_persistent_bytes,
    }


def run_exhaustive_suite(*, case_count: int, chunk_group_size: int) -> dict[str, Any]:
    if case_count < 240:
        raise ValueError("case_count must be at least 240 for V21 Gate-A")
    started = time.perf_counter()
    cases = [_check_case(seed, dual_grid=_dual_grid(), chunk_group_size=chunk_group_size) for seed in range(case_count)]
    counterexample_problem = _anti_compaction_problem()
    counter_cert = solve_prefix_exact_candidate_free_screening(
        **_source_kwargs(counterexample_problem),
        code_budget=2,
        scale_budget=0,
        audit_threshold=0.0,
        frozen_incumbent=_frozen(counterexample_problem),
        dual_grid=((0.0, 0.0, 1.0),),
        improvement_epsilon=0.0,
        chunk_group_size=chunk_group_size,
    )
    if counter_cert.kept_event_count[0][0] != counter_cert.full_prefix_len[0][0]:
        raise AssertionError("audit-repair anti-compaction counterexample was incorrectly suffix-deleted")
    return {
        "status": "pass",
        "case_count": case_count,
        "chunk_group_size": chunk_group_size,
        "certified_skip_count": sum(1 for case in cases if case["decision"] == "certified_skip"),
        "certified_reduce_count": sum(1 for case in cases if case["decision"] == "certified_reduce"),
        "strict_improver_case_count": sum(1 for case in cases if int(case["route"]["strict_improver_count"]) > 0),
        "suffix_reduction_case_count": sum(1 for case in cases if int(case["suffix_reduction"]) > 0),
        "total_v17_option_comparison_count": sum(int(case["option_count"]) for case in cases),
        "anti_compaction_audit_repair": {
            "status": "pass",
            "kept_event_count": [list(row) for row in counter_cert.kept_event_count],
            "full_prefix_len": [list(row) for row in counter_cert.full_prefix_len],
        },
        "wall_seconds": time.perf_counter() - started,
        "case_hash": _sha256_json(cases),
    }


def _profile_route_id(profiles: Sequence[Sequence[_LaneProfile]], *, code_budget: int, scale_budget: int, audit_threshold: float) -> str:
    best = _best_route_dynamic(
        _profile_choices(profiles),
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )
    return _sha256_json(_json_route(best))


def _post_menu_control(problem: Mapping[str, Any], *, dual_grid: tuple[tuple[float, float, float], ...]) -> dict[str, Any]:
    before_rss = _rss_bytes()
    started = time.perf_counter()
    groups = factorized_to_v17_fold_groups(**_source_kwargs(problem))
    option_lists = tuple(build_local_prefixes(group, max_code_count=int(problem["code_budget"])) for group in groups)
    best_value = -math.inf
    best_profile = ""
    cell_visits = 0
    for lambda_code, mu_scale, nu_audit in dual_grid:
        raw = 0.0
        active: list[str] = []
        for group_options in option_lists:
            cell_visits += len(group_options)
            option = min(
                group_options,
                key=lambda item: (
                    item.dev_cost + lambda_code * item.code_count + mu_scale * item.scale_count + nu_audit * item.audit_cost,
                    item.option_id,
                ),
            )
            raw += option.dev_cost + lambda_code * option.code_count + mu_scale * option.scale_count + nu_audit * option.audit_cost
            active.append(option.option_id)
        bound = raw - lambda_code * int(problem["code_budget"]) - mu_scale * int(problem["scale_budget"]) - nu_audit * float(problem["audit_threshold"])
        if bound > best_value:
            best_value = float(bound)
            best_profile = _sha256_json(active)
    object_bytes = len(_normal_json([[dataclasses.asdict(option) for option in options] for options in option_lists]).encode("utf-8"))
    numeric_bytes = sum(len(options) * 4 * np.dtype(np.float64).itemsize for options in option_lists)
    return {
        "name": "v18_style_post_menu_suffix_control",
        "route_identity_hash": best_profile,
        "identity_kind": "dual_active_profile_hash_not_exact_route",
        "object_bytes": object_bytes,
        "numeric_bytes": int(numeric_bytes),
        "source_read_pass_count": 1,
        "sort_pass_count": 1,
        "cell_visits": cell_visits,
        "best_raw_lower_bound": best_value,
        "active_profile_hash": best_profile,
        "wall_seconds": time.perf_counter() - started,
        "rss_before_bytes": before_rss,
        "rss_after_ru_maxrss_bytes": _rss_bytes(),
    }


def _numeric_profile_cache_control(problem: Mapping[str, Any], *, dual_grid: tuple[tuple[float, float, float], ...]) -> dict[str, Any]:
    before_rss = _rss_bytes()
    started = time.perf_counter()
    validated = _validate_problem(**_source_kwargs(problem))
    profiles, digest, chunk_peak = _build_profiles(
        validated,
        code_budget=int(problem["code_budget"]),
        chunk_group_size=max(1, int(problem["scale_dev_costs"].shape[0])),
    )
    summary = _evaluate_dual_grid(
        profiles,
        dual_grid=dual_grid,
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    numeric_bytes = 0
    for lanes in profiles:
        for profile in lanes:
            numeric_bytes += (
                profile.dev_prefix.nbytes
                + profile.audit_prefix.nbytes
                + profile.event_order_keys.nbytes
                + profile.code_indices.nbytes
                + profile.directions.nbytes
            )
    return {
        "name": "numeric_profile_cache_control",
        "route_identity_hash": str(summary.point.active_profile_hash),
        "identity_kind": "dual_active_profile_hash_not_exact_route",
        "profile_digest_hash": digest,
        "object_bytes": 0,
        "numeric_bytes": int(numeric_bytes),
        "source_read_pass_count": 1,
        "sort_pass_count": 1,
        "chunk_peak_workspace_bytes": int(chunk_peak),
        "best_raw_lower_bound": float(summary.point.raw_lower_bound),
        "best_certified_lower_bound": float(summary.point.certified_lower_bound),
        "wall_seconds": time.perf_counter() - started,
        "rss_before_bytes": before_rss,
        "rss_after_ru_maxrss_bytes": _rss_bytes(),
    }


def run_synthetic_controls_benchmark(
    *,
    group_counts: Sequence[int],
    coordinate_count: int,
    chunk_group_size: int,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    dual_grid = _dual_grid()
    for index, group_count in enumerate(group_counts):
        problem = _benchmark_problem(group_count=group_count, coordinate_count=coordinate_count, seed=21_000 + group_count + index)
        before_rss = _rss_bytes()
        started = time.perf_counter()
        cert = solve_prefix_exact_candidate_free_screening(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=dual_grid,
            chunk_group_size=chunk_group_size,
        )
        solve_wall = time.perf_counter() - started
        validate_started = time.perf_counter()
        rebuilt = validate_prefix_exact_candidate_free_screening_certificate(dataclasses.asdict(cert), **_source_kwargs(problem))
        validate_wall = time.perf_counter() - validate_started
        v21_route = str(cert.best_dual.active_profile_hash)
        controls = [_post_menu_control(problem, dual_grid=dual_grid), _numeric_profile_cache_control(problem, dual_grid=dual_grid)]
        for control in controls:
            control["route_matches_v21"] = control["route_identity_hash"] == v21_route
        records.append(
            {
                "group_count": group_count,
                "coordinate_count": coordinate_count,
                "direction_count": 2,
                "v21": {
                    "route_identity_hash": v21_route,
                    "identity_kind": "dual_active_profile_hash_not_exact_route",
                    "exact_route_identity_scope": "covered by exhaustive small-problem suite; intentionally not solved for large synthetic benchmark because frontier expansion can dominate the measured screening cost",
                    "decision": cert.decision,
                    "raw_negative_event_count": cert.raw_negative_event_count,
                    "full_prefix_relevant_event_count": cert.full_prefix_relevant_event_count,
                    "suffix_certificate_reduction_count": cert.suffix_certificate_reduction_count,
                    "candidate_object_count": cert.candidate_object_count,
                    "transient_python_event_row_count": cert.transient_python_event_row_count,
                    "source_reused_bytes": cert.source_reused_bytes,
                    "object_bytes": 0,
                    "numeric_bytes": cert.auxiliary_numeric_persistent_bytes,
                    "auxiliary_persistent_bytes": cert.auxiliary_persistent_bytes,
                    "chunk_peak_workspace_bytes": cert.chunk_peak_workspace_bytes,
                    "source_read_pass_count": cert.total_source_read_pass_count,
                    "factorize_sort_pass_count": cert.factorize_sort_pass_count,
                    "dual_prefix_cell_visits": cert.dual_prefix_cell_visits,
                    "forced_prefix_cell_visits": cert.forced_prefix_cell_visits,
                    "wall_seconds": solve_wall,
                    "rss_before_bytes": before_rss,
                    "rss_after_ru_maxrss_bytes": _rss_bytes(),
                    "validator_rebuild": {
                        "status": "pass",
                        "wall_seconds": validate_wall,
                        "certificate_hash": rebuilt.certificate_hash,
                    },
                },
                "controls": controls,
            }
        )
    return {
        "status": "pass",
        "benchmark_note": "fair synthetic controls are measured, not forced to be worse than V21",
        "group_counts": list(group_counts),
        "coordinate_count": coordinate_count,
        "records": records,
    }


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
    if receipt.get("status") != "pass":
        raise ValueError("Gate-A receipt status must be pass")
    checks = cast(Mapping[str, Any], receipt.get("checks"))
    if checks["exhaustive_prefix_exact_safety_suite"]["case_count"] < 240:
        raise ValueError("Gate-A receipt must include at least 240 exhaustive cases")
    for record in checks["fair_synthetic_controls_benchmark"]["records"]:
        v21_record = record["v21"]
        if v21_record["candidate_object_count"] != 0 or v21_record["transient_python_event_row_count"] != 0:
            raise ValueError("V21 candidate-free accounting must report zero candidate objects")


def run_gate_a(
    *,
    output_dir: Path | None = None,
    exhaustive_cases: int = DEFAULT_EXHAUSTIVE_CASES,
    benchmark_group_counts: Sequence[int] = DEFAULT_BENCHMARK_GROUPS,
    benchmark_coordinates: int = DEFAULT_BENCHMARK_COORDINATES,
    chunk_group_size: int = DEFAULT_CHUNK_GROUP_SIZE,
) -> dict[str, Any]:
    started = time.perf_counter()
    exhaustive = run_exhaustive_suite(case_count=exhaustive_cases, chunk_group_size=chunk_group_size)
    benchmark = run_synthetic_controls_benchmark(
        group_counts=benchmark_group_counts,
        coordinate_count=benchmark_coordinates,
        chunk_group_size=chunk_group_size,
    )
    receipt = {
        "runner_version": RUNNER_VERSION,
        "core_version": CORE_VERSION,
        "source_sha256": source_hashes(),
        "config": {
            "exhaustive_cases": exhaustive_cases,
            "benchmark_group_counts": list(benchmark_group_counts),
            "benchmark_coordinates": benchmark_coordinates,
            "chunk_group_size": chunk_group_size,
            "device": "cpu",
        },
        "checks": {
            "exhaustive_prefix_exact_safety_suite": exhaustive,
            "fair_synthetic_controls_benchmark": benchmark,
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


def _parse_group_counts(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    counts = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if any(count <= 0 for count in counts):
        raise ValueError("benchmark group counts must be positive")
    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exhaustive-cases", type=int, default=DEFAULT_EXHAUSTIVE_CASES)
    parser.add_argument("--benchmark-groups", type=str, default=",".join(str(x) for x in DEFAULT_BENCHMARK_GROUPS))
    parser.add_argument("--benchmark-coordinates", type=int, default=DEFAULT_BENCHMARK_COORDINATES)
    parser.add_argument("--chunk-group-size", type=int, default=DEFAULT_CHUNK_GROUP_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    receipt = run_gate_a(
        output_dir=args.output_dir,
        exhaustive_cases=args.exhaustive_cases,
        benchmark_group_counts=_parse_group_counts(args.benchmark_groups),
        benchmark_coordinates=args.benchmark_coordinates,
        chunk_group_size=args.chunk_group_size,
    )
    return 0 if receipt["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
