from __future__ import annotations

import dataclasses
import itertools
import sys
from fractions import Fraction
from typing import Any

import numpy as np

from research_propagation.pcqr_v23_gap_safe_option_acquisition import (  # type: ignore[import-untyped]
    VERSION,
    solve_gap_safe_option_acquisition,
    validate_gap_safe_option_acquisition_certificate,
)
from research_propagation.run_pcqr_v21_prefix_exact_gate_a import (  # type: ignore[import-untyped]
    _bruteforce_prefix_routes,
    _event_order_keys,
    _frozen,
    _random_problem,
    _source_kwargs,
    _profiles,
)


def _dual_grid() -> tuple[tuple[float, float, float], ...]:
    return (
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 1.0),
        (1.0, 1.0, 0.0),
        (2.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, 0.0, 2.0),
        (2.0, 2.0, 2.0),
    )


def _assert_no_strict_improver_option_deleted(problem: dict[str, Any], cert: Any) -> int:
    routes = _bruteforce_prefix_routes(
        _profiles(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    strict_routes = [
        route
        for route in routes
        if float(route["dev"]) < float(problem["incumbent_dev_cost"]) - cert.improvement_epsilon
    ]
    for route in strict_routes:
        for group_index, (state_index, prefix_len) in enumerate(route["signature"]):
            assert cert.is_kept_option(group_index, state_index, prefix_len)
    return len(strict_routes)


def _strict_improver_signatures_exact(
    problem: dict[str, Any], *, improvement_epsilon: float
) -> list[tuple[tuple[int, int], ...]]:
    """Enumerate exact rational routes over the stored binary64 profile table."""

    profiles = _profiles(problem)
    choices: list[list[tuple[int, int, int, int, Fraction, Fraction]]] = []
    for lanes in profiles:
        group_choices = []
        for state_index, profile in enumerate(lanes):
            for prefix_index, (dev_cost, audit_cost) in enumerate(
                zip(profile.dev_prefix, profile.audit_prefix, strict=True)
            ):
                group_choices.append(
                    (
                        state_index,
                        prefix_index,
                        prefix_index,
                        int(state_index == 1),
                        Fraction.from_float(float(dev_cost)),
                        Fraction.from_float(float(audit_cost)),
                    )
                )
        choices.append(group_choices)

    incumbent = Fraction.from_float(float(problem["incumbent_dev_cost"]))
    epsilon = Fraction.from_float(float(improvement_epsilon))
    audit_limit = Fraction.from_float(float(problem["audit_threshold"]))
    code_budget = int(problem["code_budget"])
    scale_budget = int(problem["scale_budget"])
    strict_signatures = []
    for route in itertools.product(*choices):
        if sum(option[2] for option in route) > code_budget:
            continue
        if sum(option[3] for option in route) > scale_budget:
            continue
        audit = sum((option[5] for option in route), start=Fraction(0))
        if audit > audit_limit:
            continue
        dev = sum((option[4] for option in route), start=Fraction(0))
        if dev < incumbent - epsilon:
            strict_signatures.append(tuple((int(option[0]), int(option[1])) for option in route))
    return strict_signatures


def test_gap_safe_option_acquisition_preserves_all_strict_improvers_for_240_cases() -> None:
    deleted_cases = 0
    strict_cases = 0
    for seed in range(240):
        problem = _random_problem(seed)
        cert = solve_gap_safe_option_acquisition(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=_dual_grid(),
            chunk_group_size=2,
        )
        assert cert.version == VERSION
        assert cert.candidate_object_count == 0
        assert cert.raw_option_count == cert.safely_deleted_option_count + cert.kept_option_count
        assert cert.inactive_dual_point_count == 0
        assert cert.dual_cell_visits == 2 * cert.raw_option_count * cert.dual_point_count
        assert cert.protected_incumbent_option_count >= cert.group_count
        assert cert.packed_certificate_bytes == (cert.raw_option_count + 7) // 8 + (2 * cert.group_count + 1) * 8
        deleted_cases += int(cert.safely_deleted_option_count > 0)
        strict_cases += int(_assert_no_strict_improver_option_deleted(problem, cert) > 0)
        rebuilt = validate_gap_safe_option_acquisition_certificate(
            dataclasses.asdict(cert),
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=_dual_grid(),
            chunk_group_size=2,
        )
        assert rebuilt == cert
    assert strict_cases > 0
    assert deleted_cases > 0


def test_streaming_certificate_is_chunk_invariant_and_uses_packed_bits() -> None:
    problem = _random_problem(2011, group_count=5, coordinate_count=4)
    certificates = []
    for chunk_group_size in (1, 4):
        certificates.append(
            solve_gap_safe_option_acquisition(
                **_source_kwargs(problem),
                code_budget=int(problem["code_budget"]),
                scale_budget=int(problem["scale_budget"]),
                audit_threshold=float(problem["audit_threshold"]),
                frozen_incumbent=_frozen(problem),
                dual_grid=_dual_grid(),
                chunk_group_size=chunk_group_size,
            )
        )
    cert_small, cert_large = certificates
    assert cert_small.kept_mask_hash == cert_large.kept_mask_hash
    assert cert_small.lower_bound_hash == cert_large.lower_bound_hash
    assert cert_small.interval_width_max == cert_large.interval_width_max
    packed = bytes.fromhex(cert_small.kept_mask_packed_hex)
    offsets = np.frombuffer(bytes.fromhex(cert_small.lane_offsets_u64_hex), dtype="<u8")
    observed_kept = 0
    for group_index in range(cert_small.group_count):
        for state_index in (0, 1):
            lane_index = group_index * 2 + state_index
            start, stop = int(offsets[lane_index]), int(offsets[lane_index + 1])
            for prefix_index, absolute_index in enumerate(range(start, stop)):
                expected = bool(packed[absolute_index // 8] & (1 << (absolute_index % 8)))
                assert cert_small.is_kept_option(group_index, state_index, prefix_index) == expected
                observed_kept += int(expected)
    assert observed_kept == cert_small.kept_option_count


def test_gap_safe_option_acquisition_rejects_nonpositive_chunk_size() -> None:
    problem = _random_problem(2012)
    with np.testing.assert_raises_regex(ValueError, "chunk_group_size"):
        solve_gap_safe_option_acquisition(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=_dual_grid(),
            chunk_group_size=0,
        )


def test_gap_safe_option_acquisition_rejects_negative_dual_and_hash_mismatch() -> None:
    problem = _random_problem(1001)
    with np.testing.assert_raises_regex(ValueError, "non-negative"):
        solve_gap_safe_option_acquisition(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=((-1.0, 0.0, 0.0),),
            chunk_group_size=2,
        )


def test_directed_interval_screening_preserves_exact_rational_improvers() -> None:
    strict_route_count = 0
    deleted_case_count = 0
    for seed in range(96):
        problem = _random_problem(seed + 7000)
        cert = solve_gap_safe_option_acquisition(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(problem),
            dual_grid=_dual_grid(),
            chunk_group_size=2,
        )
        strict_signatures = _strict_improver_signatures_exact(
            problem,
            improvement_epsilon=cert.improvement_epsilon,
        )
        strict_route_count += len(strict_signatures)
        deleted_case_count += int(cert.safely_deleted_option_count > 0)
        for signature in strict_signatures:
            for group_index, (state_index, prefix_index) in enumerate(signature):
                assert cert.is_kept_option(group_index, state_index, prefix_index)
    assert strict_route_count > 0
    assert deleted_case_count > 0


def test_nonfinite_penalty_interval_disables_dual_and_keeps_all_options() -> None:
    problem = _random_problem(7012, group_count=2, coordinate_count=2)
    problem["code_budget"] = 1
    cert = solve_gap_safe_option_acquisition(
        **_source_kwargs(problem),
        code_budget=1,
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
        frozen_incumbent=_frozen(problem),
        dual_grid=((sys.float_info.max, 0.0, 0.0),),
        chunk_group_size=1,
    )
    assert cert.inactive_dual_point_count == 1
    assert cert.safely_deleted_option_count == 0


def test_numerically_borderline_strict_improver_is_not_deleted() -> None:
    problem = _random_problem(1003, group_count=1, coordinate_count=1)
    problem.update(
        {
            "scale_dev_costs": np.zeros((1, 2), dtype=np.float64),
            "scale_audit_costs": np.zeros((1, 2), dtype=np.float64),
            "dev_diag": np.ones((1, 1), dtype=np.float64),
            # The resulting action cost is about -1.5e-12: strictly below
            # the incumbent threshold (-1e-12), but less than 1e-12 below it.
            "dev_target": np.array([[0.5 + 1.5e-12]], dtype=np.float64),
            "dev_cross": np.zeros((1, 1), dtype=np.float64),
            "audit_diag": np.ones((1, 1), dtype=np.float64),
            "audit_target": np.full((1, 1), 0.5, dtype=np.float64),
            "audit_cross": np.zeros((1, 1), dtype=np.float64),
            "dev_state_residual": np.zeros((1, 2), dtype=np.float64),
            "audit_state_residual": np.zeros((1, 2), dtype=np.float64),
            "legal_minus": np.zeros((1, 1), dtype=np.bool_),
            "legal_plus": np.ones((1, 1), dtype=np.bool_),
            "code_budget": 1,
            "scale_budget": 0,
            "audit_threshold": 0.0,
            "incumbent_dev_cost": 0.0,
            "incumbent_audit_cost": 0.0,
            "event_order_keys": _event_order_keys(1, 1),
        }
    )
    cert = solve_gap_safe_option_acquisition(
        **_source_kwargs(problem),
        code_budget=1,
        scale_budget=0,
        audit_threshold=0.0,
        frozen_incumbent=_frozen(problem),
        dual_grid=((0.0, 0.0, 0.0),),
        chunk_group_size=1,
    )

    assert cert.interval_width_max > 0.0
    assert cert.is_kept_option(0, 0, 1)

    other = _random_problem(1002)
    with np.testing.assert_raises_regex(ValueError, "source hash"):
        solve_gap_safe_option_acquisition(
            **_source_kwargs(problem),
            code_budget=int(problem["code_budget"]),
            scale_budget=int(problem["scale_budget"]),
            audit_threshold=float(problem["audit_threshold"]),
            frozen_incumbent=_frozen(other),
            dual_grid=_dual_grid(),
            chunk_group_size=2,
        )
