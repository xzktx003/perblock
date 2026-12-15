from __future__ import annotations

import itertools
import math
import random

import pytest
import torch

from research_propagation.certified_curvature_damped_root_oracle import (
    CurvatureEndpoint,
    CurvatureRootPair,
    best_curvature_pair_for_bucket,
    exact_curvature_row_group_oracle,
    exact_curvature_row_oracle,
    global_top_b_curvature_roots,
)
from research_propagation.certified_implicit_root_oracle import _stable_pair_id, exact_row_group_oracle
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta


def _legacy_id(module: str, row: int, group: int, receiver_col: int, supplier_col: int) -> str:
    return f"{module}|r{row:05d}|g{group:04d}|recv{receiver_col:06d}|send{supplier_col:06d}"


def brute_curvature(
    *,
    module: str,
    row: int,
    group: int,
    codes: list[int],
    scale: torch.Tensor | float,
    zero: torch.Tensor | float,
    fold_terms: tuple[list[float], list[float]],
    fold_energies: tuple[list[float], list[float]],
    betas: tuple[float, float],
    strict_safe: bool,
    group_start_col: int = 0,
) -> CurvatureRootPair | None:
    rows = []
    for receiver_local, receiver_code in enumerate(codes):
        if receiver_code >= 7:
            continue
        receiver_delta = bf16_code_delta(scale, zero, receiver_code, 1)
        if not math.isfinite(receiver_delta) or receiver_delta == 0.0:
            continue
        for supplier_local, supplier_code in enumerate(codes):
            if receiver_local == supplier_local or supplier_code <= 0:
                continue
            supplier_delta = bf16_code_delta(scale, zero, supplier_code, -1)
            if not math.isfinite(supplier_delta) or supplier_delta != -receiver_delta:
                continue
            recv_col = group_start_col + receiver_local
            supp_col = group_start_col + supplier_local
            linear = (
                receiver_delta * (fold_terms[0][receiver_local] - fold_terms[0][supplier_local]),
                receiver_delta * (fold_terms[1][receiver_local] - fold_terms[1][supplier_local]),
            )
            penalty = (
                betas[0] * receiver_delta * receiver_delta * (fold_energies[0][receiver_local] + fold_energies[0][supplier_local]),
                betas[1] * receiver_delta * receiver_delta * (fold_energies[1][receiver_local] + fold_energies[1][supplier_local]),
            )
            quadratic = (
                receiver_delta * receiver_delta * (fold_energies[0][receiver_local] + fold_energies[0][supplier_local]),
                receiver_delta * receiver_delta * (fold_energies[1][receiver_local] + fold_energies[1][supplier_local]),
            )
            majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
            if strict_safe and not (majorized[0] < 0.0 and majorized[1] < 0.0):
                continue
            rows.append(
                CurvatureRootPair(
                    id=_legacy_id(module, row, group, recv_col, supp_col),
                    module=module,
                    row=row,
                    group=group,
                    receiver_col=recv_col,
                    supplier_col=supp_col,
                    delta=receiver_delta,
                    fold_linear=linear,
                    fold_quadratic_energy=quadratic,
                    fold_penalty=penalty,
                    fold_majorized=majorized,
                    robust_cost=max(majorized),
                    mean_cost=sum(majorized) / 2.0,
                    stable_pair_id=_stable_pair_id(module, row, group, receiver_delta, recv_col, supp_col),
                )
            )
    return min(rows, key=lambda item: item.lex_key()) if rows else None


def assert_same(left: CurvatureRootPair | None, right: CurvatureRootPair | None) -> None:
    if left is None or right is None:
        assert left is None and right is None
        return
    assert left.id == right.id
    assert left.stable_pair_id == right.stable_pair_id
    assert left.receiver_col == right.receiver_col
    assert left.supplier_col == right.supplier_col
    assert left.fold_linear == pytest.approx(right.fold_linear)
    assert left.fold_quadratic_energy == pytest.approx(right.fold_quadratic_energy)
    assert left.fold_penalty == pytest.approx(right.fold_penalty)
    assert left.fold_majorized == pytest.approx(right.fold_majorized)
    assert left.robust_cost == pytest.approx(right.robust_cost)
    assert left.mean_cost == pytest.approx(right.mean_cost)


def test_random_small_oracle_matches_exhaustive_pairs() -> None:
    rng = random.Random(33)
    for case in range(100):
        n = rng.randint(2, 10)
        scale = torch.tensor(rng.choice([1.0, -1.0, 0.25]), dtype=torch.float16)
        zero = torch.tensor(rng.randrange(0, 2))
        codes = [rng.randrange(0, 8) for _ in range(n)]
        fold_terms = (
            [rng.uniform(-3, 3) for _ in range(n)],
            [rng.uniform(-3, 3) for _ in range(n)],
        )
        fold_energies = (
            [rng.uniform(0, 4) for _ in range(n)],
            [rng.uniform(0, 4) for _ in range(n)],
        )
        betas = (rng.uniform(0, 0.3), rng.uniform(0, 0.3))
        for strict_safe in (False, True):
            actual = exact_curvature_row_group_oracle(
                module="m",
                row=case,
                group=0,
                codes=codes,
                scales=scale,
                zeros=zero,
                fold_terms=fold_terms,
                fold_energies=fold_energies,
                betas=betas,
                strict_safe=strict_safe,
            )
            expected = brute_curvature(
                module="m",
                row=case,
                group=0,
                codes=codes,
                scale=scale,
                zero=zero,
                fold_terms=fold_terms,
                fold_energies=fold_energies,
                betas=betas,
                strict_safe=strict_safe,
            )
            assert_same(actual["best"], expected)
            assert actual["stats"]["materialized_pairs"] == 0


def test_beta_zero_matches_canonical_linear_oracle_exactly() -> None:
    codes = [3, 4, 2, 5]
    terms = ([0.0, 3.0, 1.0, 2.0], [0.0, 3.0, 1.0, 2.0])
    energies = ([99.0, 2.0, 3.0, 4.0], [88.0, 4.0, 3.0, 2.0])
    curved = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=codes,
        scales=1.0,
        zeros=0.0,
        fold_terms=terms,
        fold_energies=energies,
        betas=(0.0, 0.0),
        strict_safe=True,
    )["best"]
    canonical = exact_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=codes,
        scales=1.0,
        zeros=0.0,
        fold_terms=terms,
        strict_safe=True,
    )["best"]
    assert curved is not None and canonical is not None
    assert curved.id == canonical.id
    assert curved.stable_pair_id == canonical.stable_pair_id
    assert curved.fold_penalty == (0.0, 0.0)
    assert curved.fold_majorized == pytest.approx(canonical.fold_linear)
    assert curved.robust_cost == pytest.approx(canonical.robust_cost)


def test_random_beta_zero_matches_canonical_linear_oracle() -> None:
    rng = random.Random(57)
    for case in range(50):
        size = rng.randint(2, 12)
        codes = [rng.randrange(8) for _ in range(size)]
        scale = torch.tensor(rng.choice([-1.0, -0.25, 0.25, 1.0]), dtype=torch.float16)
        terms = (
            [rng.uniform(-2.0, 2.0) for _ in range(size)],
            [rng.uniform(-2.0, 2.0) for _ in range(size)],
        )
        energies = (
            [rng.uniform(0.0, 4.0) for _ in range(size)],
            [rng.uniform(0.0, 4.0) for _ in range(size)],
        )
        curved = exact_curvature_row_group_oracle(
            module="m",
            row=case,
            group=0,
            codes=codes,
            scales=scale,
            zeros=0.0,
            fold_terms=terms,
            fold_energies=energies,
            betas=(0.0, 0.0),
            strict_safe=bool(case % 2),
        )["best"]
        canonical = exact_row_group_oracle(
            module="m",
            row=case,
            group=0,
            codes=codes,
            scales=scale,
            zeros=0.0,
            fold_terms=terms,
            strict_safe=bool(case % 2),
        )["best"]
        if curved is None or canonical is None:
            assert curved is None and canonical is None
        else:
            assert curved.id == canonical.id
            assert curved.stable_pair_id == canonical.stable_pair_id
            assert curved.fold_majorized == pytest.approx(canonical.fold_linear)


def test_negative_signed_delta_and_known_quadratic_penalty() -> None:
    result = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 2],
        scales=-1.0,
        zeros=0.0,
        fold_terms=([0.0, 2.0], [0.0, 2.0]),
        fold_energies=([3.0, 5.0], [7.0, 11.0]),
        betas=(0.1, 0.2),
        strict_safe=False,
    )
    root = result["best"]
    assert root is not None
    assert root.delta < 0.0
    assert root.fold_linear == pytest.approx((-2.0, -2.0))
    assert root.fold_penalty == pytest.approx((0.8, 3.6))
    assert root.fold_majorized == pytest.approx((-1.2, 1.6))


def test_quadratic_remainder_factor_is_bounded_by_separable_energy() -> None:
    # L(y + delta_y) - L(y) = g*delta_y + H/2*delta_y^2 for this
    # scalar quadratic.  The oracle penalty uses H*d^2*(Ea+Eb), which
    # dominates H/2*d^2*(xa-xb)^2 by (xa-xb)^2 <= 2(xa^2+xb^2).
    x = [2.0, -1.0]
    gradient = 0.2
    hessian_norm = 0.7
    result = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=0.5,
        zeros=0.0,
        fold_terms=([gradient * value for value in x], [gradient * value for value in x]),
        fold_energies=([value * value for value in x], [value * value for value in x]),
        betas=(hessian_norm, hessian_norm),
        strict_safe=False,
    )
    root = result["best"]
    assert root is not None
    receiver = root.receiver_col
    supplier = root.supplier_col
    delta_y = root.delta * (x[receiver] - x[supplier])
    actual_quadratic_change = gradient * delta_y + 0.5 * hessian_norm * delta_y * delta_y
    exact_remainder = 0.5 * hessian_norm * delta_y * delta_y
    assert exact_remainder <= root.fold_penalty[0]
    assert actual_quadratic_change <= root.fold_majorized[0]


def test_strict_safe_uses_majorized_not_linear() -> None:
    unsafe = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 2.0], [0.0, 2.0]),
        fold_energies=([10.0, 10.0], [10.0, 10.0]),
        betas=(0.2, 0.2),
        strict_safe=True,
    )
    assert unsafe["best"] is None
    relaxed = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 2.0], [0.0, 2.0]),
        fold_energies=([10.0, 10.0], [10.0, 10.0]),
        betas=(0.2, 0.2),
        strict_safe=False,
    )
    assert relaxed["best"] is not None
    assert relaxed["best"].fold_linear == pytest.approx((-2.0, -2.0))
    assert relaxed["best"].fold_majorized == pytest.approx((2.0, 2.0))


def test_self_exclusion_and_stable_tie() -> None:
    result = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([-1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]),
        fold_energies=([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        betas=(0.0, 0.0),
        strict_safe=True,
    )
    assert result["best"] is not None
    assert result["best"].receiver_col == 0
    assert result["best"].supplier_col == 1


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"fold_terms": ([math.nan, 0.0], [0.0, 0.0])}, "fold_terms"),
        ({"fold_energies": ([-1.0, 0.0], [0.0, 0.0])}, "fold_energies"),
        ({"betas": (math.inf, 0.0)}, "betas"),
        ({"codes": [8, 1]}, r"\[0, 7\]"),
    ],
)
def test_rejects_nonfinite_or_illegal_inputs(kwargs, match) -> None:
    base = {
        "module": "m",
        "row": 0,
        "group": 0,
        "codes": [3, 4],
        "scales": 1.0,
        "zeros": 0.0,
        "fold_terms": ([0.0, 1.0], [0.0, 1.0]),
        "fold_energies": ([0.0, 0.0], [0.0, 0.0]),
        "betas": (0.0, 0.0),
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        exact_curvature_row_group_oracle(**base)


def test_prefix_suffix_boundary_matches_bruteforce() -> None:
    codes = [3, 4, 4]
    terms = ([-1.0, 1.0, 1.0], [-1.0, 1.0, 1.0])
    energies = ([0.0, 0.5, 0.5], [0.0, 0.5, 0.5])
    betas = (0.0, 0.0)
    actual = exact_curvature_row_group_oracle(
        module="m",
        row=2,
        group=0,
        codes=codes,
        scales=1.0,
        zeros=0.0,
        fold_terms=terms,
        fold_energies=energies,
        betas=betas,
        strict_safe=True,
    )["best"]
    expected = brute_curvature(
        module="m",
        row=2,
        group=0,
        codes=codes,
        scale=1.0,
        zero=0.0,
        fold_terms=terms,
        fold_energies=energies,
        betas=betas,
        strict_safe=True,
    )
    assert_same(actual, expected)


def test_direct_bucket_helper_rejects_duplicate_endpoint_columns() -> None:
    duplicate = CurvatureEndpoint(0, 3, 1.0, 0.0, 0.0, 0.0, 0.0)
    supplier = CurvatureEndpoint(1, 4, -1.0, 1.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="unique"):
        best_curvature_pair_for_bucket(
            module="m",
            row=0,
            group=0,
            receivers=[duplicate, duplicate],
            suppliers=[supplier],
            betas=(0.0, 0.0),
        )


def test_no_transformer_nll_certificate_claim_in_protocol() -> None:
    result = exact_curvature_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 1.0], [0.0, 1.0]),
        fold_energies=([0.0, 0.0], [0.0, 0.0]),
        betas=(0.0, 0.0),
    )
    assert result["protocol"] == "certified_curvature_damped_root_oracle_v1"
    assert "nll" not in result


def _row_root(
    *,
    module: str = "m",
    row: int,
    group: int = 0,
    linear: tuple[float, float],
    penalty: tuple[float, float],
    stable_id: str,
    conflicts: tuple[str, ...] = (),
) -> CurvatureRootPair:
    majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
    return CurvatureRootPair(
        id=f"{module}-r{row}-g{group}-{stable_id}",
        module=module,
        row=row,
        group=group,
        receiver_col=group * 2,
        supplier_col=group * 2 + 1,
        delta=1.0,
        fold_linear=linear,
        fold_quadratic_energy=penalty,
        fold_penalty=penalty,
        fold_majorized=majorized,
        robust_cost=max(majorized),
        mean_cost=sum(majorized) / 2.0,
        stable_pair_id=stable_id,
        conflict_keys=conflicts,
    )


def test_exact_curvature_row_oracle_minimizes_majorized_lex_key_across_groups() -> None:
    worse = _row_root(row=2, group=0, linear=(-5.0, -5.0), penalty=(4.8, 4.8), stable_id="worse")
    better = _row_root(row=2, group=1, linear=(-2.0, -2.0), penalty=(1.5, 1.5), stable_id="better")
    result = exact_curvature_row_oracle([{"best": worse}, None, better])
    assert result is better
    with pytest.raises(ValueError, match="share one"):
        exact_curvature_row_oracle([better, _row_root(row=3, linear=(-1.0, -1.0), penalty=(0.1, 0.1), stable_id="x")])


def test_global_top_b_curvature_roots_exact_accounting_and_thresholds() -> None:
    roots = [
        _row_root(row=0, linear=(-3.0, -2.0), penalty=(0.2, 0.4), stable_id="a"),
        _row_root(row=1, linear=(-2.0, -2.5), penalty=(0.2, 0.3), stable_id="b"),
        _row_root(row=2, linear=(-1.1, -1.2), penalty=(0.1, 0.1), stable_id="c"),
    ]
    result = global_top_b_curvature_roots(roots, budget=2)
    assert result["selected_ids"] == [roots[1].id, roots[0].id]
    receipt = result["receipt"]
    assert receipt["selected_U_majorized"] == pytest.approx(-3.4)
    assert receipt["selected_linear_fold_sums"] == pytest.approx([-5.0, -4.5])
    assert receipt["selected_quadratic_energy_fold_sums"] == pytest.approx([0.4, 0.7])
    assert receipt["selected_penalty_fold_sums"] == pytest.approx([0.4, 0.7])
    assert receipt["selected_majorized_fold_sums"] == pytest.approx([-4.6, -3.8])
    assert receipt["threshold_B"] == list(roots[0].lex_key())
    assert receipt["threshold_B_plus_1"] == list(roots[2].lex_key())
    assert receipt["exact_top_b_claimed"] is True
    assert receipt["exact_top_b_reason"] == "row_partitioned_local_majorizer_only"
    assert receipt["local_curvature_surrogate_only"] is True
    assert receipt["transformer_nll_certificate"] is False
    assert receipt["materialized_pairs"] == 0
    assert result["certificate"]["transformer_nll_certificate"] is False


def test_global_top_b_curvature_roots_hard_failures_and_cross_conflicts() -> None:
    first = _row_root(row=0, linear=(-2.0, -2.0), penalty=(0.1, 0.1), stable_id="a", conflicts=("shared",))
    second = _row_root(row=1, linear=(-1.5, -1.5), penalty=(0.1, 0.1), stable_id="b", conflicts=("shared",))
    with pytest.raises(ValueError, match="exact budget"):
        global_top_b_curvature_roots([first], budget=2)
    with pytest.raises(ValueError, match="cross-row"):
        global_top_b_curvature_roots([first, second], budget=1)
    relaxed = global_top_b_curvature_roots([first, second], budget=1, reject_cross_row_conflicts=False)
    assert relaxed["receipt"]["exact_top_b_claimed"] is False
    assert relaxed["receipt"]["cross_row_conflicts_present"] is True


@pytest.mark.parametrize(
    "root,match",
    [
        (_row_root(row=0, linear=(-1.0, -1.0), penalty=(-0.1, 0.0), stable_id="neg"), "nonnegative"),
        (_row_root(row=0, linear=(-1.0, -1.0), penalty=(1.0, 0.0), stable_id="unsafe"), "strict-safe"),
    ],
)
def test_global_top_b_curvature_roots_rejects_invalid_roots(root, match) -> None:
    with pytest.raises(ValueError, match=match):
        global_top_b_curvature_roots([root], budget=1)
