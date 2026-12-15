from __future__ import annotations

import itertools
import math
import random

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import (
    Endpoint,
    RootPair,
    _actual_delta,
    best_pair_for_bucket,
    combine_stats,
    exact_row_group_oracle,
    exact_row_oracle,
    global_top_b_row_roots,
    two_fold_terms_from_tensors,
)
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta


def endpoint(col: int, *, delta: float, t0: float, t1: float, stable_id: str | None = None) -> Endpoint:
    return Endpoint(
        local_col=col,
        code=3,
        delta=delta,
        term0=t0,
        term1=t1,
        stable_id=stable_id or f"e{col:03d}",
    )


def brute_bucket(
    receivers: list[Endpoint],
    suppliers: list[Endpoint],
    *,
    module: str = "m",
    row: int = 0,
    group: int = 0,
    strict_safe: bool = True,
) -> RootPair | None:
    rows = []
    for receiver, supplier in itertools.product(receivers, suppliers):
        if receiver.local_col == supplier.local_col:
            continue
        delta = receiver.delta
        assert supplier.delta == -delta
        f0 = delta * receiver.term0 - delta * supplier.term0
        f1 = delta * receiver.term1 - delta * supplier.term1
        if strict_safe and not (f0 < 0.0 and f1 < 0.0):
            continue
        stable = f"{module}|r{row:05d}|g{group:04d}|recv{receiver.local_col:06d}|send{supplier.local_col:06d}"
        rows.append(
            RootPair(
                id=stable,
                module=module,
                row=row,
                group=group,
                receiver_col=receiver.local_col,
                supplier_col=supplier.local_col,
                delta=delta,
                fold_linear=(f0, f1),
                robust_cost=max(f0, f1),
                mean_cost=(f0 + f1) / 2.0,
                stable_pair_id=stable,
            )
        )
    return min(rows, key=lambda item: item.lex_key()) if rows else None


def assert_same_pair(left: RootPair | None, right: RootPair | None) -> None:
    if left is None or right is None:
        assert left is None and right is None
        return
    assert left.receiver_col == right.receiver_col
    assert left.supplier_col == right.supplier_col
    assert left.robust_cost == pytest.approx(right.robust_cost)
    assert left.mean_cost == pytest.approx(right.mean_cost)


def test_random_bucket_oracle_matches_bruteforce_for_signed_delta() -> None:
    rng = random.Random(7)
    for _case in range(200):
        delta = rng.choice([1.0, -1.0, 0.5, -0.5])
        n = rng.randint(2, 9)
        receivers = [
            endpoint(i, delta=delta, t0=rng.uniform(-3, 3), t1=rng.uniform(-3, 3))
            for i in range(n)
        ]
        suppliers = [
            endpoint(i, delta=-delta, t0=rng.uniform(-3, 3), t1=rng.uniform(-3, 3))
            for i in range(n)
        ]
        actual, stats = best_pair_for_bucket(
            module="m",
            row=0,
            group=0,
            receivers=receivers,
            suppliers=suppliers,
        )
        expected = brute_bucket(receivers, suppliers)
        assert_same_pair(actual, expected)
        assert stats == {"sorts": 1, "queries": n}


def test_boundary_tie_mean_and_stable_id_are_exact() -> None:
    # x = A1-A2 = 0; both suppliers are in z <= -x. They tie on B2/cost,
    # but supplier 1 has lower B1+B2 and must win.
    receiver = endpoint(0, delta=1.0, t0=-1.0, t1=-1.0)
    suppliers = [
        endpoint(1, delta=-1.0, t0=100.0, t1=0.0),  # B1=-100, B2=0
        endpoint(2, delta=-1.0, t0=1.0, t1=0.0),  # B1=-1, B2=0
    ]
    actual, _stats = best_pair_for_bucket(module="m", row=0, group=0, receivers=[receiver], suppliers=suppliers)
    expected = brute_bucket([receiver], suppliers)
    assert_same_pair(actual, expected)
    assert actual is not None
    assert actual.supplier_col == 1


def test_bucket_tie_uses_canonical_local_col_not_endpoint_stable_id() -> None:
    receiver = endpoint(0, delta=1.0, t0=-1.0, t1=-1.0, stable_id="receiver-z")
    suppliers = [
        endpoint(2, delta=-1.0, t0=1.0, t1=1.0, stable_id="supplier-a"),
        endpoint(1, delta=-1.0, t0=1.0, t1=1.0, stable_id="supplier-z"),
    ]
    actual, _stats = best_pair_for_bucket(module="m", row=0, group=0, receivers=[receiver], suppliers=suppliers)
    assert actual is not None
    assert actual.supplier_col == 1
    assert actual.stable_pair_id.endswith("|recv000000|send000001")


def test_self_exclusion_uses_top2_or_returns_none() -> None:
    receiver = endpoint(0, delta=1.0, t0=0.0, t1=0.0)
    self_supplier = endpoint(0, delta=-1.0, t0=100.0, t1=100.0)
    valid_supplier = endpoint(1, delta=-1.0, t0=2.0, t1=2.0)
    actual, _stats = best_pair_for_bucket(
        module="m",
        row=0,
        group=0,
        receivers=[receiver],
        suppliers=[self_supplier, valid_supplier],
    )
    assert actual is not None
    assert actual.supplier_col == 1
    none, _stats = best_pair_for_bucket(module="m", row=0, group=0, receivers=[receiver], suppliers=[self_supplier])
    assert none is None


def test_row_group_oracle_enforces_bf16_box_zero_and_negative_signed_delta() -> None:
    # Positive scale: +1 receiver delta, -1 supplier delta. Codes at 7/0 are box-rejected.
    result = exact_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4, 7, 0],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 5.0, -99.0, 99.0], [0.0, 5.0, -99.0, 99.0]),
    )
    assert result["best"] is not None
    assert result["best"].receiver_col == 0
    assert result["best"].supplier_col == 1
    assert result["stats"]["rejected_box"] == 2
    assert result["stats"]["materialized_pairs"] == 0

    # Negative scale makes receiver_direction=+1 actual signed delta negative.
    signed = exact_row_group_oracle(
        module="m",
        row=1,
        group=0,
        codes=[3, 4],
        scales=-1.0,
        zeros=0.0,
        fold_terms=([0.0, 5.0], [0.0, 5.0]),
    )
    assert signed["best"] is not None
    assert signed["best"].delta < 0.0
    assert signed["best"].fold_linear == pytest.approx((-5.0, -5.0))

    zero = exact_row_group_oracle(
        module="m",
        row=2,
        group=0,
        codes=[3, 4],
        scales=0.0,
        zeros=0.0,
        fold_terms=([0.0, 5.0], [0.0, 5.0]),
    )
    assert zero["best"] is None
    assert zero["stats"]["rejected_zero_delta"] == 4


def test_row_group_oracle_preserves_native_scale_dtype_for_bf16_delta() -> None:
    scale = torch.tensor(0.0036487579345703125, dtype=torch.float16)
    zero = torch.tensor(0)
    actual = _actual_delta(code=4, scale=scale, zero=zero, direction=1)
    expected = bf16_code_delta(scale, zero, 4, 1)
    assert actual == expected == 0.00372314453125
    assert actual != 0.00360107421875

    scale_point_one = torch.tensor(0.1, dtype=torch.float16)
    assert _actual_delta(code=1, scale=scale_point_one, zero=zero, direction=1) == bf16_code_delta(
        scale_point_one,
        zero,
        1,
        1,
    )


def test_row_group_oracle_counts_nonfinite_fold_terms_before_bucketing() -> None:
    result = exact_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([math.nan, 1.0], [0.0, 1.0]),
    )
    assert result["best"] is None
    assert result["stats"]["rejected_nonfinite"] == 2
    assert result["stats"]["receiver_endpoints"] == 1
    assert result["stats"]["supplier_endpoints"] == 1


def test_row_oracle_across_groups_and_global_top_b_certificate() -> None:
    group0 = exact_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 1.0], [0.0, 1.0]),
    )
    group1 = exact_row_group_oracle(
        module="m",
        row=0,
        group=1,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 3.0], [0.0, 3.0]),
        group_start_col=128,
    )
    row0 = exact_row_oracle([group0, group1])
    assert row0 is not None
    assert row0.group == 1
    roots = [
        row0,
        RootPair("r1", "m", 1, 0, 0, 1, 1.0, (-2.0, -2.0), -2.0, -2.0, "r1"),
        RootPair("r2", "m", 2, 0, 0, 1, 1.0, (-1.0, -1.0), -1.0, -1.0, "r2"),
    ]
    result = global_top_b_row_roots(roots, budget=2)
    assert result["selected_ids"] == [row0.id, "r1"]
    assert result["receipt"]["selected_U"] == pytest.approx(row0.robust_cost - 2.0)
    assert result["receipt"]["threshold_B_plus_1"] == [-1.0, -1.0, "r2"]
    assert result["receipt"]["exact_top_b_claimed"] is True


def test_row_oracle_rejects_mixed_module_rows() -> None:
    roots = [
        RootPair("a", "m", 0, 0, 0, 1, 1.0, (-2.0, -2.0), -2.0, -2.0, "a"),
        RootPair("b", "m", 1, 0, 0, 1, 1.0, (-3.0, -3.0), -3.0, -3.0, "b"),
    ]
    with pytest.raises(ValueError, match=r"same one \(module,row\)|share one"):
        exact_row_oracle(roots)


def test_global_top_b_rejects_extra_cross_row_conflicts() -> None:
    roots = [
        RootPair("a", "m", 0, 0, 0, 1, 1.0, (-3.0, -3.0), -3.0, -3.0, "a", ("shared",)),
        RootPair("b", "m", 1, 0, 0, 1, 1.0, (-2.0, -2.0), -2.0, -2.0, "b", ("shared",)),
        RootPair("c", "m", 2, 0, 0, 1, 1.0, (-1.0, -1.0), -1.0, -1.0, "c"),
    ]
    with pytest.raises(ValueError, match="cross-row conflicts"):
        global_top_b_row_roots(roots, budget=2)
    result = global_top_b_row_roots(roots, budget=2, reject_cross_row_conflicts=False)
    assert result["receipt"]["exact_top_b_claimed"] is False
    assert result["receipt"]["cross_row_conflicts_present"] is True


def test_global_top_b_rejects_unsafe_or_inconsistent_row_roots() -> None:
    safe = RootPair("safe", "m", 0, 0, 0, 1, 1.0, (-1.0, -2.0), -1.0, -1.5, "safe")
    unsafe = RootPair("unsafe", "m", 1, 0, 0, 1, 1.0, (-1.0, 0.0), 0.0, -0.5, "unsafe")
    with pytest.raises(ValueError, match="strict-safe"):
        global_top_b_row_roots([safe, unsafe], budget=1)

    nonfinite = RootPair("nan", "m", 1, 0, 0, 1, 1.0, (-1.0, math.nan), -1.0, -1.0, "nan")
    with pytest.raises(ValueError, match="finite"):
        global_top_b_row_roots([safe, nonfinite], budget=1)

    bad_robust = RootPair("bad-r", "m", 1, 0, 0, 1, 1.0, (-1.0, -2.0), -2.0, -1.5, "bad-r")
    with pytest.raises(ValueError, match="robust_cost inconsistent"):
        global_top_b_row_roots([safe, bad_robust], budget=1)

    bad_mean = RootPair("bad-m", "m", 1, 0, 0, 1, 1.0, (-1.0, -2.0), -1.0, -2.0, "bad-m")
    with pytest.raises(ValueError, match="mean_cost inconsistent"):
        global_top_b_row_roots([safe, bad_mean], budget=1)

    with pytest.raises(ValueError, match="not enough row roots"):
        global_top_b_row_roots([safe], budget=2)


def test_bucket_api_rejects_nonfinite_and_duplicate_endpoints() -> None:
    receiver = endpoint(0, delta=1.0, t0=-1.0, t1=-1.0)
    supplier = endpoint(1, delta=-1.0, t0=1.0, t1=1.0)
    with pytest.raises(ValueError, match="finite"):
        best_pair_for_bucket(
            module="m",
            row=0,
            group=0,
            receivers=[endpoint(0, delta=math.inf, t0=-1.0, t1=-1.0)],
            suppliers=[supplier],
        )
    with pytest.raises(ValueError, match="finite"):
        best_pair_for_bucket(
            module="m",
            row=0,
            group=0,
            receivers=[receiver],
            suppliers=[endpoint(1, delta=-1.0, t0=math.nan, t1=1.0)],
        )
    with pytest.raises(ValueError, match="duplicate coordinate"):
        best_pair_for_bucket(
            module="m",
            row=0,
            group=0,
            receivers=[receiver, endpoint(0, delta=1.0, t0=-2.0, t1=-2.0)],
            suppliers=[supplier],
        )


def test_combine_stats_keeps_materialized_pairs_zero() -> None:
    one = exact_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 1.0], [0.0, 1.0]),
    )
    two = exact_row_group_oracle(
        module="m",
        row=1,
        group=0,
        codes=[3, 4],
        scales=1.0,
        zeros=0.0,
        fold_terms=([0.0, 2.0], [0.0, 2.0]),
    )
    stats = combine_stats([one["stats"], two["stats"]])
    assert stats["visited_endpoints"] == 8
    assert stats["materialized_pairs"] == 0
    assert stats["sorts"] == 2
    assert stats["queries"] == 4


def test_two_fold_terms_helper_matches_one_backward_and_two_backward() -> None:
    torch.manual_seed(0)
    linear = torch.nn.Linear(3, 2, bias=False)
    x = torch.randn(2, 5, 3)

    y = linear(x)
    y.retain_grad()
    losses = y.square().sum(dim=(1, 2))
    losses.sum().backward()
    one_backward_terms = two_fold_terms_from_tensors(y.grad, x)

    separate = []
    for batch in range(2):
        linear.zero_grad(set_to_none=True)
        yb = linear(x[batch : batch + 1])
        yb.retain_grad()
        yb.square().sum().backward()
        separate.append(two_fold_terms_from_tensors(yb.grad, x[batch : batch + 1])[0])
    two_backward_terms = torch.stack(separate, dim=0)
    assert torch.allclose(one_backward_terms, two_backward_terms, atol=1e-6)


def test_two_fold_terms_helper_rejects_bad_shapes_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="rank-3"):
        two_fold_terms_from_tensors(torch.zeros(2, 3), torch.zeros(2, 3))
    gradients = torch.zeros(2, 3, 4)
    activations = torch.zeros(2, 4, 5)
    with pytest.raises(ValueError, match="share batch and token"):
        two_fold_terms_from_tensors(gradients, activations)
    gradients = torch.zeros(2, 3, 4)
    gradients[0, 0, 0] = math.inf
    with pytest.raises(ValueError, match="finite"):
        two_fold_terms_from_tensors(gradients, torch.zeros(2, 3, 5))
