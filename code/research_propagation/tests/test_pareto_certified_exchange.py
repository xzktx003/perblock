import pytest
import torch

import research_propagation.pareto_certified_exchange as pex
from research_propagation.pareto_certified_exchange import (
    PREFIX_RADII,
    best_certified_exchange,
    direct_exchange_delta,
    exchange_delta,
    is_feasible_exchange,
    linear_base_selection,
    pareto_certified_exchange_path,
    tensorize_candidates,
)
from research_propagation.root_lattice_code_transport import TransportCandidate, greedy_transport_selection


def candidate(
    id_: str,
    *,
    row: int,
    linear: tuple[float, float],
    features: tuple[tuple[float, ...], tuple[float, ...]],
) -> TransportCandidate:
    coord_a = ("m", row, 0, 2 * row)
    coord_b = ("m", row, 0, 2 * row + 1)
    return TransportCandidate(
        id=id_,
        coord_a=coord_a,
        coord_b=coord_b,
        direction_a=1,
        direction_b=-1,
        conflict_keys=(
            f"row:m:{row}",
            f"coord:m:{row}:0:{2 * row}",
            f"coord:m:{row}:0:{2 * row + 1}",
        ),
        fold_linear=linear,
        fold_lowrank_features=features,
    )


def exchange_pool():
    return [
        candidate("a", row=0, linear=(-10.0, -10.0), features=((10.0,), (10.0,))),
        candidate("b", row=1, linear=(-9.0, -9.0), features=((0.0,), (0.0,))),
        candidate("c", row=2, linear=(-8.0, -8.0), features=((-10.0,), (-10.0,))),
        candidate("d", row=3, linear=(-1.0, -1.0), features=((0.0,), (0.0,))),
    ]


def test_exchange_delta_matches_direct_recompute():
    tensorized = tensorize_candidates(exchange_pool())
    selected = [0, 1]

    certified = exchange_delta(tensorized, selected, 1, 2)
    direct = direct_exchange_delta(tensorized, selected, 1, 2)

    assert torch.allclose(certified, direct, atol=1e-12, rtol=0.0)
    assert certified.tolist() == pytest.approx([-49.0, -49.0])


def test_pareto_path_is_monotone_and_emits_prefixes():
    result = pareto_certified_exchange_path(exchange_pool(), budget=2, max_exchanges=16)

    assert len(result["exchange_history"]) == 1
    step = result["exchange_history"][0]
    assert step["out_id"] == "b"
    assert step["in_id"] == "c"
    assert all(after < before for before, after in zip(step["objectives_before"], step["objectives_after"]))
    assert set(result["prefix_selections"]) == {str(radius) for radius in PREFIX_RADII}
    assert result["prefix_selections"]["0"]["transport_ids"] == ["a", "b"]
    assert result["prefix_selections"]["1"]["transport_ids"] == ["a", "c"]
    assert result["prefix_selections"]["16"]["applied_exchanges"] == 1


def test_infeasible_exchange_is_rejected():
    pool = exchange_pool()
    pool.append(candidate("same-row", row=0, linear=(-100.0, -100.0), features=((-10.0,), (-10.0,))))
    tensorized = tensorize_candidates(pool)
    selected = [0, 1]
    same_row_index = tensorized.ids.index("same-row")

    assert is_feasible_exchange(tensorized.candidates, selected, 1, same_row_index) is False


def test_no_certificate_stops_without_exchange():
    pool = [
        candidate("a", row=0, linear=(-10.0, -10.0), features=((0.0,), (0.0,))),
        candidate("b", row=1, linear=(-9.0, -9.0), features=((0.0,), (0.0,))),
        candidate("c", row=2, linear=(-8.0, -8.0), features=((0.0,), (0.0,))),
    ]
    tensorized = tensorize_candidates(pool)

    assert best_certified_exchange(tensorized, [0, 1]) is None
    result = pareto_certified_exchange_path(pool, budget=2)
    assert result["exchange_history"] == []
    assert result["stopped_reason"] == "no_certified_exchange"


def test_input_permutation_does_not_change_output():
    pool = exchange_pool()

    left = pareto_certified_exchange_path(pool, budget=2)
    right = pareto_certified_exchange_path(list(reversed(pool)), budget=2)

    assert left["linear_base"]["transport_ids"] == right["linear_base"]["transport_ids"]
    assert left["exchange_history"] == right["exchange_history"]
    assert left["prefix_selections"] == right["prefix_selections"]


def test_linear_base_matches_root_linear_even_with_unbalanced_accumulation():
    pool = [
        candidate("a", row=0, linear=(-1.0, -1000.0), features=((0.0,), (0.0,))),
        candidate("b", row=1, linear=(0.0, 0.0), features=((0.0,), (0.0,))),
        candidate("c", row=2, linear=(-1000.0, 1.0), features=((0.0,), (0.0,))),
    ]

    pex_linear = linear_base_selection(pool, budget=2)
    root_linear = greedy_transport_selection(
        pool,
        budget=2,
        mode="linear",
        row_conflict=True,
        enforce_coordinate_conflict=True,
    )

    assert pex_linear["selected_ids"] == root_linear["selected_ids"]
    assert pex_linear["selected_ids"] == ["a", "b"]


def test_best_exchange_vectorized_path_does_not_call_pairwise_delta(monkeypatch):
    pool = [
        candidate(
            f"base-{index:03d}",
            row=index,
            linear=(-1000.0 + index, -1000.0 + index),
            features=((10.0,), (10.0,)),
        )
        for index in range(64)
    ]
    pool.extend(
        candidate(
            f"candidate-{index:03d}",
            row=64 + index,
            linear=(-1.0, -1.0),
            features=((-10.0,), (-10.0,)),
        )
        for index in range(320)
    )
    tensorized = tensorize_candidates(pool)
    selected = [tensorized.ids.index(f"base-{index:03d}") for index in range(64)]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("best_certified_exchange must use vectorized deltas")

    monkeypatch.setattr(pex, "exchange_delta", fail_if_called)
    exchange = best_certified_exchange(tensorized, selected)

    assert exchange is not None
    assert exchange["out_id"] == "base-063"
    assert exchange["in_id"] == "candidate-000"
    assert exchange["max_delta"] < -1e-12
