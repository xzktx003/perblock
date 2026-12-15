import random
import time

import pytest

import research_propagation.reached_state_exchange as rse
from research_propagation.reached_state_exchange import (
    PREFIX_RADII,
    best_reached_exchange,
    build_candidate_bank,
    exchange_delta,
    exchange_is_feasible,
    initial_exchange_diagnostics,
    reached_state_exchange_path,
)
from research_propagation.root_lattice_code_transport import TransportCandidate


def candidate(id_: str, *, row: int, cols: tuple[int, int] | None = None) -> TransportCandidate:
    if cols is None:
        cols = (2 * row, 2 * row + 1)
    coord_a = ("m", row, 0, cols[0])
    coord_b = ("m", row, 0, cols[1])
    return TransportCandidate(
        id=id_,
        coord_a=coord_a,
        coord_b=coord_b,
        direction_a=1,
        direction_b=-1,
        conflict_keys=(
            f"row:m:{row}",
            f"coord:m:{row}:0:{cols[0]}",
            f"coord:m:{row}:0:{cols[1]}",
        ),
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


def scalar_best(bank, selected, scores, tolerance=1e-12):
    selected_set = set(selected)
    best = None
    for out_index in sorted(selected, key=lambda index: bank.ids[index]):
        for in_index, in_id in enumerate(bank.ids):
            if in_index in selected_set:
                continue
            if not exchange_is_feasible(bank, selected, out_index, in_index):
                continue
            delta = exchange_delta(scores, out_index, in_index)
            if delta[0] < -tolerance and delta[1] < -tolerance:
                row = (max(delta), bank.ids[out_index], in_id, out_index, in_index, delta)
                if best is None or row[:3] < best[:3]:
                    best = row
    if best is None:
        return None
    max_delta, out_id, in_id, out_index, in_index, delta = best
    return {
        "out_index": out_index,
        "in_index": in_index,
        "out_id": out_id,
        "in_id": in_id,
        "fold_delta": [delta[0], delta[1]],
        "max_delta": max_delta,
    }


def test_random_small_best_exchange_matches_scalar_exhaustive():
    rng = random.Random(123)
    for _case in range(20):
        pool = [candidate(f"c{i}", row=i) for i in range(7)]
        bank = build_candidate_bank(pool)
        selected = [bank.index_by_id["c0"], bank.index_by_id["c1"], bank.index_by_id["c2"]]
        scores = tuple((rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in bank.ids)

        assert best_reached_exchange(bank, selected, scores) == scalar_best(bank, selected, scores)


def test_optimized_best_and_diagnostics_do_not_call_validate_selection_per_pair(monkeypatch):
    pool = [candidate(f"c{i:03d}", row=i) for i in range(384)]
    bank = build_candidate_bank(pool)
    selected = [bank.index_by_id[f"c{i:03d}"] for i in range(64)]
    scores = tuple((0.0, 0.0) if index < 64 else (-1.0, -1.0) for index, _id in enumerate(bank.ids))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("optimized exchange scan must not validate every pair")

    monkeypatch.setattr(rse, "validate_selection", fail_if_called)

    best = best_reached_exchange(bank, selected, scores)
    diagnostic = initial_exchange_diagnostics(bank, selected, anchor_scores=scores, reached_scores=scores)

    assert best["out_id"] == "c000"
    assert best["in_id"] == "c064"
    assert diagnostic["initial_feasible_exchange_count"] == 64 * (384 - 64)


def test_exchange_requires_both_folds_negative_and_uses_tie_break():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2), candidate("d", row=3)]
    bank = build_candidate_bank(pool)
    selected = [bank.index_by_id["a"], bank.index_by_id["b"]]
    scores = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "c": (-1.0, 0.5),
        "d": (-0.25, -0.25),
    }

    best = best_reached_exchange(bank, selected, tuple(scores[item] for item in bank.ids))

    assert best["out_id"] == "a"
    assert best["in_id"] == "d"
    assert best["fold_delta"] == [-0.25, -0.25]


def test_conflicting_exchange_is_rejected_even_with_better_scores():
    same_row_and_conflict_b = TransportCandidate(
        id="same-row-a",
        coord_a=("m", 0, 0, 10),
        coord_b=("m", 0, 0, 11),
        direction_a=1,
        direction_b=-1,
        conflict_keys=("row:m:0", "coord:m:1:0:2", "custom"),
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )
    pool = [
        candidate("a", row=0),
        candidate("b", row=1),
        same_row_and_conflict_b,
        candidate("ok", row=2),
    ]
    bank = build_candidate_bank(pool)
    selected = [bank.index_by_id["a"], bank.index_by_id["b"]]
    scores = tuple(
        {
            "a": (0.0, 0.0),
            "b": (0.0, 0.0),
            "same-row-a": (-100.0, -100.0),
            "ok": (-1.0, -1.0),
        }[item]
        for item in bank.ids
    )

    best = best_reached_exchange(bank, selected, scores)

    assert best["in_id"] == "ok"
    assert exchange_is_feasible(bank, selected, bank.index_by_id["b"], bank.index_by_id["same-row-a"]) is False


def test_path_is_monotone_emits_prefixes_and_removed_candidate_can_be_feasible_again():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2), candidate("d", row=3)]
    reached = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "c": (-2.0, -2.0),
        "d": (-3.0, -3.0),
    }

    result = reached_state_exchange_path(pool, base_ids=["a", "b"], reached_scores_by_id=reached, max_exchanges=2)

    assert [step["in_id"] for step in result["exchange_history"]] == ["d", "c"]
    for step in result["exchange_history"]:
        assert all(after < before for before, after in zip(step["reached_score_sums_before"], step["reached_score_sums_after"]))
    assert set(result["prefix_selections"]) == {str(radius) for radius in PREFIX_RADII}
    assert result["prefix_selections"]["0"]["transport_ids"] == ["a", "b"]
    assert result["prefix_selections"]["1"]["transport_ids"] == ["d", "b"]
    assert result["prefix_selections"]["16"]["applied_exchanges"] == 2
    bank = build_candidate_bank(pool)
    selected_after_first = [bank.index_by_id["a"], bank.index_by_id["d"]]
    assert exchange_is_feasible(bank, selected_after_first, bank.index_by_id["d"], bank.index_by_id["b"]) is True


def test_input_order_permutation_does_not_change_path():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2), candidate("d", row=3)]
    reached = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "c": (-2.0, -2.0),
        "d": (-3.0, -3.0),
    }

    left = reached_state_exchange_path(pool, base_ids=["a", "b"], reached_scores_by_id=reached, max_exchanges=2)
    right = reached_state_exchange_path(list(reversed(pool)), base_ids=["a", "b"], reached_scores_by_id=reached, max_exchanges=2)

    assert left["exchange_history"] == right["exchange_history"]
    assert left["prefix_selections"] == right["prefix_selections"]


def test_initial_diagnostics_reports_aggregate_sign_and_jaccard():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2), candidate("d", row=3)]
    bank = build_candidate_bank(pool)
    base = [bank.index_by_id["a"], bank.index_by_id["b"]]
    anchor = tuple({"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (-1.0, -1.0), "d": (1.0, 1.0)}[item] for item in bank.ids)
    reached = tuple({"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (1.0, 1.0), "d": (-1.0, -1.0)}[item] for item in bank.ids)

    diagnostic = initial_exchange_diagnostics(bank, base, anchor_scores=anchor, reached_scores=reached)

    assert diagnostic["initial_feasible_exchange_count"] == 4
    assert diagnostic["fold_sign_flip_rate"] == [1.0, 1.0]
    assert diagnostic["anchor_dual_descent_count"] == 2
    assert diagnostic["reached_dual_descent_count"] == 2
    assert diagnostic["dual_descent_jaccard"] == 0.0


def test_reached_state_exchange_path_includes_diagnostics_when_anchor_scores_are_supplied():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2)]
    reached = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (-1.0, -1.0)}
    anchor = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (1.0, 1.0)}

    result = reached_state_exchange_path(
        pool,
        base_ids=["a", "b"],
        reached_scores_by_id=reached,
        anchor_scores_by_id=anchor,
    )

    assert result["initial_exchange_diagnostics"]["initial_feasible_exchange_count"] == 2
    assert result["exchange_history"][0]["in_id"] == "c"


def test_invalid_base_conflict_is_rejected():
    pool = [candidate("a", row=0), candidate("same-row", row=0, cols=(10, 11)), candidate("c", row=2)]
    with pytest.raises(ValueError, match="module row"):
        reached_state_exchange_path(
            pool,
            base_ids=["a", "same-row"],
            reached_scores_by_id={"a": (0.0, 0.0), "same-row": (0.0, 0.0), "c": (-1.0, -1.0)},
        )


def test_large_synthetic_16128_candidates_cpu_path_is_bounded():
    count = 16_128
    budget = 128
    pool = [candidate(f"base-{index:05d}", row=index) for index in range(budget)]
    pool.extend(candidate(f"in-{index:05d}", row=budget + index) for index in range(count - budget))
    reached = {
        item.id: ((0.0, 0.0) if item.id.startswith("base-") else (-1.0, -1.0))
        for item in pool
    }

    started = time.perf_counter()
    result = reached_state_exchange_path(
        pool,
        base_ids=[f"base-{index:05d}" for index in range(budget)],
        reached_scores_by_id=reached,
        max_exchanges=16,
        anchor_scores_by_id=reached,
    )
    elapsed = time.perf_counter() - started

    assert len(result["exchange_history"]) == 16
    assert result["stopped_reason"] == "max_exchanges"
    assert result["initial_exchange_diagnostics"]["initial_feasible_exchange_count"] == budget * (count - budget)
    assert elapsed < 30.0
