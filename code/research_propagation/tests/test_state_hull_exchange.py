import math
import random

import pytest

import research_propagation.state_hull_exchange as shre
from research_propagation.reached_state_exchange import (
    PREFIX_RADII,
    build_candidate_bank,
    exchange_is_feasible,
)
from research_propagation.root_lattice_code_transport import TransportCandidate


def candidate(id_: str, *, row: int, cols: tuple[int, int] | None = None, conflict: str | None = None) -> TransportCandidate:
    if cols is None:
        cols = (2 * row, 2 * row + 1)
    coord_a = ("m", row, 0, cols[0])
    coord_b = ("m", row, 0, cols[1])
    conflicts = [
        f"row:m:{row}",
        f"coord:m:{row}:0:{cols[0]}",
        f"coord:m:{row}:0:{cols[1]}",
    ]
    if conflict is not None:
        conflicts.append(conflict)
    return TransportCandidate(
        id=id_,
        coord_a=coord_a,
        coord_b=coord_b,
        direction_a=1,
        direction_b=-1,
        conflict_keys=tuple(conflicts),
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


def scalar_best(bank, selected, anchor_scores, base_scores, tolerance=1e-12):
    selected_set = set(selected)
    best = None
    for out_index in sorted(selected, key=lambda index: bank.ids[index]):
        for in_index, in_id in enumerate(bank.ids):
            if in_index in selected_set:
                continue
            if not exchange_is_feasible(bank, selected, out_index, in_index):
                continue
            delta = (
                anchor_scores[in_index][0] - anchor_scores[out_index][0],
                anchor_scores[in_index][1] - anchor_scores[out_index][1],
                base_scores[in_index][0] - base_scores[out_index][0],
                base_scores[in_index][1] - base_scores[out_index][1],
            )
            if all(value < -tolerance for value in delta):
                row = (max(delta), sum(delta) / 4.0, bank.ids[out_index], in_id, out_index, in_index, delta)
                if best is None or row[:4] < best[:4]:
                    best = row
    if best is None:
        return None
    max4, mean4, out_id, in_id, out_index, in_index, delta = best
    return {
        "out_index": out_index,
        "in_index": in_index,
        "out_id": out_id,
        "in_id": in_id,
        "four_delta": {
            "anchor": [delta[0], delta[1]],
            "base": [delta[2], delta[3]],
            "flat": list(delta),
        },
        "max4": max4,
        "mean4": mean4,
        "rank_key": [max4, mean4, out_id, in_id],
    }


def test_random_small_best_exchange_matches_scalar_exhaustive():
    rng = random.Random(321)
    for _case in range(20):
        pool = [candidate(f"c{i}", row=i) for i in range(7)]
        bank = build_candidate_bank(pool)
        selected = [bank.index_by_id["c0"], bank.index_by_id["c1"], bank.index_by_id["c2"]]
        anchor_scores = tuple((rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in bank.ids)
        base_scores = tuple((rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in bank.ids)

        assert shre.best_state_hull_exchange(bank, selected, anchor_scores, base_scores) == scalar_best(
            bank,
            selected,
            anchor_scores,
            base_scores,
        )


def test_exchange_requires_all_four_deltas_negative():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("bad-anchor", row=2), candidate("bad-base", row=3), candidate("ok", row=4)]
    bank = build_candidate_bank(pool)
    selected = [bank.index_by_id["a"], bank.index_by_id["b"]]
    anchor = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "bad-anchor": (-2.0, 1.0),
        "bad-base": (-3.0, -3.0),
        "ok": (-0.5, -0.5),
    }
    base = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "bad-anchor": (-3.0, -3.0),
        "bad-base": (-2.0, 1.0),
        "ok": (-0.5, -0.5),
    }

    best = shre.best_state_hull_exchange(
        bank,
        selected,
        tuple(anchor[item] for item in bank.ids),
        tuple(base[item] for item in bank.ids),
    )

    assert best["in_id"] == "ok"
    assert best["four_delta"]["flat"] == [-0.5, -0.5, -0.5, -0.5]


def test_rank_uses_max4_mean4_then_ids_for_ties():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2), candidate("d", row=3), candidate("e", row=4)]
    bank = build_candidate_bank(pool)
    selected = [bank.index_by_id["a"], bank.index_by_id["b"]]
    anchor = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "c": (-1.0, -1.0),
        "d": (-1.0, -2.0),
        "e": (-1.0, -2.0),
    }
    base = {
        "a": (0.0, 0.0),
        "b": (0.0, 0.0),
        "c": (-1.0, -1.0),
        "d": (-1.0, -2.0),
        "e": (-1.0, -2.0),
    }

    best = shre.best_state_hull_exchange(
        bank,
        selected,
        tuple(anchor[item] for item in bank.ids),
        tuple(base[item] for item in bank.ids),
    )

    assert best["rank_key"] == [-1.0, -1.5, "a", "d"]
    assert best["in_id"] == "d"


def test_conflicting_exchange_is_rejected_and_path_updates_feasibility():
    pool = [
        candidate("a", row=0),
        candidate("b", row=1),
        candidate("blocked-by-b", row=2, conflict="row:m:1"),
        candidate("ok1", row=3),
        candidate("ok2", row=4),
    ]
    scores = {
        "a": (0.0, 0.0),
        "b": (-100.0, -100.0),
        "blocked-by-b": (-10.0, -10.0),
        "ok1": (-2.0, -2.0),
        "ok2": (-3.0, -3.0),
    }

    result = shre.state_hull_exchange_path(
        pool,
        base_ids=["a", "b"],
        anchor_scores_by_id=scores,
        base_scores_by_id=scores,
        max_exchanges=2,
    )

    assert [step["in_id"] for step in result["exchange_history"]] == ["ok2"]
    assert result["prefix_selections"]["1"]["transport_ids"] == ["ok2", "b"]
    assert result["prefix_selections"]["16"]["applied_exchanges"] == 1


def test_path_outputs_prefixes_sums_diagnostics_and_structure_budget():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2)]
    anchor = {"a": (1.0, 2.0), "b": (3.0, 4.0), "c": (0.0, 1.0)}
    base = {"a": (2.0, 3.0), "b": (4.0, 5.0), "c": (0.5, 1.5)}

    result = shre.state_hull_exchange_path(
        pool,
        base_ids=["a", "b"],
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
    )

    assert result["protocol"] == shre.PROTOCOL
    assert set(result["prefix_selections"]) == {str(radius) for radius in PREFIX_RADII}
    assert result["exchange_history"][0]["four_delta"]["flat"] == [-3.0, -3.0, -3.5, -3.5]
    before = result["exchange_history"][0]["state_hull_score_sums_before"]["flat"]
    after = result["exchange_history"][0]["state_hull_score_sums_after"]["flat"]
    assert all(a < b for b, a in zip(before, after))
    assert len(result["prefix_selections"]["0"]["transport_ids"]) == 2
    assert len(result["prefix_selections"]["1"]["transport_ids"]) == 2
    assert result["state_hull_diagnostics"]["initial_feasible_exchange_count"] == 2
    assert result["state_hull_diagnostics"]["state_hull_descent_count"] == 2


def test_input_order_permutation_is_deterministic():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2), candidate("d", row=3)]
    anchor = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (-2.0, -2.0), "d": (-3.0, -3.0)}
    base = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (-2.0, -2.0), "d": (-3.0, -3.0)}

    left = shre.state_hull_exchange_path(pool, base_ids=["a", "b"], anchor_scores_by_id=anchor, base_scores_by_id=base)
    right = shre.state_hull_exchange_path(list(reversed(pool)), base_ids=["b", "a"], anchor_scores_by_id=anchor, base_scores_by_id=base)

    assert left["exchange_history"] == right["exchange_history"]
    assert left["prefix_selections"] == right["prefix_selections"]


def test_missing_nan_and_invalid_base_structure_are_rejected():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("same-row", row=0, cols=(10, 11))]
    valid = {"a": (0.0, 0.0), "b": (0.0, 0.0), "same-row": (-1.0, -1.0)}

    with pytest.raises(ValueError, match="scores missing candidate ids"):
        shre.state_hull_exchange_path(
            pool,
            base_ids=["a", "b"],
            anchor_scores_by_id={"a": (0.0, 0.0), "b": (0.0, 0.0)},
            base_scores_by_id=valid,
        )
    with pytest.raises(ValueError, match="finite"):
        shre.state_hull_exchange_path(
            pool,
            base_ids=["a", "b"],
            anchor_scores_by_id={**valid, "same-row": (math.nan, 0.0)},
            base_scores_by_id=valid,
        )
    with pytest.raises(ValueError, match="module row"):
        shre.state_hull_exchange_path(
            pool,
            base_ids=["a", "same-row"],
            anchor_scores_by_id=valid,
            base_scores_by_id=valid,
        )


def test_no_feasible_exchange_stops_cleanly():
    pool = [candidate("a", row=0), candidate("b", row=1), candidate("c", row=2)]
    anchor = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (-1.0, -1.0)}
    base = {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (1.0, 1.0)}

    result = shre.state_hull_exchange_path(
        pool,
        base_ids=["a", "b"],
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
    )

    assert result["exchange_history"] == []
    assert result["stopped_reason"] == "no_certified_state_hull_exchange"
    assert result["prefix_selections"]["16"]["transport_ids"] == ["a", "b"]


def test_max_exchange_budget_stops_at_sixteen():
    pool = [candidate(f"base-{i:03d}", row=i) for i in range(20)]
    pool.extend(candidate(f"in-{i:03d}", row=20 + i) for i in range(20))
    scores = {item.id: ((0.0, 0.0) if item.id.startswith("base") else (-10.0 - int(item.id[-3:]), -10.0 - int(item.id[-3:]))) for item in pool}

    result = shre.state_hull_exchange_path(
        pool,
        base_ids=[f"base-{i:03d}" for i in range(20)],
        anchor_scores_by_id=scores,
        base_scores_by_id=scores,
        max_exchanges=16,
    )

    assert len(result["exchange_history"]) == 16
    assert result["stopped_reason"] == "max_exchanges"
