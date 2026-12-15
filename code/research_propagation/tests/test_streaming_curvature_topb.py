from __future__ import annotations

import math
import random

import pytest

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair, global_top_b_curvature_roots
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB, streaming_curvature_top_b_from_chunks


def root(
    *,
    module: str = "m",
    row: int,
    robust: float = -1.0,
    mean: float | None = None,
    stable: str | None = None,
    conflict_keys: tuple[str, ...] = (),
) -> CurvatureRootPair:
    mean = robust if mean is None else mean
    major0 = robust
    major1 = 2.0 * mean - robust
    if max(major0, major1) != robust:
        major0, major1 = major1, major0
    penalty0 = 0.1 + (row % 3) * 0.01
    penalty1 = 0.2 + (row % 5) * 0.01
    linear = (major0 - penalty0, major1 - penalty1)
    quadratic = (penalty0 * 10.0, penalty1 * 10.0)
    stable_pair_id = stable or f"{module}|r{row:05d}|g0000|d3ff0000000000000|recv000000|send000001"
    return CurvatureRootPair(
        id=f"{module}|r{row:05d}|g0000|recv000000|send000001",
        module=module,
        row=row,
        group=0,
        receiver_col=0,
        supplier_col=1,
        delta=1.0,
        fold_linear=linear,
        fold_quadratic_energy=quadratic,
        fold_penalty=(penalty0, penalty1),
        fold_majorized=(major0, major1),
        robust_cost=max(major0, major1),
        mean_cost=(major0 + major1) / 2.0,
        stable_pair_id=stable_pair_id,
        conflict_keys=conflict_keys,
    )


def chunk(module: str, start: int, stop: int, roots: list[CurvatureRootPair]):
    return {"module": module, "row_start": start, "row_stop": stop, "roots": roots}


def test_streaming_random_chunks_match_full_global_top_b() -> None:
    rng = random.Random(123)
    roots = []
    for row in range(31):
        major0 = rng.uniform(-5.0, -0.1)
        major1 = rng.uniform(-5.0, -0.1)
        roots.append(root(module="m", row=row, robust=max(major0, major1), mean=(major0 + major1) / 2.0))
    chunks = [
        chunk("m", 0, 7, roots[0:7]),
        chunk("m", 7, 19, roots[7:19]),
        chunk("m", 19, 31, roots[19:31]),
    ]
    actual = streaming_curvature_top_b_from_chunks(chunks, budget=6)
    expected = global_top_b_curvature_roots(roots, budget=6)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["selected_linear_fold_sums"] == pytest.approx(expected["receipt"]["selected_linear_fold_sums"])
    assert actual["receipt"]["selected_quadratic_energy_fold_sums"] == pytest.approx(
        expected["receipt"]["selected_quadratic_energy_fold_sums"]
    )
    assert actual["receipt"]["selected_penalty_fold_sums"] == pytest.approx(expected["receipt"]["selected_penalty_fold_sums"])
    assert actual["receipt"]["selected_majorized_fold_sums"] == pytest.approx(expected["receipt"]["selected_majorized_fold_sums"])
    assert actual["receipt"]["selected_U_majorized"] == pytest.approx(expected["receipt"]["selected_U_majorized"])
    assert actual["receipt"]["threshold_B"] == list(expected["receipt"]["threshold_B"])
    assert actual["receipt"]["threshold_B_plus_1"] == list(expected["receipt"]["threshold_B_plus_1"])
    assert actual["receipt"]["exact_top_b_claimed"] is True
    assert actual["receipt"]["exact_top_b_reason"] == "streaming_row_partitioned_local_majorizer_only"
    assert actual["receipt"]["transformer_nll_certificate"] is False
    assert actual["receipt"]["materialized_pairs"] == 0
    assert actual["receipt"]["max_retained"] <= 7


def test_threshold_b_plus_one_underfill_and_ties() -> None:
    roots = [
        root(row=0, robust=-2.0, mean=-2.0, stable="c"),
        root(row=1, robust=-2.0, mean=-2.0, stable="a"),
        root(row=2, robust=-2.0, mean=-2.0, stable="b"),
        root(row=3, robust=-1.0, mean=-1.0, stable="d"),
    ]
    result = streaming_curvature_top_b_from_chunks([chunk("m", 0, 4, roots)], budget=2)
    assert result["selected_ids"] == [roots[1].id, roots[2].id]
    assert result["receipt"]["threshold_B"] == [-2.0, -2.0, "b"]
    assert result["receipt"]["threshold_B_plus_1"] == [-2.0, -2.0, "c"]
    with pytest.raises(ValueError, match="not enough row roots"):
        streaming_curvature_top_b_from_chunks([chunk("m", 0, 1, [roots[0]])], budget=2)


def test_malformed_roots_and_overlapping_chunks_are_rejected() -> None:
    good = root(row=0)
    with pytest.raises(TypeError, match="CurvatureRootPair"):
        streaming_curvature_top_b_from_chunks([chunk("m", 0, 1, [object()])], budget=1)
    with pytest.raises(ValueError, match="module"):
        streaming_curvature_top_b_from_chunks([chunk("m", 0, 1, [root(module="other", row=0)])], budget=1)
    with pytest.raises(ValueError, match="row range"):
        streaming_curvature_top_b_from_chunks([chunk("m", 1, 2, [root(row=0)])], budget=1)
    with pytest.raises(ValueError, match="same row"):
        streaming_curvature_top_b_from_chunks([chunk("m", 0, 1, [good, root(row=0, stable="z")])], budget=1)
    with pytest.raises(ValueError, match="overlapping"):
        streaming_curvature_top_b_from_chunks(
            [chunk("m", 0, 2, [root(row=0)]), chunk("m", 1, 3, [root(row=2)])],
            budget=1,
        )
    with pytest.raises(ValueError, match="conflict_keys"):
        streaming_curvature_top_b_from_chunks([chunk("m", 0, 1, [root(row=0, conflict_keys=("x",))])], budget=1)


@pytest.mark.parametrize(
    "bad_root,match",
    [
        (root(row=0, robust=0.0), "strict-safe"),
        (
            CurvatureRootPair(
                id="bad",
                module="m",
                row=0,
                group=0,
                receiver_col=0,
                supplier_col=1,
                delta=1.0,
                fold_linear=(-1.0, -1.0),
                fold_quadratic_energy=(1.0, 1.0),
                fold_penalty=(0.5, 0.5),
                fold_majorized=(-0.1, -0.5),
                robust_cost=-0.5,
                mean_cost=-0.3,
                stable_pair_id="bad",
            ),
            "linear plus penalty|robust_cost",
        ),
        (
            CurvatureRootPair(
                id="bad",
                module="m",
                row=0,
                group=0,
                receiver_col=0,
                supplier_col=1,
                delta=1.0,
                fold_linear=(-1.0, -1.0),
                fold_quadratic_energy=(math.inf, 1.0),
                fold_penalty=(0.5, 0.5),
                fold_majorized=(-0.5, -0.5),
                robust_cost=-0.5,
                mean_cost=-0.5,
                stable_pair_id="bad",
            ),
            "finite",
        ),
    ],
)
def test_score_validation_rejects_malformed_accounting(bad_root: CurvatureRootPair, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        streaming_curvature_top_b_from_chunks([chunk("m", 0, 1, [bad_root])], budget=1)


def test_retained_count_stays_bounded_for_large_stream() -> None:
    selector = StreamingCurvatureTopB(budget=3)
    for start in range(0, 100, 5):
        selector.add_chunk(
            module="m",
            row_start=start,
            row_stop=start + 5,
            roots=[root(row=row, robust=-1.0 - row * 0.01) for row in range(start, start + 5)],
        )
    result = selector.finalize()
    assert result["receipt"]["total_row_roots"] == 100
    assert result["receipt"]["total_chunks"] == 20
    assert result["receipt"]["max_retained"] <= 4
    assert result["receipt"]["retained_bound"] == 4
    assert result["selected_ids"] == [root(row=99, robust=-1.99).id, root(row=98, robust=-1.98).id, root(row=97, robust=-1.97).id]


def test_rejected_chunk_does_not_partially_mutate_stream_state() -> None:
    selector = StreamingCurvatureTopB(budget=1)
    with pytest.raises(ValueError, match="same row"):
        selector.add_chunk(module="m", row_start=0, row_stop=1, roots=[root(row=0), root(row=0, stable="z")])
    selector.add_chunk(module="m", row_start=0, row_stop=1, roots=[root(row=0)])
    result = selector.finalize()
    assert result["receipt"]["total_chunks"] == 1
    assert result["receipt"]["total_row_roots"] == 1
