from __future__ import annotations

import inspect
import math
import random

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import RootPair, exact_row_group_oracle, exact_row_oracle
from research_propagation.collect_ciro_full_root_rmq import (
    GROUP_SIZE,
    RMQ_LEVELS,
    batched_w3_g128_row_chunk_oracle_rmq,
)
from research_propagation.collect_ciro_full_root_streaming import batched_w3_g128_row_chunk_oracle


def _canonical_roots(
    *,
    module: str,
    row_start: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    strict_safe: bool,
) -> list[RootPair]:
    rows, in_features = codes.shape
    groups = in_features // GROUP_SIZE
    roots = []
    for row in range(rows):
        group_results = []
        for group in range(groups):
            start = group * GROUP_SIZE
            stop = start + GROUP_SIZE
            group_results.append(
                exact_row_group_oracle(
                    module=module,
                    row=row_start + row,
                    group=group,
                    codes=codes[row, start:stop].tolist(),
                    scales=scales[row, group],
                    zeros=zeros[row, group],
                    fold_terms=(fold_terms[0, row, start:stop].tolist(), fold_terms[1, row, start:stop].tolist()),
                    group_start_col=start,
                    strict_safe=strict_safe,
                )
            )
        root = exact_row_oracle(group_results)
        if root is not None:
            roots.append(root)
    return roots


def _assert_roots_equal(left: list[RootPair], right: list[RootPair]) -> None:
    assert [root.id for root in left] == [root.id for root in right]
    for a, b in zip(left, right, strict=True):
        assert a.receiver_col == b.receiver_col
        assert a.supplier_col == b.supplier_col
        assert a.stable_pair_id == b.stable_pair_id
        assert a.fold_linear == pytest.approx(b.fold_linear)
        assert a.robust_cost == pytest.approx(b.robust_cost)
        assert a.mean_cost == pytest.approx(b.mean_cost)


@pytest.mark.parametrize("strict_safe", [True, False])
def test_random_rmq_matches_canonical_and_previous_batched(strict_safe: bool) -> None:
    rng = random.Random(41 + int(strict_safe))
    for case in range(6):
        rows = rng.randint(1, 4)
        groups = rng.randint(1, 4)
        codes = torch.tensor(
            [[rng.randrange(0, 8) for _ in range(groups * GROUP_SIZE)] for _ in range(rows)],
            dtype=torch.long,
        )
        scales = torch.tensor(
            [[rng.choice([1.0, -1.0, 0.25, -0.5]) for _group in range(groups)] for _row in range(rows)],
            dtype=torch.float16,
        )
        zeros = torch.tensor([[rng.randrange(0, 2) for _group in range(groups)] for _row in range(rows)], dtype=torch.long)
        fold_terms = torch.randn(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(case + 99))
        rmq = batched_w3_g128_row_chunk_oracle_rmq(
            module_name="m",
            row_start=case,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            strict_safe=strict_safe,
        )
        previous = batched_w3_g128_row_chunk_oracle(
            module_name="m",
            row_start=case,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            strict_safe=strict_safe,
        )
        canonical = _canonical_roots(
            module="m",
            row_start=case,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            strict_safe=strict_safe,
        )
        _assert_roots_equal(rmq["row_roots"], previous["row_roots"])
        _assert_roots_equal(rmq["row_roots"], canonical)
        assert rmq["stats"]["materialized_pairs"] == 0
        assert rmq["stats"]["rmq_levels"] == RMQ_LEVELS
        assert rmq["stats"]["tensor_sort_calls"] == 7


def test_boundary_self_exclusion_and_stable_tie() -> None:
    codes = torch.full((1, GROUP_SIZE), 2, dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 4
    codes[0, 2] = 4
    scales = torch.ones((1, 1), dtype=torch.float32)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE)
    fold_terms[:, 0, 0] = -1.0
    fold_terms[:, 0, 1] = 1.0
    fold_terms[:, 0, 2] = 1.0
    rmq = batched_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    previous = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    _assert_roots_equal(rmq["row_roots"], previous["row_roots"])
    assert rmq["row_roots"][0].receiver_col == 0
    assert rmq["row_roots"][0].supplier_col == 1


def test_negative_scale_and_nonfinite_terms_match_previous_batched() -> None:
    codes = torch.zeros((2, GROUP_SIZE), dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 2
    codes[1, 0] = 3
    codes[1, 1] = 2
    scales = torch.tensor([[-1.0], [1.0]], dtype=torch.float16)
    zeros = torch.zeros((2, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 2, GROUP_SIZE)
    fold_terms[:, 0, 0] = 0.0
    fold_terms[:, 0, 1] = 5.0
    fold_terms[:, 1, 0] = -1.0
    fold_terms[:, 1, 1] = 1.0
    fold_terms[0, 1, 1] = math.nan
    rmq = batched_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    previous = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    _assert_roots_equal(rmq["row_roots"], previous["row_roots"])
    assert rmq["row_roots"][0].delta < 0.0


def test_rejects_bad_codes_like_batched_core() -> None:
    codes = torch.zeros((1, GROUP_SIZE), dtype=torch.float32)
    with pytest.raises(ValueError, match="integer dtype"):
        batched_w3_g128_row_chunk_oracle_rmq(
            module_name="m",
            row_start=0,
            codes=codes,
            scales=torch.ones((1, 1)),
            zeros=torch.zeros((1, 1), dtype=torch.long),
            fold_terms=torch.zeros(2, 1, GROUP_SIZE),
        )
    bad = torch.zeros((1, GROUP_SIZE), dtype=torch.long)
    bad[0, 0] = 8
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        batched_w3_g128_row_chunk_oracle_rmq(
            module_name="m",
            row_start=0,
            codes=bad,
            scales=torch.ones((1, 1)),
            zeros=torch.zeros((1, 1), dtype=torch.long),
            fold_terms=torch.zeros(2, 1, GROUP_SIZE),
        )


def test_source_has_no_position_loop_or_pair_matrix() -> None:
    source = inspect.getsource(batched_w3_g128_row_chunk_oracle_rmq)
    assert "for recv_local in range" not in source
    assert "for pos in range" not in source
    assert "128, 128" not in source
    assert "searchsorted" in source
