from __future__ import annotations

import inspect
import math
import random

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import RootPair, exact_row_group_oracle, exact_row_oracle
from research_propagation.collect_ciro_full_root_streaming import (
    GROUP_SIZE,
    batched_w3_g128_row_chunk_oracle,
    normalize_oracle_result,
    select_global_top_b,
)


def _cpu_row_roots(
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
                    fold_terms=(
                        fold_terms[0, row, start:stop].tolist(),
                        fold_terms[1, row, start:stop].tolist(),
                    ),
                    group_start_col=start,
                    strict_safe=strict_safe,
                )
            )
        root = exact_row_oracle(group_results)
        if root is not None:
            roots.append(root)
    return roots


def _assert_same_roots(actual: list[RootPair], expected: list[RootPair]) -> None:
    assert [root.row for root in actual] == [root.row for root in expected]
    for left, right in zip(actual, expected, strict=True):
        assert left.module == right.module
        assert left.row == right.row
        assert left.group == right.group
        assert left.receiver_col == right.receiver_col
        assert left.supplier_col == right.supplier_col
        assert left.delta == pytest.approx(right.delta)
        assert left.fold_linear == pytest.approx(right.fold_linear)
        assert left.robust_cost == pytest.approx(right.robust_cost)
        assert left.mean_cost == pytest.approx(right.mean_cost)
        assert left.id == right.id
        assert left.stable_pair_id == right.stable_pair_id


def test_random_batched_oracle_matches_cpu_truth_without_materializing_pairs() -> None:
    rng = random.Random(123)
    rows = 4
    groups = 3
    codes = torch.tensor(
        [[rng.randrange(0, 8) for _ in range(groups * GROUP_SIZE)] for _ in range(rows)],
        dtype=torch.long,
    )
    scales = torch.tensor([[rng.choice([0.25, -0.5, 1.0]) for _ in range(groups)] for _ in range(rows)], dtype=torch.float16)
    zeros = torch.tensor([[rng.randrange(0, 3) for _ in range(groups)] for _ in range(rows)], dtype=torch.long)
    fold_terms = torch.randn(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(9))

    actual = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=10,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=False,
    )
    expected = _cpu_row_roots(
        module="m",
        row_start=10,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=False,
    )
    normalized = normalize_oracle_result(actual)
    _assert_same_roots(normalized["row_roots"], expected)
    assert normalized["stats"]["materialized_pairs"] == 0
    assert normalized["stats"]["visited_row_groups"] == rows * groups
    assert normalized["stats"]["tensor_sort_calls"] == 7
    assert 0 <= normalized["stats"]["logical_bucket_sorts"] <= rows * groups * 7
    assert 0 <= normalized["stats"]["queries"] <= rows * groups * GROUP_SIZE * 7
    assert "sorts" not in normalized["stats"]
    assert "finite_delta_bucket_row_groups" not in normalized["stats"]


def test_native_fp16_scale_and_signed_delta_match_cpu_truth() -> None:
    rows = 2
    groups = 1
    codes = torch.full((rows, GROUP_SIZE), 2, dtype=torch.long)
    codes[0, 0] = 4
    codes[0, 1] = 5
    codes[1, 0] = 3
    codes[1, 1] = 2
    scales = torch.tensor([[0.0036487579345703125], [-1.0]], dtype=torch.float16)
    zeros = torch.zeros((rows, groups), dtype=torch.long)
    fold_terms = torch.zeros(2, rows, GROUP_SIZE)
    fold_terms[:, 0, 0] = -1.0
    fold_terms[:, 0, 1] = 1.0
    fold_terms[:, 1, 0] = 0.0
    fold_terms[:, 1, 1] = 5.0

    actual = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    expected = _cpu_row_roots(
        module="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    _assert_same_roots(actual["row_roots"], expected)
    assert actual["row_roots"][0].delta == 0.00372314453125
    assert actual["row_roots"][1].delta < 0.0


def test_bisect_right_boundary_self_exclusion_and_stable_local_tie() -> None:
    codes = torch.full((1, GROUP_SIZE), 2, dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 4
    codes[0, 2] = 4
    scales = torch.ones((1, 1), dtype=torch.float32)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE)
    # Receiver 0 has x=0, suppliers 1 and 2 tie exactly.  Supplier 1 must win
    # by canonical local coordinate, not by input discovery order.
    fold_terms[:, 0, 0] = -1.0
    fold_terms[:, 0, 1] = 1.0
    fold_terms[:, 0, 2] = 1.0
    # A self supplier at coordinate 0 would be best if self exclusion failed.
    codes[0, 0] = 3

    actual = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    expected = _cpu_row_roots(
        module="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    _assert_same_roots(actual["row_roots"], expected)
    assert actual["row_roots"][0].receiver_col == 0
    assert actual["row_roots"][0].supplier_col == 1


def test_delta_bits_tie_precedes_receiver_supplier_coordinates() -> None:
    codes = torch.zeros((1, GROUP_SIZE), dtype=torch.long)
    codes[0, 0] = 4
    codes[0, 1] = 5
    codes[0, 2] = 5
    codes[0, 3] = 6
    scales = torch.tensor([[0.0036487579345703125]], dtype=torch.float16)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE)
    fold_terms[:, 0, 2] = -1.0
    fold_terms[:, 0, 3] = -1.0

    actual = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=False,
    )
    expected = _cpu_row_roots(
        module="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=False,
    )
    _assert_same_roots(actual["row_roots"], expected)
    assert actual["row_roots"][0].stable_pair_id == expected[0].stable_pair_id


def test_strict_safe_and_nonfinite_terms_reject_rows() -> None:
    codes = torch.zeros((2, GROUP_SIZE), dtype=torch.long)
    codes[:, 1] = 1
    scales = torch.ones((2, 1), dtype=torch.float32)
    zeros = torch.zeros((2, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 2, GROUP_SIZE)
    fold_terms[:, 0, 0] = 1.0
    fold_terms[:, 0, 1] = 0.0
    fold_terms[:, 1, 0] = -1.0
    fold_terms[:, 1, 1] = 1.0
    fold_terms[0, 1, 1] = math.nan

    actual = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    assert actual["row_roots"] == []
    assert actual["stats"]["materialized_pairs"] == 0


def test_global_top_b_wrapper_uses_ciro_certificate() -> None:
    codes = torch.full((3, GROUP_SIZE), 2, dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    scales = torch.ones((3, 1), dtype=torch.float32)
    zeros = torch.zeros((3, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 3, GROUP_SIZE)
    for row, value in enumerate([3.0, 1.0, 2.0]):
        fold_terms[:, row, 0] = 0.0
        fold_terms[:, row, 1] = value

    actual = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    selected = select_global_top_b(actual["row_roots"], budget=2)
    assert selected["selected_ids"] == [actual["row_roots"][0].id, actual["row_roots"][2].id]
    assert selected["receipt"]["exact_top_b_claimed"] is True
    assert selected["receipt"]["materialized_pairs"] == 0


def test_shape_validation_and_nonfinite_scale_do_not_crash() -> None:
    codes = torch.full((1, GROUP_SIZE), 3, dtype=torch.long)
    scales = torch.tensor([[math.inf]], dtype=torch.float32)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE)
    result = batched_w3_g128_row_chunk_oracle(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=False,
    )
    assert result["row_roots"] == []
    with pytest.raises(ValueError, match=r"\[2, rows, in_features\]"):
        batched_w3_g128_row_chunk_oracle(
            module_name="m",
            row_start=0,
            codes=codes,
            scales=torch.ones((1, 1)),
            zeros=zeros,
            fold_terms=torch.zeros(1, 1, GROUP_SIZE),
        )


def test_codes_must_be_integer_w3_range_before_any_clamp() -> None:
    scales = torch.ones((1, 1), dtype=torch.float32)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE)
    with pytest.raises(ValueError, match="integer dtype"):
        batched_w3_g128_row_chunk_oracle(
            module_name="m",
            row_start=0,
            codes=torch.zeros((1, GROUP_SIZE), dtype=torch.float32),
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
        )
    bad_codes = torch.zeros((1, GROUP_SIZE), dtype=torch.long)
    bad_codes[0, 0] = 8
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        batched_w3_g128_row_chunk_oracle(
            module_name="m",
            row_start=0,
            codes=bad_codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
        )


def test_oracle_hot_path_has_no_receiver_loop_or_bool_tensor_sync() -> None:
    source = inspect.getsource(batched_w3_g128_row_chunk_oracle)
    assert "for recv_local in range" not in source
    assert "bool(" not in source
    assert "searchsorted" in source
