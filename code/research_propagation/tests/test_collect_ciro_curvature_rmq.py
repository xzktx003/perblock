from __future__ import annotations

import inspect
import math
import random

import pytest
import torch

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair, exact_curvature_row_group_oracle
from research_propagation.certified_implicit_root_oracle import RootPair, exact_row_group_oracle, exact_row_oracle
from research_propagation.collect_ciro_curvature_rmq import (
    GROUP_SIZE,
    batched_curvature_w3_g128_row_chunk_oracle_rmq,
)


def _cpu_curvature_roots(
    *,
    module: str,
    row_start: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    strict_safe: bool,
) -> list[CurvatureRootPair]:
    rows, in_features = codes.shape
    groups = in_features // GROUP_SIZE
    roots = []
    for row in range(rows):
        group_roots = []
        for group in range(groups):
            start = group * GROUP_SIZE
            stop = start + GROUP_SIZE
            group_roots.append(
                exact_curvature_row_group_oracle(
                    module=module,
                    row=row_start + row,
                    group=group,
                    codes=codes[row, start:stop].tolist(),
                    scales=scales[row, group],
                    zeros=zeros[row, group],
                    fold_terms=(fold_terms[0, row, start:stop].tolist(), fold_terms[1, row, start:stop].tolist()),
                    fold_energies=(fold_energies[0, row, start:stop].tolist(), fold_energies[1, row, start:stop].tolist()),
                    betas=betas,
                    group_start_col=start,
                    strict_safe=strict_safe,
                )["best"]
            )
        finite = [root for root in group_roots if root is not None]
        if finite:
            roots.append(min(finite, key=lambda item: item.lex_key()))
    return roots


def _cpu_linear_roots(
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
        results = []
        for group in range(groups):
            start = group * GROUP_SIZE
            stop = start + GROUP_SIZE
            results.append(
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
        root = exact_row_oracle(results)
        if root is not None:
            roots.append(root)
    return roots


def _assert_curvature_equal(actual: list[CurvatureRootPair], expected: list[CurvatureRootPair]) -> None:
    assert [root.id for root in actual] == [root.id for root in expected]
    for left, right in zip(actual, expected, strict=True):
        assert left.stable_pair_id == right.stable_pair_id
        assert left.receiver_col == right.receiver_col
        assert left.supplier_col == right.supplier_col
        assert left.fold_linear == pytest.approx(right.fold_linear, abs=1e-5)
        assert left.fold_quadratic_energy == pytest.approx(right.fold_quadratic_energy, abs=1e-5)
        assert left.fold_penalty == pytest.approx(right.fold_penalty, abs=1e-5)
        assert left.fold_majorized == pytest.approx(right.fold_majorized, abs=1e-5)
        assert left.robust_cost == pytest.approx(right.robust_cost, abs=1e-5)
        assert left.mean_cost == pytest.approx(right.mean_cost, abs=1e-5)


@pytest.mark.parametrize("strict_safe", [True, False])
def test_random_g128_curvature_rmq_matches_cpu_exact(strict_safe: bool) -> None:
    rng = random.Random(91 + int(strict_safe))
    for case in range(5):
        rows = rng.randint(1, 4)
        groups = rng.randint(1, 4)
        codes = torch.tensor(
            [[rng.randrange(0, 8) for _ in range(groups * GROUP_SIZE)] for _row in range(rows)],
            dtype=torch.long,
        )
        scales = torch.tensor(
            [[rng.choice([1.0, -1.0, 0.25, -0.5]) for _group in range(groups)] for _row in range(rows)],
            dtype=torch.float16,
        )
        zeros = torch.tensor([[rng.randrange(0, 2) for _group in range(groups)] for _row in range(rows)], dtype=torch.long)
        fold_terms = torch.randn(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(100 + case))
        fold_energies = torch.rand(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(200 + case))
        betas = (0.07, 0.11)
        actual = batched_curvature_w3_g128_row_chunk_oracle_rmq(
            module_name="m",
            row_start=case,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            strict_safe=strict_safe,
        )
        expected = _cpu_curvature_roots(
            module="m",
            row_start=case,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            strict_safe=strict_safe,
        )
        _assert_curvature_equal(actual["row_roots"], expected)
        assert actual["stats"]["materialized_pairs"] == 0
        assert actual["stats"]["rmq_levels"] == 8


def test_beta_zero_matches_canonical_linear_roots() -> None:
    rows = 2
    groups = 2
    codes = torch.full((rows, groups * GROUP_SIZE), 2, dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    codes[:, GROUP_SIZE] = 5
    codes[:, GROUP_SIZE + 1] = 6
    scales = torch.ones((rows, groups), dtype=torch.float16)
    zeros = torch.zeros((rows, groups), dtype=torch.long)
    fold_terms = torch.zeros(2, rows, groups * GROUP_SIZE)
    fold_terms[:, :, 0] = 0.0
    fold_terms[:, :, 1] = 2.0
    fold_terms[:, :, GROUP_SIZE] = -1.0
    fold_terms[:, :, GROUP_SIZE + 1] = 3.0
    fold_energies = torch.rand(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(7))
    actual = batched_curvature_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=(0.0, 0.0),
        strict_safe=True,
    )["row_roots"]
    canonical = _cpu_linear_roots(
        module="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        strict_safe=True,
    )
    assert [root.id for root in actual] == [root.id for root in canonical]
    for curved, linear in zip(actual, canonical, strict=True):
        assert curved.fold_penalty == (0.0, 0.0)
        assert all(value >= 0.0 for value in curved.fold_quadratic_energy)
        assert curved.fold_majorized == pytest.approx(linear.fold_linear)
        assert curved.robust_cost == pytest.approx(linear.robust_cost)


def test_nonzero_beta_strict_safe_and_negative_scale() -> None:
    codes = torch.zeros((2, GROUP_SIZE), dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 2
    codes[1, 0] = 3
    codes[1, 1] = 4
    scales = torch.tensor([[-1.0], [1.0]], dtype=torch.float16)
    zeros = torch.zeros((2, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 2, GROUP_SIZE)
    fold_terms[:, 0, 0] = 0.0
    fold_terms[:, 0, 1] = 5.0
    fold_terms[:, 1, 0] = 0.0
    fold_terms[:, 1, 1] = 2.0
    fold_energies = torch.ones(2, 2, GROUP_SIZE)
    fold_energies[:, 1, :] = 10.0
    relaxed = batched_curvature_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=(0.2, 0.2),
        strict_safe=False,
    )["row_roots"]
    strict = batched_curvature_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=(0.2, 0.2),
        strict_safe=True,
    )["row_roots"]
    assert relaxed[0].delta < 0.0
    assert any(value > 0 for value in relaxed[1].fold_majorized)
    assert [root.row for root in strict] == [0]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"fold_energies": torch.zeros(1, 1, GROUP_SIZE)}, "fold_energies"),
        ({"fold_energies": torch.full((2, 1, GROUP_SIZE), -1.0)}, "finite nonnegative"),
        ({"fold_terms": torch.full((2, 1, GROUP_SIZE), math.nan)}, "fold_terms"),
        ({"betas": (math.inf, 0.0)}, "betas"),
    ],
)
def test_shape_nonfinite_and_beta_validation(kwargs, match) -> None:
    base = {
        "module_name": "m",
        "row_start": 0,
        "codes": torch.full((1, GROUP_SIZE), 2, dtype=torch.long),
        "scales": torch.ones((1, 1)),
        "zeros": torch.zeros((1, 1), dtype=torch.long),
        "fold_terms": torch.zeros(2, 1, GROUP_SIZE),
        "fold_energies": torch.zeros(2, 1, GROUP_SIZE),
        "betas": (0.0, 0.0),
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        batched_curvature_w3_g128_row_chunk_oracle_rmq(**base)


def test_source_has_no_pair_tensor_or_position_loop() -> None:
    source = inspect.getsource(batched_curvature_w3_g128_row_chunk_oracle_rmq)
    assert "128, 128" not in source
    assert "for recv_local in range" not in source
    assert "for pos in range" not in source
    assert "searchsorted" in source
