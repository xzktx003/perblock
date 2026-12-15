from __future__ import annotations

import inspect
import math
import random

import pytest
import torch

import research_propagation.collect_ciro_grid_young_rmq as grid_young
from research_propagation.ciro_curvature_calibration import calibration_iteration
from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.certified_implicit_root_oracle import _legacy_transport_id, _stable_pair_id
from research_propagation.collect_ciro_curvature_rmq import batched_curvature_w3_g128_row_chunk_oracle_rmq
from research_propagation.collect_ciro_grid_young_rmq import (
    GROUP_SIZE,
    RHO_GRID,
    GridYoungRootPair,
    batched_grid_young_w3_g128_row_chunk_oracle_rmq,
)
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


def _brute_row_roots(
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
) -> list[GridYoungRootPair]:
    rows, in_features = codes.shape
    groups = in_features // GROUP_SIZE
    roots: list[GridYoungRootPair] = []
    for local_row in range(rows):
        best: GridYoungRootPair | None = None
        for group in range(groups):
            start = group * GROUP_SIZE
            stop = start + GROUP_SIZE
            group_codes = codes[local_row, start:stop].tolist()
            for rho_index, rho in enumerate(RHO_GRID):
                for receiver_local, receiver_code in enumerate(group_codes):
                    if receiver_code >= 7:
                        continue
                    delta = bf16_code_delta(scales[local_row, group], zeros[local_row, group], receiver_code, 1)
                    if not math.isfinite(delta) or delta == 0.0:
                        continue
                    for supplier_local, supplier_code in enumerate(group_codes):
                        if supplier_local == receiver_local or supplier_code <= 0:
                            continue
                        supplier_delta = bf16_code_delta(scales[local_row, group], zeros[local_row, group], supplier_code, -1)
                        if not math.isfinite(supplier_delta) or supplier_delta != -delta:
                            continue
                        receiver_col = start + receiver_local
                        supplier_col = start + supplier_local
                        linear = (
                            delta
                            * (
                                float(fold_terms[0, local_row, receiver_col])
                                - float(fold_terms[0, local_row, supplier_col])
                            ),
                            delta
                            * (
                                float(fold_terms[1, local_row, receiver_col])
                                - float(fold_terms[1, local_row, supplier_col])
                            ),
                        )
                        d2_half = delta * delta * 0.5
                        quadratic = (
                            d2_half
                            * (
                                (1.0 + rho) * float(fold_energies[0, local_row, receiver_col])
                                + (1.0 + 1.0 / rho) * float(fold_energies[0, local_row, supplier_col])
                            ),
                            d2_half
                            * (
                                (1.0 + rho) * float(fold_energies[1, local_row, receiver_col])
                                + (1.0 + 1.0 / rho) * float(fold_energies[1, local_row, supplier_col])
                            ),
                        )
                        penalty = (betas[0] * quadratic[0], betas[1] * quadratic[1])
                        majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
                        if strict_safe and not (majorized[0] < 0.0 and majorized[1] < 0.0):
                            continue
                        row = row_start + local_row
                        candidate = GridYoungRootPair(
                            id=_legacy_transport_id(module, row, group, receiver_col, supplier_col),
                            module=module,
                            row=row,
                            group=group,
                            receiver_col=receiver_col,
                            supplier_col=supplier_col,
                            delta=delta,
                            fold_linear=linear,
                            fold_quadratic_energy=quadratic,
                            fold_penalty=penalty,
                            fold_majorized=majorized,
                            robust_cost=max(majorized),
                            mean_cost=sum(majorized) / 2.0,
                            stable_pair_id=_stable_pair_id(module, row, group, delta, receiver_col, supplier_col),
                            rho=rho,
                            rho_index=rho_index,
                        )
                        if best is None or candidate.lex_key() < best.lex_key():
                            best = candidate
        if best is not None:
            roots.append(best)
    return roots


def _assert_roots_equal(actual: list[GridYoungRootPair], expected: list[GridYoungRootPair]) -> None:
    assert [root.id for root in actual] == [root.id for root in expected]
    for left, right in zip(actual, expected, strict=True):
        assert left.stable_pair_id == right.stable_pair_id
        assert left.rho_index == right.rho_index
        assert left.rho == pytest.approx(right.rho)
        assert left.fold_linear == pytest.approx(right.fold_linear, abs=1e-5)
        assert left.fold_quadratic_energy == pytest.approx(right.fold_quadratic_energy, abs=1e-5)
        assert left.fold_penalty == pytest.approx(right.fold_penalty, abs=1e-5)
        assert left.fold_majorized == pytest.approx(right.fold_majorized, abs=1e-5)
        assert left.robust_cost == pytest.approx(right.robust_cost, abs=1e-5)
        assert left.mean_cost == pytest.approx(right.mean_cost, abs=1e-5)


@pytest.mark.parametrize("strict_safe", [False, True])
def test_grid_young_random_g128_matches_exhaustive(strict_safe: bool) -> None:
    rng = random.Random(707 + int(strict_safe))
    for case in range(2):
        rows = 1
        groups = 1
        codes = torch.zeros((rows, groups * GROUP_SIZE), dtype=torch.long)
        for col in range(6):
            codes[0, col] = rng.randrange(1, 7)
        scales = torch.tensor(
            [[rng.choice([1.0, -1.0, 0.5, -0.25]) for _group in range(groups)] for _row in range(rows)],
            dtype=torch.float16,
        )
        zeros = torch.tensor([[rng.randrange(0, 2) for _group in range(groups)] for _row in range(rows)], dtype=torch.long)
        fold_terms = torch.randn(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(1000 + case))
        fold_energies = torch.rand(2, rows, groups * GROUP_SIZE, generator=torch.Generator().manual_seed(2000 + case))
        betas = (0.07, 0.13)
        actual = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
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
        expected = _brute_row_roots(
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
        _assert_roots_equal(actual["row_roots"], expected)
        assert actual["stats"]["materialized_pairs"] == 0
        assert actual["stats"]["tensor_sort_calls"] == 7 * len(RHO_GRID)


def test_rho_one_degenerates_to_v3_when_symmetric_energy_makes_it_best() -> None:
    rows = 2
    groups = 1
    codes = torch.full((rows, GROUP_SIZE), 2, dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    scales = torch.ones((rows, groups), dtype=torch.float16)
    zeros = torch.zeros((rows, groups), dtype=torch.long)
    fold_terms = torch.zeros(2, rows, GROUP_SIZE)
    fold_terms[:, :, 0] = 0.0
    fold_terms[:, :, 1] = 5.0
    fold_energies = torch.ones(2, rows, GROUP_SIZE)
    betas = (0.1, 0.2)
    grid = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=betas,
        strict_safe=True,
    )["row_roots"]
    v3 = batched_curvature_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=betas,
        strict_safe=True,
    )["row_roots"]
    assert all(root.rho_index == 1 and root.rho == 1.0 for root in grid)
    assert [root.id for root in grid] == [root.id for root in v3]
    for left, right in zip(grid, v3, strict=True):
        assert left.fold_quadratic_energy == pytest.approx(right.fold_quadratic_energy)
        assert left.fold_penalty == pytest.approx(right.fold_penalty)
        assert left.fold_majorized == pytest.approx(right.fold_majorized)


def test_grid_surrogate_is_never_worse_than_rho_one_v3() -> None:
    rng = random.Random(808)
    for case in range(8):
        rows = 2
        groups = 1
        codes = torch.tensor([[rng.randrange(0, 8) for _ in range(GROUP_SIZE)] for _row in range(rows)], dtype=torch.long)
        scales = torch.tensor([[rng.choice([0.5, 1.0, -1.0])] for _row in range(rows)], dtype=torch.float16)
        zeros = torch.zeros((rows, groups), dtype=torch.long)
        fold_terms = torch.randn(2, rows, GROUP_SIZE, generator=torch.Generator().manual_seed(3000 + case))
        fold_energies = torch.rand(2, rows, GROUP_SIZE, generator=torch.Generator().manual_seed(4000 + case)) * 5.0
        betas = (0.09, 0.12)
        grid = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
            module_name="m",
            row_start=0,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            strict_safe=True,
        )["row_roots"]
        v3 = batched_curvature_w3_g128_row_chunk_oracle_rmq(
            module_name="m",
            row_start=0,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            strict_safe=True,
        )["row_roots"]
        grid_by_row = {root.row: root for root in grid}
        for root in v3:
            assert root.row in grid_by_row
            assert grid_by_row[root.row].robust_cost <= root.robust_cost + 1e-6


def test_dedup_tie_and_strict_safe() -> None:
    codes = torch.zeros((2, GROUP_SIZE), dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 4
    codes[1, 0] = 3
    codes[1, 1] = 4
    scales = torch.ones((2, 1), dtype=torch.float16)
    zeros = torch.zeros((2, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 2, GROUP_SIZE)
    fold_terms[:, 0, 1] = 5.0
    fold_terms[:, 1, 1] = 0.1
    fold_energies = torch.ones(2, 2, GROUP_SIZE)
    fold_energies[:, 1, :] = 10.0
    relaxed = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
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
    strict = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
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
    assert len({root.id for root in relaxed}) == len(relaxed)
    assert relaxed[0].rho_index == 1
    assert any(value > 0.0 for value in relaxed[1].fold_majorized)
    assert [root.row for root in strict] == [0]


def test_grid_roots_integrate_with_streaming_topb_and_calibration() -> None:
    codes = torch.full((1, GROUP_SIZE), 2, dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 4
    scales = torch.ones((1, 1), dtype=torch.float16)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE)
    fold_terms[:, 0, 1] = 5.0
    fold_energies = torch.ones(2, 1, GROUP_SIZE)
    betas = (0.1, 0.2)
    grid_root = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=betas,
        strict_safe=True,
    )["row_roots"][0]
    assert isinstance(grid_root, CurvatureRootPair)
    selector = StreamingCurvatureTopB(budget=1)
    selector.add_chunk(module="m", row_start=0, row_stop=1, roots=[grid_root])
    selected = selector.finalize()["selected"]
    assert selected == [grid_root]
    calibration = calibration_iteration(
        selected=selected,
        budget=1,
        current_betas=betas,
        anchor_nll=(2.0, 2.0),
        replay_nll=(2.0 + grid_root.fold_majorized[0], 2.0 + grid_root.fold_majorized[1]),
        completed_updates=1,
    )
    assert calibration["accepted"] is True
    assert calibration["folds"][0]["penalty_sum"] == pytest.approx(betas[0] * grid_root.fold_quadratic_energy[0])
    assert calibration["folds"][1]["penalty_sum"] == pytest.approx(betas[1] * grid_root.fold_quadratic_energy[1])


def test_grid_root_rejects_invalid_rho_metadata() -> None:
    kwargs = {
        "id": "m|r00000|g0000|recv000000|send000001",
        "module": "m",
        "row": 0,
        "group": 0,
        "receiver_col": 0,
        "supplier_col": 1,
        "delta": 1.0,
        "fold_linear": (-1.0, -1.0),
        "fold_quadratic_energy": (1.0, 1.0),
        "fold_penalty": (0.1, 0.2),
        "fold_majorized": (-0.9, -0.8),
        "robust_cost": -0.8,
        "mean_cost": -0.85,
        "stable_pair_id": "m|r00000|g0000|d3ff0000000000000|recv000000|send000001",
    }
    with pytest.raises(ValueError, match="rho must"):
        GridYoungRootPair(**kwargs, rho=-1.0, rho_index=1)
    with pytest.raises(ValueError, match="rho_index"):
        GridYoungRootPair(**kwargs, rho=1.0, rho_index=9)
    with pytest.raises(ValueError, match="RHO_GRID"):
        GridYoungRootPair(**kwargs, rho=2.0, rho_index=1)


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
        batched_grid_young_w3_g128_row_chunk_oracle_rmq(**base)


def test_source_has_no_pair_tensor_or_position_loop() -> None:
    source = inspect.getsource(grid_young)
    assert "128, 128" not in source
    assert "for receiver_local in range" not in source
    assert "for supplier_local in range" not in source
    assert "searchsorted" in source
