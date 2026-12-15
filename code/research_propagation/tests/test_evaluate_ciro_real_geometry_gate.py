from __future__ import annotations

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import exact_row_group_oracle
from research_propagation.evaluate_ciro_real_geometry_gate import brute_force_row_group


@pytest.mark.parametrize("scale", [1.0, -1.0, torch.tensor(0.0036487579345703125, dtype=torch.float16)])
def test_brute_geometry_matches_implicit_for_small_signed_scales(scale) -> None:
    codes = [0, 3, 4, 7]
    folds = ([0.5, -1.0, 2.0, -0.25], [-0.75, 1.5, -2.0, 0.25])
    implicit = exact_row_group_oracle(
        module="m",
        row=0,
        group=0,
        codes=codes,
        scales=scale,
        zeros=0,
        fold_terms=folds,
        strict_safe=False,
    )["best"]
    brute, stats = brute_force_row_group(
        module="m",
        row=0,
        group=0,
        codes=codes,
        scale=scale,
        zero=0,
        fold_terms=folds,
        group_start_col=0,
        strict_safe=False,
    )
    assert implicit is not None and brute is not None
    assert (implicit.receiver_col, implicit.supplier_col) == (brute.receiver_col, brute.supplier_col)
    assert implicit.fold_linear == brute.fold_linear
    assert stats["exact_zero_pairs"] > 0
