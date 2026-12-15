from __future__ import annotations

from collections import Counter

import pytest
import torch

from research_propagation.evaluate_ciro_representative_geometry_gate import (
    receiver_delta_signs,
    representative_indices,
)


def test_representative_indices_cover_boundaries_and_middle() -> None:
    assert representative_indices(10) == [0, 5, 9]
    assert representative_indices(2) == [0, 1]
    assert representative_indices(1) == [0]
    with pytest.raises(ValueError, match="positive"):
        representative_indices(0)


def test_receiver_delta_signs_preserve_signed_fp16_scale() -> None:
    codes = [0, 1, 6, 7]
    positive = receiver_delta_signs(codes, scale=torch.tensor(1.0, dtype=torch.float16), zero=0)
    negative = receiver_delta_signs(codes, scale=torch.tensor(-1.0, dtype=torch.float16), zero=0)
    assert positive == Counter({"positive": 3})
    assert negative == Counter({"negative": 3})
