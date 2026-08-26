"""Numerical checks for the dependency-free LightCompress QuaRot fallback."""

import math
import os
import sys

import pytest
import torch


LIGHTCOMPRESS_ROOT = os.environ.get(
    "LIGHTCOMPRESS_ROOT", "/tmp/perblock_lightcompress_llama_86f564d"
)
sys.path.insert(0, LIGHTCOMPRESS_ROOT)

from llmc.compression.quantization.hadamard_utils import (  # noqa: E402
    get_hadK,
    hadamard_transform,
    matmul_hadU,
    matmul_hadU_cuda,
)


def _explicit_hadamard(size: int) -> torch.Tensor:
    matrix = torch.ones(1, 1, dtype=torch.float64)
    while matrix.shape[0] < size:
        matrix = torch.cat(
            (
                torch.cat((matrix, matrix), dim=1),
                torch.cat((matrix, -matrix), dim=1),
            ),
            dim=0,
        )
    return matrix


@pytest.mark.parametrize("size", [1, 2, 4, 8, 32])
def test_fwht_matches_explicit_orthonormal_matrix(size: int) -> None:
    inputs = torch.randn(3, 5, size, dtype=torch.float64)
    actual = hadamard_transform(inputs, 1.0 / math.sqrt(size))
    expected = inputs @ _explicit_hadamard(size) / math.sqrt(size)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        actual.norm(dim=-1), inputs.norm(dim=-1), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("size", [4096, 14336])
def test_quarot_dimensions_match_reference(size: int) -> None:
    inputs = torch.randn(2, size, dtype=torch.float32)
    had_k, k = get_hadK(size)

    actual = matmul_hadU_cuda(inputs, had_k, k)
    expected = matmul_hadU(inputs)

    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        actual.norm(dim=-1), inputs.norm(dim=-1), rtol=2e-5, atol=2e-5
    )


def test_fwht_rejects_non_power_of_two_dimension() -> None:
    with pytest.raises(ValueError, match="power of two"):
        hadamard_transform(torch.ones(2, 6))
