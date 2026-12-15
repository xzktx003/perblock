import hashlib

import pytest
import torch

from research_propagation.probe_block_interaction_router import (
    _input_sha256,
    build_parser,
    normalized_fisher_response,
)


def test_fisher_response_restores_sqrt_token_normalization():
    delta = torch.ones(16, 3)
    gradient = torch.full_like(delta, 2.0)
    value = normalized_fisher_response(delta, gradient, strata=4)
    assert value.item() == pytest.approx(6.0 * 4.0)


def test_input_hash_is_binary_tensor_hash():
    ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    expected = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    assert _input_sha256(ids) == expected


def test_parser_defaults_are_candidate_free():
    args = build_parser().parse_args(
        ["--source", "src", "--anchor", "anchor", "--output", "out.json"]
    )
    assert args.segments == 1
    assert args.projections == 4
    assert args.min_projections == 2

