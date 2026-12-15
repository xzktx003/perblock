from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.compose_gptq_blocks import _pack_zero_codes  # noqa: E402
from research_propagation.dcep_sketch_prior import (  # noqa: E402
    deterministic_coordinate_sample,
    extract_packed_weight_codes,
    extract_packed_zero_codes,
    gather_group_scales,
    rank_blocks_from_sketches,
    score_block_from_module_sketches,
    score_sampled_packed_module,
)


def _pack_weight_codes_like_anchor(codes: torch.Tensor) -> torch.Tensor:
    packed_words = (codes.shape[1] * 3 + 31) // 32
    return _pack_zero_codes(codes.to(torch.int64), bits=3, packed_words=packed_words).t().contiguous()


def test_packed_weight_and_zero_bit_extraction_matches_dense_codes_across_word_boundary() -> None:
    codes = torch.arange(24, dtype=torch.int64).reshape(2, 12).remainder(8)
    qweight = _pack_weight_codes_like_anchor(codes)
    rows = torch.tensor([0, 1, 0, 1])
    # Column 10 starts at bit 30 for W3 and therefore crosses an int32 word.
    cols = torch.tensor([0, 10, 11, 5])

    observed = extract_packed_weight_codes(qweight, rows=rows, cols=cols, bits=3)

    assert observed.tolist() == [int(codes[r, c]) for r, c in zip(rows.tolist(), cols.tolist())]

    zero_codes = torch.arange(24, dtype=torch.int64).reshape(2, 12).remainder(8)
    qzeros = _pack_zero_codes(zero_codes, bits=3, packed_words=(12 * 3 + 31) // 32)
    groups = torch.tensor([0, 1, 0, 1])
    out_rows = torch.tensor([0, 10, 11, 5])

    zeros = extract_packed_zero_codes(qzeros, groups=groups, rows=out_rows, bits=3, zero_offset=1)

    assert zeros.tolist() == [
        float(zero_codes[g, r] + 1) for g, r in zip(groups.tolist(), out_rows.tolist())
    ]


def test_coordinate_sample_is_deterministic_unique_and_full_stream_is_permutation() -> None:
    first = deterministic_coordinate_sample(
        rows=5, cols=7, sample_size=11, hash_seed=123, namespace="layer.0.mlp"
    )
    second = deterministic_coordinate_sample(
        rows=5, cols=7, sample_size=11, hash_seed=123, namespace="layer.0.mlp"
    )
    third = deterministic_coordinate_sample(
        rows=5, cols=7, sample_size=11, hash_seed=124, namespace="layer.0.mlp"
    )

    assert torch.equal(first[0], second[0])
    assert first[0].unique().numel() == first[0].numel()
    assert not torch.equal(first[0], third[0])

    full = deterministic_coordinate_sample(
        rows=5, cols=7, sample_size=35, hash_seed=123, namespace="layer.0.mlp"
    )[0]
    assert sorted(full.tolist()) == list(range(35))


def test_constant_toy_event_gain_has_exact_ht_estimate_and_zero_standard_error() -> None:
    out_features = 4
    in_features = 16
    group_size = 8
    codes = torch.full((out_features, in_features), 3, dtype=torch.int64)
    qweight = _pack_weight_codes_like_anchor(codes)
    zero_codes = torch.zeros((in_features // group_size, out_features), dtype=torch.int64)
    qzeros = _pack_zero_codes(zero_codes, bits=3, packed_words=(out_features * 3 + 31) // 32)
    scales = torch.ones((in_features // group_size, out_features), dtype=torch.float32)

    score = score_sampled_packed_module(
        module_name="model.layers.0.mlp.down_proj",
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        source_weight=None,
        activation_summary=torch.ones(in_features),
        gradient_summary=torch.full((out_features,), -4.0),
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        sample_size=7,
        hash_seed=20260922,
    )

    # response=-4, descent direction=+1, code slack=4, boundary factor=1/4,
    # so every coordinate contributes exactly +1.
    assert score.estimate == pytest.approx(float(out_features * in_features))
    assert score.standard_error == pytest.approx(0.0)
    assert score.upper_confidence_bound == pytest.approx(score.estimate)
    assert score.sample_size == 7
    assert score.cost["full_code_tensors_materialized"] == 0


def test_scales_layouts_bounds_and_block_ranking_are_auditable() -> None:
    groups = torch.tensor([0, 1, 0])
    rows = torch.tensor([0, 2, 1])
    scales_go = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    scales_og = scales_go.t().contiguous()
    torch.testing.assert_close(
        gather_group_scales(scales_go, groups=groups, rows=rows),
        gather_group_scales(scales_og, groups=groups, rows=rows),
    )

    out_features = 3
    in_features = 16
    group_size = 8
    codes = torch.arange(out_features * in_features, dtype=torch.int64).reshape(out_features, in_features)
    codes = codes.remainder(6).add(1)
    qweight = _pack_weight_codes_like_anchor(codes)
    qzeros = _pack_zero_codes(
        torch.zeros((in_features // group_size, out_features), dtype=torch.int64),
        bits=3,
        packed_words=(out_features * 3 + 31) // 32,
    )
    scales = torch.ones((in_features // group_size, out_features), dtype=torch.float32)
    score = score_sampled_packed_module(
        module_name="model.layers.1.self_attn.o_proj",
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        source_weight=None,
        activation_summary=torch.linspace(0.5, 2.0, in_features),
        gradient_summary=torch.tensor([-1.0, -2.0, -3.0]),
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        sample_size=9,
        hash_seed=7,
    )

    assert score.upper_confidence_bound >= score.estimate
    assert score.lower_confidence_bound <= score.estimate
    assert score.standard_error >= 0.0
    block = score_block_from_module_sketches(1, [score])
    worse = score_block_from_module_sketches(
        0,
        [
            score_sampled_packed_module(
                module_name="model.layers.0.self_attn.o_proj",
                qweight=qweight,
                qzeros=qzeros,
                scales=scales,
                source_weight=None,
                activation_summary=torch.zeros(in_features).add(0.1),
                gradient_summary=torch.zeros(out_features).add(-0.1),
                out_features=out_features,
                in_features=in_features,
                group_size=group_size,
                sample_size=9,
                hash_seed=7,
            )
        ],
    )
    ranked = rank_blocks_from_sketches([worse, block], top_k=1)

    assert ranked["selected_blocks"] == [1]
    assert ranked["cost"]["candidate_checkpoints_written"] == 0
