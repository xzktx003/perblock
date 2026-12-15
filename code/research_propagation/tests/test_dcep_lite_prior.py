from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.dcep_lite_prior import (  # noqa: E402
    expand_group_scale,
    rank_blocks,
    score_block,
    score_module_boundary_response,
    signed_w3_range,
)


def test_signed_w3_range_and_group_scale_broadcasts_are_explicit() -> None:
    assert signed_w3_range(3, signed=True) == (-4, 3)
    assert signed_w3_range(3, signed=False) == (0, 7)

    codes = torch.zeros((2, 5), dtype=torch.int64)
    scales = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expanded = expand_group_scale(scales, codes=codes, group_size=3)

    torch.testing.assert_close(
        expanded,
        torch.tensor(
            [
                [1.0, 1.0, 1.0, 2.0, 2.0],
                [3.0, 3.0, 3.0, 4.0, 4.0],
            ]
        ),
    )


def test_module_score_uses_reachable_discrete_boundaries_not_dense_saliency() -> None:
    codes = torch.tensor([[-4, -3, 2, 3]], dtype=torch.int64)
    # Positive deltas prefer +1; negative deltas prefer -1.  The first and last
    # coordinates are blocked by signed W3 boundaries, even though their dense
    # response magnitudes are large.
    weight_delta = torch.tensor([[-1.0, -1.0, 1.0, 1.0]])
    response_per_code = torch.tensor([[100.0, 2.0, -5.0, -100.0]])

    row = score_module_boundary_response(
        codes=codes,
        scale=torch.ones((1, 1)),
        activation_summary=torch.ones(4),
        gradient_summary=torch.ones(1),
        source_anchor_weight_delta=weight_delta,
        response_per_code=response_per_code,
        signed_codes=True,
        group_size=4,
        module_name="mlp.down_proj",
    )

    assert row["potential_events"] == 4
    assert row["reachable_events"] == 2
    assert row["blocked_events"] == 2
    assert row["negative_reachable_events"] == 1
    assert row["positive_reachable_events"] == 1
    # Reachable columns: -3 -> -4 gives gain +2, 2 -> 3 gives gain +5.
    assert row["signed_event_gain"] == pytest.approx(7.0)
    assert row["event_gain_upper_bound"] == pytest.approx(7.0)
    assert row["mean_boundary_factor"] == pytest.approx(1.0)


def test_block_score_records_zero_candidate_generation_cost_and_displacement_gain() -> None:
    modules = [
        {
            "module": "self_attn.o_proj",
            "codes": torch.tensor([[0, 1]], dtype=torch.int64),
            "scale": torch.ones((1, 1)),
            "activation_summary": torch.tensor([1.0, -2.0]),
            "gradient_summary": torch.tensor([0.5]),
            # No weight delta: direction is derived from task-response descent.
        }
    ]

    result = score_block(
        5,
        modules,
        block_displacement=torch.tensor([1.0, -1.0]),
        block_cotangent=torch.tensor([-2.0, 3.0]),
        displacement_weight=0.25,
        signed_codes=True,
        group_size=2,
    )

    assert result.block == 5
    assert result.reachable_events == 2
    assert result.displacement_gain == pytest.approx(5.0)
    assert result.score == pytest.approx(result.signed_event_gain + 1.25)
    assert result.cost["candidate_checkpoints_written"] == 0
    assert result.cost["autoround_wrappers_instantiated"] == 0
    assert result.cost["vjp_calls"] == 0
    assert result.cost["heldout_reads"] == 0


def test_rank_blocks_is_deterministic_and_ties_by_block_id() -> None:
    def module_with_response(value: float) -> dict[str, object]:
        return {
            "codes": torch.tensor([[0]], dtype=torch.int64),
            "scale": torch.ones((1, 1)),
            "activation_summary": torch.ones(1),
            "gradient_summary": torch.ones(1),
            "response_per_code": torch.tensor([[-value]]),
        }

    ranked = rank_blocks(
        {
            3: [module_with_response(2.0)],
            1: [module_with_response(5.0)],
            2: [module_with_response(5.0)],
        },
        top_k=2,
        group_size=1,
    )

    assert ranked["selected_blocks"] == [1, 2]
    assert ranked["cost"]["candidate_checkpoints_written"] == 0
    assert ranked["cost"]["scored_blocks"] == 3


def test_invalid_codes_and_shapes_fail_before_scoring() -> None:
    with pytest.raises(ValueError, match="outside legal range"):
        score_module_boundary_response(
            codes=torch.tensor([[4]], dtype=torch.int64),
            scale=torch.ones((1, 1)),
            activation_summary=torch.ones(1),
            gradient_summary=torch.ones(1),
            signed_codes=True,
            group_size=1,
        )

    with pytest.raises(ValueError, match="activation_summary"):
        score_module_boundary_response(
            codes=torch.tensor([[0, 1]], dtype=torch.int64),
            scale=torch.ones((1, 1)),
            activation_summary=torch.ones(3),
            gradient_summary=torch.ones(1),
            signed_codes=True,
            group_size=2,
        )
