import pytest
import torch
from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes, choose_neighbours, neighbour_scores
from research_propagation.anchor_code_repair import (
    choose_energy_limited_neighbours,
    choose_group_matched_task_neighbours,
    choose_response_matched_task_neighbours,
)


def test_cross_word_packed_codes_roundtrip_including_zero_edit():
    codes = (torch.arange(64 * 32).reshape(32, 64) % 8).to(torch.int64)
    packed = pack_weight_codes(codes)
    assert torch.equal(unpack_weight_codes(packed), codes)
    assert torch.equal(pack_weight_codes(unpack_weight_codes(packed)), packed)


def test_joint_filter_rejects_task_gain_with_reconstruction_damage():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    proposals = neighbour_scores(codes, torch.ones(1, 1), torch.tensor([[4]]),
                                 torch.full((1, 32), -0.1), torch.ones(1, 32), torch.ones(32), 32)
    edited, row = choose_neighbours(codes, proposals, 4, 'joint')
    assert torch.equal(codes, edited) and row['edited_codes'] == 0
    edited, row = choose_neighbours(codes, proposals, 4, 'task_only')
    assert row['edited_codes'] == 4
    assert (edited[0, :4] == 3).all()


def test_budget_legality_and_signed_scales():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    proposals = neighbour_scores(codes, -torch.ones(1, 1), torch.tensor([[4]]),
                                 torch.full((1, 32), -1.0), torch.ones(1, 32), torch.ones(32), 32)
    edited, row = choose_neighbours(codes, proposals, 3, 'joint')
    assert (edited[0, :3] == 5).all()
    assert row['edited_codes'] == 3 and row['task_predicted_gain'] == 3
    assert row['diagonal_reconstruction_predicted_gain'] == 3


def test_energy_control_obeys_joint_energy_cap():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    proposals = neighbour_scores(codes, torch.ones(1, 1), torch.tensor([[4]]),
                                 torch.zeros(1, 32), torch.ones(1, 32), torch.ones(32), 32)
    edited, row = choose_energy_limited_neighbours(codes, proposals, 10, torch.ones(1, 32), 2.5)
    assert row['edited_codes'] == 2
    assert (edited != codes).sum() == 2


def test_group_matched_task_control_preserves_row_group_budget_and_weight_energy():
    codes = torch.full((2, 64), 4, dtype=torch.int64)
    reference = codes.clone()
    reference[0, 0] -= 1
    reference[0, 32] += 1
    reference[0, 33] -= 1
    reference[1, 1] += 1
    minus_gain = torch.ones_like(codes, dtype=torch.float32)
    plus_gain = torch.arange(64, dtype=torch.float32).repeat(2, 1) + 1
    zero_gain = torch.zeros_like(minus_gain)
    proposals = [
        (-1, minus_gain, zero_gain, codes > 0),
        (1, plus_gain, zero_gain, codes < 7),
    ]
    scales = torch.tensor([[0.25, 0.125], [0.5, 0.75]])
    reference_counts = (reference != codes).reshape(2, 2, 32).sum(dim=2)

    edited, row = choose_group_matched_task_neighbours(
        codes, proposals, reference_counts, scales, group_size=32
    )

    edited_counts = (edited != codes).reshape(2, 2, 32).sum(dim=2)
    assert torch.equal(edited_counts, reference_counts)
    assert not torch.equal(edited, reference)
    assert row['edited_codes'] == row['reference_edited_codes'] == 4
    assert row['matched_active_row_groups'] == 3
    assert row['row_group_histogram_exact'] is True
    assert row['scale_implied_squared_displacement_exact'] is True
    expected_energy = (
        reference_counts.double() * scales.t().double().square()
    ).sum()
    assert row['scale_implied_squared_displacement'] == float(expected_energy)


def test_group_matched_task_control_fails_if_group_cannot_fill_budget():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    reference = codes.clone()
    reference[0, :2] += 1
    task_gain = torch.zeros((1, 32))
    task_gain[0, 0] = 1
    reconstruction_gain = torch.zeros_like(task_gain)
    legal = codes < 7
    with pytest.raises(ValueError, match='cannot fill matched row/group budget'):
        choose_group_matched_task_neighbours(
            codes,
            [(1, task_gain, reconstruction_gain, legal)],
            torch.tensor([[2]]),
            torch.ones((1, 1)),
            group_size=32,
        )


def test_group_matched_task_control_rejects_invalid_reference_histogram():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    gains = torch.ones_like(codes, dtype=torch.float32)
    reconstruction_gain = torch.zeros_like(gains)
    with pytest.raises(ValueError, match='outside the row/group capacity'):
        choose_group_matched_task_neighbours(
            codes,
            [(1, gains, reconstruction_gain, codes < 7)],
            torch.tensor([[33]]),
            torch.ones((1, 1)),
            group_size=32,
        )


def test_response_matched_task_control_matches_group_count_and_action_energy():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    minus_gain = torch.ones((1, 32))
    plus_gain = torch.zeros((1, 32))
    plus_gain[0, 1] = 5
    plus_gain[0, 2] = 3
    reconstruction_gain = torch.zeros_like(minus_gain)
    proposals = [
        (-1, minus_gain, reconstruction_gain, codes > 0),
        (1, plus_gain, reconstruction_gain, codes < 7),
    ]
    response_energy = torch.full((1, 32), 2.0)
    response_energy[0, 0] = 1.0
    response_energy[0, 1] = 1.05
    response_energy[0, 2] = 1.2

    edited, row = choose_response_matched_task_neighbours(
        codes,
        proposals,
        {(0, 0): [(0, -1, 1.0)]},
        torch.ones((1, 1)),
        response_energy,
        group_size=32,
        relative_tolerance=0.10,
    )

    assert int((edited != codes).sum()) == 1
    assert edited[0, 1] == 5
    assert row['row_group_histogram_exact'] is True
    assert row['response_energy_per_action_within_tolerance'] is True
    assert row['exact_reference_action_overlap'] == 0
    assert row['response_energy_match_max_relative_error'] == pytest.approx(0.05)


def test_response_matched_task_control_rejects_bad_reference_energy_or_direction():
    codes = torch.full((1, 32), 4, dtype=torch.int64)
    minus_gain = torch.ones((1, 32))
    plus_gain = torch.zeros((1, 32))
    reconstruction_gain = torch.zeros_like(minus_gain)
    proposals = [
        (-1, minus_gain, reconstruction_gain, codes > 0),
        (1, plus_gain, reconstruction_gain, codes < 7),
    ]
    response_energy = torch.ones((1, 32))
    with pytest.raises(ValueError, match='does not match'):
        choose_response_matched_task_neighbours(
            codes,
            proposals,
            {(0, 0): [(0, -1, 2.0)]},
            torch.ones((1, 1)),
            response_energy,
            group_size=32,
        )
    with pytest.raises(ValueError, match='not the task-only direction'):
        choose_response_matched_task_neighbours(
            codes,
            proposals,
            {(0, 0): [(0, 1, 1.0)]},
            torch.ones((1, 1)),
            response_energy,
            group_size=32,
        )


def test_packed_neighbour_edit_matches_independent_native_backend():
    from auto_round_extension.torch.qlinear_torch_zp import QuantLinear
    codes = (torch.arange(32 * 32).reshape(32, 32) % 8).to(torch.int64)
    packed = QuantLinear(3, 32, 32, 32, False)
    from research_propagation.compose_gptq_blocks import _pack_zero_codes
    packed.qweight = pack_weight_codes(codes)
    packed.qzeros = _pack_zero_codes(torch.full((1, 32), 3), bits=3, packed_words=3)
    packed.scales.fill_(0.25)
    x = torch.eye(32)
    torch.testing.assert_close(packed(x), ((codes - 4).float() * 0.25).t(), rtol=0, atol=0)
    codes[2, 10] = (codes[2, 10] + 1) % 8
    packed.qweight = pack_weight_codes(codes)
    torch.testing.assert_close(packed(x), ((codes - 4).float() * 0.25).t(), rtol=0, atol=0)
