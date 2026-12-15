import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.select_sink_channel_code_atoms import (
    build_layout_and_scores,
    channel_row_actions,
    channel_scores,
    choose_channel_from_stats,
    stable_topk_negative,
)


def test_channel_selection_uses_construction_stats_not_audit_changes():
    first_sum = torch.tensor([[2.0, 1.0], [2.0, 1.0]])
    first_sq = torch.tensor([[4.0, 1.0], [4.0, 1.0]])
    nonfirst_sq = torch.tensor([[1.0, 10.0], [1.0, 10.0]])
    chosen, score, _coh, _sel = choose_channel_from_stats(first_sum, first_sq, nonfirst_sq, first_count=1, nonfirst_count=1)
    assert chosen == 0
    audit_score, *_ = channel_scores(first_sum.flip(1), first_sq.flip(1), nonfirst_sq.flip(1), first_count=1, nonfirst_count=1)
    assert int(audit_score.argmax()) == 1
    assert int(score.argmax()) == 0


def test_stable_topk_negative_tie_break_and_budget_failure():
    scores = torch.tensor([-1.0, -2.0, -2.0, 0.0, -0.5])
    assert stable_topk_negative(scores, 3) == [1, 2, 0]
    with pytest.raises(ValueError, match="fewer"):
        stable_topk_negative(torch.tensor([0.0, -1.0]), 2)
    with pytest.raises(ValueError, match="finite"):
        stable_topk_negative(torch.tensor([float("nan")]), 0)


class TinyPacked(torch.nn.Module):
    def __init__(self, codes):
        super().__init__()
        self.bits = 3
        self.group_size = 128
        self.infeatures = 128
        self.outfeatures = 2
        self.register_buffer("qweight", pack_weight_codes(codes))
        self.register_buffer("qzeros", _pack_zero_codes(torch.full((1, 2), 3), bits=3, packed_words=1))
        self.register_buffer("scales", torch.ones(1, 2))


def test_build_layout_scores_respects_legal_boundaries_and_directions():
    modules = {f"model.layers.{i}.self_attn.v_proj": TinyPacked(torch.full((2, 128), 4, dtype=torch.long)) for i in range(36)}
    # Force first layer row0 at lower code boundary so -1 is illegal; +1 with positive grad is positive and not selected.
    codes = torch.full((2, 128), 4, dtype=torch.long)
    codes[0, 3] = 0
    modules["model.layers.0.self_attn.v_proj"].qweight = pack_weight_codes(codes)
    gradients = {name: torch.tensor([1.0, -1.0]) for name in modules}
    layout, scores, directions = build_layout_and_scores(modules, gradients, 3)
    assert len(layout) == 36
    assert layout[0]["indices"] == [3, 128 + 3]
    assert layout[0]["directions"][0] == 1
    assert scores[0] > 0
    assert scores[1] < 0
    assert directions[1] == 1


def test_vectorized_row_actions_match_explicit_bf16_one_code_moves():
    codes = torch.full((2, 128), 4, dtype=torch.long)
    codes[0, 5] = 0
    codes[1, 5] = 7
    module = TinyPacked(codes)
    module.scales = torch.tensor([[0.3125, 0.6875]])
    gradients = torch.tensor([2.0, -3.0])
    indices, directions, scores = channel_row_actions(module, 5, gradients)
    assert indices == [5, 128 + 5]
    assert directions == [1, -1]
    old = (module.scales.flatten() * (torch.tensor([0.0, 7.0]) - 4.0)).to(torch.bfloat16).float()
    new = (module.scales.flatten() * (torch.tensor([1.0, 6.0]) - 4.0)).to(torch.bfloat16).float()
    expected = gradients.double() * (new - old).double()
    torch.testing.assert_close(torch.tensor(scores, dtype=torch.float64), expected)


def test_streamed_row_contraction_formula_for_chosen_channel():
    grad = torch.tensor([[[1.0, -2.0], [3.0, 4.0]]])
    x_channel = torch.tensor([[5.0, -1.0]])
    coeff = 0.25
    streamed = (grad * x_channel.unsqueeze(-1)).sum((0, 1)).float().double() * coeff
    expected = torch.tensor([(1 * 5 + 3 * -1) * coeff, (-2 * 5 + 4 * -1) * coeff], dtype=torch.float64)
    torch.testing.assert_close(streamed, expected)
