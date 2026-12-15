from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.probe_option_action_response import sparse_action_displacement
from research_propagation.select_sink_channel_code_atoms import choose_channel_from_stats
from research_propagation.select_sink_functional_code_projection import (
    accumulate_quadratic_coefficients,
    channel_legal_code_moves,
    choose_best_direction_per_row,
    init_coeffs,
    load_fp_v_weights,
    quadratic_score,
    select_top_negative_unique,
    validate_fp_shapes,
    v_proj_weight_keys,
)


class TinyPacked(torch.nn.Module):
    def __init__(self, codes: torch.Tensor):
        super().__init__()
        self.bits = 3
        self.group_size = 128
        self.infeatures = 128
        self.outfeatures = int(codes.shape[0])
        self.register_buffer("qweight", pack_weight_codes(codes))
        self.register_buffer(
            "qzeros",
            _pack_zero_codes(torch.full((1, self.outfeatures), 3), bits=3, packed_words=1),
        )
        self.register_buffer("scales", torch.tensor([[0.25, 0.5, 1.0]], dtype=torch.float32)[:, : self.outfeatures])


def test_quadratic_score_matches_explicit_squared_difference():
    m = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    target = torch.tensor([0.25, 0.5, -0.75], dtype=torch.float64)
    delta = torch.tensor(0.125)
    a = m.square().sum()
    b = (m * target).sum()

    expected = ((m * delta - target).square() - target.square()).sum()
    assert torch.allclose(quadratic_score(a, b, delta), expected.double())


def test_topb_keeps_one_direction_per_row_and_ties_minus_direction():
    rows = {
        ("module", 0): [
            {"global_id": 0, "direction": -1, "construction_score": -0.25},
            {"global_id": 1, "direction": 1, "construction_score": -0.25},
        ],
        ("module", 1): [
            {"global_id": 2, "direction": -1, "construction_score": 0.1},
            {"global_id": 3, "direction": 1, "construction_score": -1.0},
        ],
        ("module", 2): [
            {"global_id": 4, "direction": -1, "construction_score": -0.5},
        ],
    }

    assert choose_best_direction_per_row(rows[("module", 0)], "construction_score")["global_id"] == 0
    assert select_top_negative_unique(rows, "construction_score", 3) == [3, 4, 0]


def test_vectorized_channel_moves_match_scalar_displacement_and_boundaries():
    codes = torch.full((3, 128), 4, dtype=torch.long)
    codes[0, 7] = 0
    codes[1, 7] = 7
    module = TinyPacked(codes)

    moves = channel_legal_code_moves(module, 7)
    assert {(int(row["row"]), int(row["direction"])) for row in moves} == {
        (0, 1), (1, -1), (2, -1), (2, 1)
    }
    for row in moves:
        scalar = sparse_action_displacement(
            module,
            torch.tensor([int(row["index"])]),
            torch.tensor([int(row["direction"])]),
        ).values()[0]
        assert float(row["delta"]) == pytest.approx(float(scalar))


def test_fp_loader_filters_v_proj_keys_and_shape_validation(tmp_path):
    model_dir = tmp_path / "fp"
    model_dir.mkdir()
    tensors = {
        "model.layers.0.self_attn.v_proj.weight": torch.ones(2, 3),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 3),
        "lm_head.weight": torch.zeros(3, 3),
    }
    save_file(tensors, str(model_dir / "model-00001-of-00001.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {'
        '"model.layers.0.self_attn.v_proj.weight": "model-00001-of-00001.safetensors",'
        '"model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",'
        '"lm_head.weight": "model-00001-of-00001.safetensors"}}'
    )
    (model_dir / "config.json").write_text('{"hidden_size": 3}')

    index = {"weight_map": {key: "model-00001-of-00001.safetensors" for key in tensors}}
    assert v_proj_weight_keys(index) == ["model.layers.0.self_attn.v_proj.weight"]
    loaded = load_fp_v_weights(model_dir)
    assert set(loaded) == {"model.layers.0.self_attn.v_proj"}
    assert torch.equal(loaded["model.layers.0.self_attn.v_proj"], tensors["model.layers.0.self_attn.v_proj.weight"])

    modules = {"model.layers.0.self_attn.v_proj": SimpleNamespace(outfeatures=2, infeatures=3)}
    assert validate_fp_shapes(loaded, modules, model_dir)["hidden_size"] == 3
    with pytest.raises(ValueError, match="hidden_size"):
        (model_dir / "config.json").write_text('{"hidden_size": 4}')
        validate_fp_shapes(loaded, modules, model_dir)


def test_construction_channel_selection_isolated_from_audit_stats():
    construction_first = torch.tensor([[10.0, 1.0], [10.0, 1.0]])
    construction_first_sq = torch.tensor([[100.0, 1.0], [100.0, 1.0]])
    construction_nonfirst_sq = torch.tensor([[1.0, 100.0], [1.0, 100.0]])
    audit_first = torch.tensor([[1.0, 10.0], [1.0, 10.0]])
    audit_first_sq = torch.tensor([[1.0, 100.0], [1.0, 100.0]])
    audit_nonfirst_sq = torch.tensor([[100.0, 1.0], [100.0, 1.0]])

    construction_choice, *_ = choose_channel_from_stats(
        construction_first, construction_first_sq, construction_nonfirst_sq, first_count=2, nonfirst_count=2
    )
    audit_choice, *_ = choose_channel_from_stats(audit_first, audit_first_sq, audit_nonfirst_sq, first_count=2, nonfirst_count=2)
    assert construction_choice == 0
    assert audit_choice == 1


def test_attention_sink_quadratic_formula_matches_toy_explicit_objectives():
    coeffs = init_coeffs(["m"], {"m": 2})
    alpha = torch.tensor([[[[0.8, 0.2, 0.0], [0.4, 0.4, 0.2]]]], dtype=torch.float32)
    hidden_channel = torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32)
    x0 = hidden_channel[:, 0]
    r0 = torch.tensor([0.25, -0.5], dtype=torch.float32)
    r1 = torch.tensor([1.0, 0.75], dtype=torch.float32)

    accumulate_quadratic_coefficients(coeffs, "construction", "m", 0, alpha, hidden_channel, x0, r0, r1)
    m = torch.matmul(alpha, hidden_channel.unsqueeze(-1)).squeeze(-1).double()
    delta = torch.tensor(-0.125)

    for row in range(2):
        sink_target = alpha[..., 0].double() * r0[row].double()
        sink_expected = ((m * delta - sink_target).square() - sink_target.square()).sum()
        assert torch.allclose(
            quadratic_score(
                coeffs["construction"]["m"]["attention_sink_teacher_a"][row],
                coeffs["construction"]["m"]["attention_sink_teacher_b"][row],
                delta,
            ),
            sink_expected,
        )

        local_target = r0[row].double()
        local_expected = ((x0.double() * delta - local_target).square() - local_target.square()).sum()
        assert torch.allclose(
            quadratic_score(
                coeffs["construction"]["m"]["local_sink_teacher_a"][row],
                coeffs["construction"]["m"]["local_sink_teacher_b"][row],
                delta,
            ),
            local_expected,
        )

        position1_target = alpha[..., 1].double() * r1[row].double()
        position1_expected = ((m * delta - position1_target).square() - position1_target.square()).sum()
        assert torch.allclose(
            quadratic_score(
                coeffs["construction"]["m"]["attention_position1_teacher_a"][row],
                coeffs["construction"]["m"]["attention_position1_teacher_b"][row],
                delta,
            ),
            position1_expected,
        )
