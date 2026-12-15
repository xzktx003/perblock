import pytest
import torch

from research_propagation.probe_first_token_fp_alignment import (
    filter_bank_by_kind,
    fp_linear_first_token,
    replace_first_token,
    residual_alignment,
)


def test_residual_alignment_reports_cosine_and_fraction_reduced():
    anchor = torch.tensor([0.0, 0.0])
    reference = torch.tensor([2.0, 0.0])
    patched = torch.tensor([1.0, 0.0])
    result = residual_alignment(anchor, patched, reference)
    assert result["cosine_to_reference_direction"] == pytest.approx(1.0)
    assert result["anchor_to_reference_norm"] == pytest.approx(2.0)
    assert result["patched_to_reference_norm"] == pytest.approx(1.0)
    assert result["residual_fraction_reduced"] == pytest.approx(0.5)
    away = residual_alignment(anchor, torch.tensor([-1.0, 0.0]), reference)
    assert away["cosine_to_reference_direction"] == pytest.approx(-1.0)
    assert away["residual_fraction_reduced"] < 0


def test_replace_first_token_only_changes_first_position():
    output = torch.zeros(1, 4, 3)
    replacement = torch.ones(1, 1, 3)
    mixed = replace_first_token(output, replacement)
    assert mixed[:, 0].eq(1).all()
    assert mixed[:, 1:].eq(0).all()
    with pytest.raises(ValueError, match="replacement"):
        replace_first_token(output, torch.ones(1, 2, 3))


def test_filter_bank_by_kind_keeps_k_v_or_both():
    bank = {
        "model.layers.0.self_attn.k_proj.indices": torch.tensor([1]),
        "model.layers.0.self_attn.k_proj.directions": torch.tensor([1]),
        "model.layers.0.self_attn.v_proj.indices": torch.tensor([2]),
        "model.layers.0.self_attn.v_proj.directions": torch.tensor([-1]),
    }
    assert set(filter_bank_by_kind(bank, "k")) == {
        "model.layers.0.self_attn.k_proj.indices",
        "model.layers.0.self_attn.k_proj.directions",
    }
    assert set(filter_bank_by_kind(bank, "v")) == {
        "model.layers.0.self_attn.v_proj.indices",
        "model.layers.0.self_attn.v_proj.directions",
    }
    assert set(filter_bank_by_kind(bank, "kv")) == set(bank)


def test_fp_linear_first_token_uses_same_anchor_input_not_trajectory():
    weights = {"m": {"weight": torch.eye(2), "bias": torch.tensor([1.0, -1.0])}}
    x = torch.tensor([[[2.0, 3.0]]])
    out = fp_linear_first_token(weights, "m", x)
    torch.testing.assert_close(out, torch.tensor([[[3.0, 2.0]]]))

