import pytest
import torch

from research_propagation.probe_fp_patch_transfer import (
    apply_real_deltas_to_fp,
    filter_bank_by_kind,
    negate_deltas,
    restore_fp_weights,
    selected_modules_verify_column_from_layout,
)


class TinyFP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, 4, dtype=torch.bfloat16))
        self.in_features = 4


def test_apply_real_deltas_uses_real_units_and_restores():
    module = TinyFP()
    modules = {"model.layers.0.self_attn.v_proj": module}
    delta = torch.zeros(2, 4)
    delta[1, 3] = 0.25
    originals, records = apply_real_deltas_to_fp(modules, {"model.layers.0.self_attn.v_proj": delta})
    assert module.weight.detach().cpu().float()[1, 3].item() == pytest.approx(float(torch.tensor(0.25).to(torch.bfloat16)))
    assert records[0]["nonzero_delta_count"] == 1
    restored = restore_fp_weights(modules, originals)
    assert restored == {"fp_weight_tensors_restored": 1, "verified_equal": True}
    assert module.weight.detach().float().abs().sum().item() == 0


def test_apply_real_deltas_rolls_back_on_failure():
    good = TinyFP()
    modules = {"model.layers.0.self_attn.v_proj": good, "missing": object()}
    with pytest.raises(AttributeError):
        apply_real_deltas_to_fp(modules, {"model.layers.0.self_attn.v_proj": torch.ones(2, 4), "missing": torch.ones(1)})
    assert good.weight.detach().float().abs().sum().item() == 0


def test_negate_deltas_and_kv_filter_direction_control():
    bank = {
        "model.layers.0.self_attn.k_proj.indices": torch.tensor([1]),
        "model.layers.0.self_attn.k_proj.directions": torch.tensor([1]),
        "model.layers.0.self_attn.v_proj.indices": torch.tensor([2]),
        "model.layers.0.self_attn.v_proj.directions": torch.tensor([-1]),
    }
    assert set(filter_bank_by_kind(bank, "v")) == {
        "model.layers.0.self_attn.v_proj.indices",
        "model.layers.0.self_attn.v_proj.directions",
    }
    deltas = {"m": torch.tensor([[0.125, -0.25]])}
    torch.testing.assert_close(negate_deltas(deltas)["m"], torch.tensor([[-0.125, 0.25]]))


def test_selected_modules_verify_column_accepts_fp_in_features():
    modules = {"model.layers.0.self_attn.v_proj": TinyFP()}
    layout = [{"module": "model.layers.0.self_attn.v_proj", "start": 0, "stop": 1,
               "indices": [3], "directions": [1]}]
    selected_modules_verify_column_from_layout(layout, [0], modules, target_column=3)
    with pytest.raises(ValueError, match="column 3"):
        selected_modules_verify_column_from_layout(layout, [0], modules, target_column=2)

