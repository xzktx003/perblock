import pytest
import torch

from research_propagation.probe_token_localized_code_repair import (
    direct_patched_module_forward,
    mix_outputs,
    selected_modules_and_verify_column,
    validate_task_ce_selection,
)


class MockModule(torch.nn.Module):
    def __init__(self, *, fail=False):
        super().__init__()
        self.infeatures = 512
        self.register_buffer("qweight", torch.tensor([2.0]))
        self.fail = fail

    def forward(self, x):
        if self.fail:
            raise RuntimeError("forward failed")
        return x * self.qweight


def test_direct_patched_module_forward_restores_on_success_and_error():
    module = MockModule()
    out = direct_patched_module_forward(module, torch.tensor([5.0]), (torch.tensor([3.0]),))
    assert out.item() == 15.0
    assert module.qweight.item() == 2.0
    failing = MockModule(fail=True)
    with pytest.raises(RuntimeError, match="forward failed"):
        direct_patched_module_forward(failing, torch.tensor([7.0]), (torch.tensor([3.0]),))
    assert failing.qweight.item() == 2.0


def test_mix_outputs_dispatches_all_peak_and_nonpeak_masks():
    original = torch.zeros(1, 4, 2)
    patched = torch.ones(1, 4, 2)
    peak = torch.tensor([[False, True, False, False]])
    allmask = torch.ones(1, 4, dtype=torch.bool)
    torch.testing.assert_close(mix_outputs(original, patched, allmask), patched)
    peak_only = mix_outputs(original, patched, peak)
    assert peak_only[0, 1].eq(1).all()
    assert peak_only.sum().item() == 2
    nonpeak = mix_outputs(original, patched, ~peak)
    assert nonpeak[0, 1].eq(0).all()
    assert nonpeak.sum().item() == 6


def test_selected_modules_verify_all_task_ce_ids_are_column_396():
    modules = {"model.layers.35.k_proj": MockModule()}
    layout = [{"module": "model.layers.35.k_proj", "start": 0, "stop": 2,
               "indices": [396, 512 + 396], "directions": [1, -1]}]
    result = selected_modules_and_verify_column(layout, [0, 1], modules)
    assert result == {"model.layers.35.k_proj": [0, 1]}
    bad = [{"module": "model.layers.35.k_proj", "start": 0, "stop": 1,
            "indices": [397], "directions": [1]}]
    with pytest.raises(ValueError, match="column 397"):
        selected_modules_and_verify_column(bad, [0], modules)


def test_validate_task_ce_selection_only_accepts_exact_rule_and_budget():
    frozen = {"selections": {"task_ce_gradient": {"global_ids": list(range(256))}}}
    assert validate_task_ce_selection(frozen)[:3] == [0, 1, 2]
    with pytest.raises(ValueError, match="only accepts"):
        validate_task_ce_selection({"selections": {"greedy": {"global_ids": list(range(256))}}})
    with pytest.raises(ValueError, match="exactly 256"):
        validate_task_ce_selection({"selections": {"task_ce_gradient": {"global_ids": [0]}}})

