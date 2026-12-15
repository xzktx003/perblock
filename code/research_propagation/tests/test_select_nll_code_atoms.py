import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from research_propagation.select_nll_code_atoms import (
    causal_shift_mean_nll,
    load_calibration_inputs,
    rank_lowest_mean_scores,
    verify_layout_matches_bank_displacements,
)
from research_propagation.sparse_option_atoms import sparse_atom_responses


def test_load_calibration_inputs_requires_exact_shape_and_integer_ids(tmp_path):
    path = tmp_path / "cal.safetensors"
    save_file({"input_ids": torch.zeros(3, 2048, dtype=torch.long)}, str(path))
    assert tuple(load_calibration_inputs(path).shape) == (3, 2048)
    bad_shape = tmp_path / "bad_shape.safetensors"
    save_file({"input_ids": torch.zeros(2, 2048, dtype=torch.long)}, str(bad_shape))
    with pytest.raises(ValueError, match=r"\[3, 2048\]"):
        load_calibration_inputs(bad_shape)
    bad_dtype = tmp_path / "bad_dtype.safetensors"
    save_file({"input_ids": torch.zeros(3, 2048)}, str(bad_dtype))
    with pytest.raises(ValueError, match="integer"):
        load_calibration_inputs(bad_dtype)


def test_causal_shift_mean_nll_matches_cross_entropy_mean():
    ids = torch.tensor([[0, 1, 2] + [0] * 2045])
    logits = torch.full((1, 2048, 3), -4.0)
    logits[0, 0, 1] = 4.0
    logits[0, 1, 2] = 5.0
    logits[0, 2:, 0] = 6.0
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 3), ids[:, 1:].reshape(-1), reduction="mean")
    torch.testing.assert_close(causal_shift_mean_nll(logits, ids), expected)
    wrong = logits.clone()
    wrong[0, 0] = torch.tensor([4.0, -4.0, -4.0])
    assert causal_shift_mean_nll(wrong, ids) > causal_shift_mean_nll(logits, ids)


def test_rank_lowest_mean_scores_stable_and_validated():
    scores = torch.tensor([[0.0, -1.0, -1.0, 2.0], [0.0, -1.0, -1.0, -3.0]])
    assert rank_lowest_mean_scores(scores, 3) == [1, 2, 3]
    with pytest.raises(ValueError, match="budget"):
        rank_lowest_mean_scores(scores, 5)
    bad = scores.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        rank_lowest_mean_scores(bad, 1)


def test_verify_layout_matches_bank_displacements():
    delta = torch.sparse_coo_tensor(torch.tensor([[0, 0, 1], [1, 3, 0]]), torch.tensor([0.5, -0.25, 1.0]), size=(2, 4)).coalesce()
    bank = {
        "model.layers.0.proj.indices": torch.tensor([1, 3, 4]),
        "model.layers.0.proj.directions": torch.tensor([1, -1, 1]),
    }
    layout = [{"module": "model.layers.0.proj", "start": 0, "stop": 3,
               "indices": [1, 3, 4], "directions": [1, -1, 1]}]
    assert verify_layout_matches_bank_displacements(layout, {"model.layers.0.proj": delta}, bank) == 3
    bad = [{**layout[0], "directions": [1, 1, 1]}]
    with pytest.raises(ValueError, match="directions"):
        verify_layout_matches_bank_displacements(bad, {"model.layers.0.proj": delta}, bank)


def test_per_code_nll_gradient_toy_matches_weight_gradient():
    x = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    weight = torch.tensor([[0.2, -0.1], [0.0, 0.3], [-0.2, 0.4]], requires_grad=True)
    targets = torch.tensor([0, 2])
    logits = x @ weight.t()
    loss = F.cross_entropy(logits, targets, reduction="mean")
    grad_output, grad_weight = torch.autograd.grad(loss, (logits, weight))
    displacement = torch.sparse_coo_tensor(torch.tensor([[0, 2], [1, 0]]), torch.tensor([0.25, -0.5]), size=weight.shape)
    indices, responses = sparse_atom_responses(x, grad_output, displacement)
    for atom, (row, col) in enumerate(indices.t().tolist()):
        torch.testing.assert_close(responses[atom], (grad_weight[row, col] * displacement.coalesce().values()[atom]).double())
