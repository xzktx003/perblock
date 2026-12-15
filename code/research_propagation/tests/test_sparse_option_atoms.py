import pytest
import torch
import torch.nn.functional as F

from research_propagation.option_action_response import sparse_linear_response
from research_propagation.sparse_option_atoms import (
    compare_static_vs_greedy,
    matched_diagonal_quadratic_topk,
    sequential_greedy_exact_ce,
    sparse_atom_responses,
    static_initial_gradient_topk,
)


def test_sparse_atom_responses_match_autograd_each_coordinate():
    x = torch.tensor([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]])
    weight = torch.tensor([[0.2, -0.1, 0.3], [0.4, 0.5, -0.2]], requires_grad=True)
    output = x @ weight.t()
    score = output.tanh().sum()
    grad_output, grad_weight = torch.autograd.grad(score, (output, weight))
    indices = torch.tensor([[0, 0, 1, 1], [0, 2, 1, 2]])
    values = torch.tensor([0.25, -0.5, 0.75, -0.125])
    displacement = torch.sparse_coo_tensor(indices, values, size=weight.shape)
    atom_indices, responses = sparse_atom_responses(x, grad_output, displacement, chunk_size=2)
    assert torch.equal(atom_indices, displacement.coalesce().indices())
    for atom, (row, col) in enumerate(atom_indices.t().tolist()):
        expected = grad_weight[row, col].double() * displacement.coalesce().values()[atom].double()
        torch.testing.assert_close(responses[atom], expected)


def test_sparse_atom_responses_sum_to_sparse_linear_response():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5)
    grad = torch.randn(2, 3, 4)
    indices = torch.tensor([[0, 1, 2, 3, 3], [1, 2, 3, 4, 0]])
    values = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5])
    displacement = torch.sparse_coo_tensor(indices, values, size=(4, 5))
    _, responses = sparse_atom_responses(x, grad, displacement, chunk_size=2)
    total = sparse_linear_response(x, grad, displacement)
    torch.testing.assert_close(responses.sum(), total)


def test_greedy_exact_ce_beats_static_under_cross_atom_redundancy():
    scores = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    responses = torch.zeros(1, 4, 3)
    responses[0, :, 0] = torch.tensor([0.0, -8.0, 0.0, 0.0])
    responses[0, :, 1] = torch.tensor([0.0, -8.0, 0.0, 0.0])
    responses[0, :, 2] = torch.tensor([0.0, 0.0, -3.0, -3.0])
    gold = torch.tensor([0])
    static = static_initial_gradient_topk(scores, responses, gold, 2)
    greedy = sequential_greedy_exact_ce(scores, responses, gold, 2, chunk_size=2)
    assert static["chosen_ids"] == [0, 1]
    assert greedy["chosen_ids"] == [2, 0]
    assert greedy["final_objective"] < static["final_objective"]


def test_matched_diagonal_quadratic_matches_autograd_hessian():
    scores = torch.tensor([[0.3, -0.2, 0.1, 0.0]], dtype=torch.float64)
    responses = torch.tensor(
        [[[0.5, -0.1, 0.2], [-0.3, 0.4, 0.1], [0.2, -0.2, -0.5], [0.0, 0.3, 0.4]]],
        dtype=torch.float64,
    )
    gold = torch.tensor([2])
    result = matched_diagonal_quadratic_topk(scores, responses, gold, 3)

    def ce(vector):
        return F.cross_entropy(vector.reshape(1, 4), gold, reduction="mean")

    base = scores.reshape(-1).clone().requires_grad_(True)
    grad = torch.autograd.grad(ce(base), base, create_graph=True)[0].detach()
    hessian = torch.autograd.functional.hessian(ce, base).detach()
    expected = []
    for atom in range(responses.shape[-1]):
        direction = responses[0, :, atom]
        expected.append(float(grad.dot(direction) + 0.5 * direction @ hessian @ direction))
    by_atom = dict(zip(result["chosen_ids"], result["diagonal_quadratic_scores"]))
    assert set(by_atom) == {0, 1, 2}
    for atom, value in enumerate(expected):
        assert by_atom[atom] == pytest.approx(value)


def test_compare_static_vs_greedy_returns_exact_budget_even_when_nonimproving():
    scores = torch.zeros(1, 4)
    responses = torch.zeros(1, 4, 2)
    gold = torch.tensor([0])
    result = compare_static_vs_greedy(scores, responses, gold, 2, chunk_size=1)
    assert result["static_initial_gradient_topk"]["chosen_ids"] == [0, 1]
    assert result["sequential_greedy_exact_ce"]["chosen_ids"] == [0, 1]
    assert len(result["sequential_greedy_exact_ce"]["objective_history"]) == 3


def test_batched_greedy_matches_bruteforce_chunk_independent_result():
    torch.manual_seed(3)
    scores = torch.randn(3, 4, dtype=torch.float64)
    responses = torch.randn(3, 4, 7, dtype=torch.float64) * 0.2
    responses[:, :, 4] = responses[:, :, 2]
    gold = torch.tensor([0, 2, 1])

    def brute(chunk_size):
        current = scores.clone()
        selected = []
        history = [float(F.cross_entropy(current, gold))]
        for _ in range(3):
            best = None
            best_atom = None
            for atom in range(responses.shape[-1]):
                if atom in selected:
                    continue
                value = float(F.cross_entropy(current + responses[:, :, atom], gold))
                if best is None or value < best or (value == best and atom < best_atom):
                    best = value
                    best_atom = atom
            selected.append(best_atom)
            current = current + responses[:, :, best_atom]
            history.append(best)
        return selected, history

    expected_ids, expected_history = brute(chunk_size=1)
    for chunk_size in (1, 2, 5, 99):
        actual = sequential_greedy_exact_ce(scores, responses, gold, 3, chunk_size=chunk_size)
        assert actual["chosen_ids"] == expected_ids
        assert actual["objective_history"] == pytest.approx(expected_history)


def test_selector_budget_bounds_and_nonfinite_rejected():
    scores = torch.zeros(1, 4)
    responses = torch.zeros(1, 4, 1)
    gold = torch.tensor([0])
    with pytest.raises(ValueError, match="budget"):
        sequential_greedy_exact_ce(scores, responses, gold, 2)
    bad = responses.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        sequential_greedy_exact_ce(scores, bad, gold, 1)
    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        sequential_greedy_exact_ce(scores, responses, torch.tensor([4]), 1)


def test_sparse_atom_response_validation():
    x = torch.zeros(2, 3)
    grad = torch.zeros(2, 2)
    displacement = torch.zeros(2, 3).to_sparse()
    with pytest.raises(ValueError, match="positive chunk"):
        sparse_atom_responses(x, grad, displacement, chunk_size=0)
    with pytest.raises(ValueError, match="finite"):
        sparse_atom_responses(torch.tensor([[float("inf"), 0.0, 0.0]]), torch.zeros(1, 2), displacement)
    with pytest.raises(ValueError, match="sparse COO"):
        sparse_atom_responses(x, grad, torch.zeros(2, 3))
