"""Diagnostics for sparse option-score response atoms.

These helpers are mathematical probes only.  They do not materialize qweights,
choose deployment blocks, or claim downstream quality.  The selector always
returns exactly the requested binary budget so static and greedy rules are
budget-matched, even when later atoms do not improve the surrogate loss.
"""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F


def _finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")


def sparse_atom_responses(
    inputs: torch.Tensor,
    output_gradient: torch.Tensor,
    displacement: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-coordinate contractions for a sparse linear displacement.

    For a coalesced atom ``(row, col, delta)``, the returned value is
    ``sum_tokens output_gradient[:, row] * inputs[:, col] * delta``.  The atom
    order is the displacement's coalesced COO order.  Chunking bounds temporary
    dense memory for large atom banks.
    """

    if inputs.device != output_gradient.device:
        raise ValueError("inputs and output_gradient must be on the same device")
    if inputs.shape[:-1] != output_gradient.shape[:-1]:
        raise ValueError("input and gradient batch dimensions differ")
    if displacement.layout != torch.sparse_coo or displacement.ndim != 2:
        raise ValueError("sparse COO displacement required")
    if displacement.shape != (output_gradient.shape[-1], inputs.shape[-1]):
        raise ValueError("displacement shape mismatch")
    if chunk_size <= 0:
        raise ValueError("positive chunk_size required")
    _finite_tensor("inputs", inputs)
    _finite_tensor("output_gradient", output_gradient)
    device = inputs.device
    displacement = displacement.detach().to(device).coalesce()
    _finite_tensor("displacement values", displacement.values())
    indices = displacement.indices().long()
    values = displacement.values().double()
    x = inputs.detach().reshape(-1, inputs.shape[-1]).double()
    g = output_gradient.detach().reshape(-1, output_gradient.shape[-1]).double()
    responses = torch.empty(values.numel(), dtype=torch.float64, device=device)
    for start in range(0, values.numel(), chunk_size):
        end = min(start + chunk_size, values.numel())
        rows = indices[0, start:end]
        cols = indices[1, start:end]
        responses[start:end] = (g[:, rows] * x[:, cols]).sum(0) * values[start:end]
    return indices, responses


def _validate_selector_inputs(
    scores: torch.Tensor,
    responses: torch.Tensor,
    gold: torch.Tensor,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    scores = torch.as_tensor(scores, dtype=torch.float64, device="cpu")
    responses = torch.as_tensor(responses, dtype=torch.float64, device="cpu")
    gold = torch.as_tensor(gold, dtype=torch.long, device="cpu")
    if scores.ndim != 2 or scores.shape[1] != 4:
        raise ValueError("scores must have shape [documents, 4]")
    if responses.ndim != 3 or responses.shape[:2] != scores.shape:
        raise ValueError("responses must have shape [documents, 4, atoms]")
    if gold.ndim != 1 or gold.numel() != scores.shape[0]:
        raise ValueError("gold must have shape [documents]")
    if not ((gold >= 0) & (gold < 4)).all():
        raise ValueError("gold labels must be in [0, 3]")
    if budget < 0 or budget > responses.shape[2]:
        raise ValueError("budget must be between zero and the number of atoms")
    _finite_tensor("scores", scores)
    _finite_tensor("responses", responses)
    return scores, responses, gold, int(budget)


def option_cross_entropy(scores: torch.Tensor, gold: torch.Tensor) -> float:
    scores = torch.as_tensor(scores, dtype=torch.float64, device="cpu")
    gold = torch.as_tensor(gold, dtype=torch.long, device="cpu")
    if scores.ndim != 2 or scores.shape[0] != gold.numel():
        raise ValueError("scores/gold shape mismatch")
    _finite_tensor("scores", scores)
    return float(F.cross_entropy(scores, gold, reduction="mean"))


def _stable_topk_smallest(values: torch.Tensor, budget: int) -> list[int]:
    if budget == 0:
        return []
    # Stable tie-break by atom id without relying on torch.argsort(stable=...).
    return sorted(range(values.numel()), key=lambda index: (float(values[index]), index))[:budget]


def static_initial_gradient_topk(scores: torch.Tensor, responses: torch.Tensor, gold: torch.Tensor, budget: int) -> dict[str, Any]:
    """Select exactly ``budget`` atoms by the initial CE linearization."""

    scores, responses, gold, budget = _validate_selector_inputs(scores, responses, gold, budget)
    current = scores.clone().requires_grad_(True)
    loss = F.cross_entropy(current, gold, reduction="mean")
    gradient = torch.autograd.grad(loss, current)[0].detach()
    linear_change = (gradient.unsqueeze(-1) * responses).sum((0, 1))
    chosen = _stable_topk_smallest(linear_change, budget)
    adjusted = scores + (responses[:, :, chosen].sum(-1) if chosen else torch.zeros_like(scores))
    return {
        "chosen_ids": chosen,
        "initial_objective": float(loss.detach()),
        "final_objective": option_cross_entropy(adjusted, gold),
        "linearized_changes": [float(linear_change[index]) for index in chosen],
        "objective_history": [float(loss.detach()), option_cross_entropy(adjusted, gold)],
        "rule": "static_initial_gradient_topk",
    }


def matched_diagonal_quadratic_topk(scores: torch.Tensor, responses: torch.Tensor, gold: torch.Tensor, budget: int) -> dict[str, Any]:
    """Select exactly ``budget`` atoms with the initial CE diagonal quadratic.

    For each document and atom, the CE Hessian term for option response vector
    ``r`` is ``p·r² - (p·r)²``.  The ranking score is the mean over documents of
    ``g·r + 0.5 * rᵀH_softmax r``.  This is still a per-atom diagonal surrogate;
    cross-atom interactions are intentionally left to the exact greedy control.
    """

    scores, responses, gold, budget = _validate_selector_inputs(scores, responses, gold, budget)
    probabilities = scores.softmax(dim=1)
    gradient = probabilities.clone()
    gradient[torch.arange(scores.shape[0]), gold] -= 1.0
    linear = (gradient.unsqueeze(-1) * responses).sum(1)
    mean_response = (probabilities.unsqueeze(-1) * responses).sum(1)
    second = (probabilities.unsqueeze(-1) * responses.square()).sum(1) - mean_response.square()
    quadratic_score = (linear + 0.5 * second).mean(0)
    chosen = _stable_topk_smallest(quadratic_score, budget)
    adjusted = scores + (responses[:, :, chosen].sum(-1) if chosen else torch.zeros_like(scores))
    return {
        "chosen_ids": chosen,
        "initial_objective": option_cross_entropy(scores, gold),
        "final_objective": option_cross_entropy(adjusted, gold),
        "diagonal_quadratic_scores": [float(quadratic_score[index]) for index in chosen],
        "objective_history": [option_cross_entropy(scores, gold), option_cross_entropy(adjusted, gold)],
        "rule": "matched_diagonal_quadratic_topk",
    }


def sequential_greedy_exact_ce(
    scores: torch.Tensor,
    responses: torch.Tensor,
    gold: torch.Tensor,
    budget: int,
    *,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Sequentially select exactly ``budget`` unique atoms by exact CE marginal.

    The objective is ``mean CE(scores + sum selected responses, gold)`` with
    temperature 1.  Each step recomputes the exact marginal loss for all
    remaining atoms.  Ties are resolved by smaller atom id.
    """

    started = time.perf_counter()
    scores, responses, gold, budget = _validate_selector_inputs(scores, responses, gold, budget)
    if chunk_size <= 0:
        raise ValueError("positive chunk_size required")
    current = scores.clone()
    selected: list[int] = []
    selected_mask = torch.zeros(responses.shape[2], dtype=torch.bool)
    objective_history = [option_cross_entropy(current, gold)]
    for _step in range(budget):
        best_loss: float | None = None
        best_atom: int | None = None
        for start in range(0, responses.shape[2], chunk_size):
            end = min(start + chunk_size, responses.shape[2])
            trial = current.unsqueeze(0) + responses[:, :, start:end].permute(2, 0, 1)
            losses = (trial.logsumexp(dim=2) - trial[:, torch.arange(current.shape[0]), gold]).mean(1)
            losses = losses.masked_fill(selected_mask[start:end], torch.inf)
            chunk_loss, chunk_offset = losses.min(dim=0)
            if torch.isfinite(chunk_loss):
                atom = start + int(chunk_offset)
                trial_loss = float(chunk_loss)
                if best_loss is None or trial_loss < best_loss or (trial_loss == best_loss and atom < best_atom):
                    best_loss = trial_loss
                    best_atom = atom
        if best_atom is None:
            raise RuntimeError("no remaining atom available despite positive budget")
        selected_mask[best_atom] = True
        selected.append(int(best_atom))
        current = current + responses[:, :, best_atom]
        objective_history.append(float(best_loss))
    return {
        "chosen_ids": selected,
        "initial_objective": objective_history[0],
        "final_objective": objective_history[-1],
        "objective_history": objective_history,
        "elapsed_seconds": time.perf_counter() - started,
        "rule": "sequential_greedy_exact_ce",
    }


def compare_static_vs_greedy(
    scores: torch.Tensor,
    responses: torch.Tensor,
    gold: torch.Tensor,
    budget: int,
    *,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Return budget-matched static-gradient and exact-greedy diagnostics."""

    return {
        "static_initial_gradient_topk": static_initial_gradient_topk(scores, responses, gold, budget),
        "matched_diagonal_quadratic_topk": matched_diagonal_quadratic_topk(scores, responses, gold, budget),
        "sequential_greedy_exact_ce": sequential_greedy_exact_ce(scores, responses, gold, budget, chunk_size=chunk_size),
        "budget": int(budget),
        "objective": "mean cross_entropy(scores + sum_selected_responses, gold), temperature=1",
        "scope": "CPU discrete surrogate diagnostic; exact budget even if later atoms do not improve loss",
    }
