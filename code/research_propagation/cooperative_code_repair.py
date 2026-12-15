"""Exact one/two-action search in a small, frozen integer-action bank.

This is a mechanism prototype, not a validated model-level repair algorithm.
Responses must be measured at the same fixed anchor input and output row.
The quadratic identity is elementary; no downstream guarantee is implied.
"""
from __future__ import annotations

from itertools import combinations
import math

import torch


def select_budget_matched_actions(task_gains, reconstruction_gains, energies, coordinates,
                                 *, count, energy_cap, require_shared_budget):
    """Exact tiny-bank control with fixed cardinality and common energy cap.

    Reconstruction gains are additive surrogates, not full-network guarantees.
    None means infeasible, and must not silently be converted to a smaller set.
    """
    n = len(task_gains)
    if not (len(reconstruction_gains) == len(energies) == len(coordinates) == n):
        raise ValueError('mismatched action arrays')
    if count not in (0, 1, 2) or not math.isfinite(energy_cap) or energy_cap < 0:
        raise ValueError('invalid budget')
    if any(not math.isfinite(float(v)) for seq in (task_gains, reconstruction_gains, energies) for v in seq):
        raise ValueError('nonfinite action score')
    if any(v < 0 for v in energies):
        raise ValueError('negative energy')
    if count == 0:
        return []
    best, best_gain = None, 0.0
    for indices in combinations(range(n), count):
        if len({coordinates[i] for i in indices}) != count:
            continue
        if sum(energies[i] for i in indices) > energy_cap + 1e-12 * max(1.0, energy_cap):
            continue
        if require_shared_budget and sum(reconstruction_gains[i] for i in indices) <= 0:
            continue
        gain = sum(task_gains[i] for i in indices)
        if gain > best_gain:
            best, best_gain = list(indices), gain
    return best


def select_cooperative_actions(residual, responses, task_gains, coordinates,
                               *, max_edits=2, minimum_local_gain=0.0, include_interactions=True):
    """Maximize the additive task surrogate over feasible singles/pairs.

    residual: flattened anchor-minus-source output for one output row.
    responses: [candidate, sample] actual linear output displacement.
    coordinates: input-column IDs; two directions of one code cannot coexist.
    Only sets strictly improving fixed-input reconstruction are accepted.
    Enumeration is exact only within this supplied bank, for max_edits <= 2.
    include_interactions=False is an ablation: feasibility then uses the sum
    of individual changes, not the true combined reconstruction change.
    """
    r = torch.as_tensor(residual).detach().to(dtype=torch.float64, device='cpu')
    u = torch.as_tensor(responses).detach().to(dtype=torch.float64, device='cpu')
    g = torch.as_tensor(task_gains).detach().to(dtype=torch.float64, device='cpu')
    if r.ndim != 1 or u.ndim != 2 or u.shape[1] != r.numel() or not r.numel():
        raise ValueError('responses and residual must share nonempty sample coordinates')
    if g.shape != (u.shape[0],) or len(coordinates) != u.shape[0]:
        raise ValueError('one gain and coordinate required per action')
    if max_edits not in (1, 2) or minimum_local_gain < 0:
        raise ValueError('invalid search budget or local improvement threshold')
    if not all(torch.isfinite(x).all() for x in (r, u, g)):
        raise ValueError('nonfinite inputs')
    # Includes correlations between actions; never replace Gram by its diagonal.
    gram = u @ u.t() / r.numel()
    linear = 2 * (u @ r) / r.numel()
    best = {'indices': [], 'task_predicted_gain': 0.0,
            'local_reconstruction_change': 0.0, 'interaction_term': 0.0}
    for count in range(1, max_edits + 1):
        for indices in combinations(range(len(coordinates)), count):
            if len({coordinates[i] for i in indices}) != count:
                continue
            gain = float(g[list(indices)].sum())
            if gain <= best['task_predicted_gain']:
                continue
            change = float(linear[list(indices)].sum())
            change += sum(float(gram[i, j]) for i in indices for j in indices
                          if include_interactions or i == j)
            if change >= -minimum_local_gain:
                continue
            interaction = sum(float(gram[i, j]) for i in indices for j in indices if i != j)
            best = {'indices': list(indices), 'task_predicted_gain': gain,
                    'local_reconstruction_change': change if include_interactions else change + interaction,
                    'selection_surrogate_change': change, 'interaction_term': interaction}
    return best
