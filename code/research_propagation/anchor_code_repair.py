"""Sparse integer-neighbour repair of an existing W3 deployment anchor.

Diagonal reconstruction gains are screening surrogates, not downstream bounds.
The discrete action is applied directly to packed codes; scales never change.
"""
from __future__ import annotations

import math

import torch
from research_propagation.compose_gptq_blocks import _pack_zero_codes, _unpack_zero_codes


def unpack_weight_codes(qweight):
    return _unpack_zero_codes(qweight.cpu().t().contiguous(), bits=3,
                              out_features=qweight.shape[0] * 32 // 3)


def pack_weight_codes(codes):
    if codes.shape[1] % 32:
        raise ValueError('W3 input width must be divisible by 32')
    return _pack_zero_codes(codes.cpu(), bits=3, packed_words=codes.shape[1] // 32 * 3).t().contiguous()


def neighbour_scores(codes, scales, zeros, fp_weight, task_gradient, input_energy, group_size):
    """Score both legal one-code moves in original anchor coordinates.

    Under diagonal input covariance, reconstruction gain is exact for the
    corresponding diagonal quadratic surrogate. Cross-coordinate covariance
    and nonlinear downstream curvature remain unmodelled.
    """
    device = task_gradient.device
    codes = codes.to(device)
    s = scales.to(device).t().repeat_interleave(group_size, dim=1)
    z = zeros.to(device).repeat_interleave(group_size, dim=1)
    if s.shape != codes.shape or z.shape != codes.shape or fp_weight.shape != codes.shape:
        raise ValueError('incompatible packed group shapes')
    if not torch.isfinite(s).all() or torch.any(s == 0):
        raise ValueError('scales must be finite and nonzero')
    w = (s * (codes - z)).float()
    residual = w - fp_weight.float()
    energy = input_energy.to(device).float().reshape(1, -1)
    proposals = []
    for sign in (-1, 1):
        delta = s.float() * sign
        task_gain = -task_gradient.float() * delta
        reconstruction_gain = -(2 * residual * delta + delta.square()) * energy
        legal = (codes + sign >= 0) & (codes + sign <= 7)
        proposals.append((sign, task_gain, reconstruction_gain, legal))
    return proposals


def choose_neighbours(codes, proposals, budget, rule):
    """At most one adjacent-code action per coordinate, deterministic on ties."""
    if budget < 0 or budget > codes.numel() or rule not in ('joint', 'task_only', 'local_error'):
        raise ValueError('invalid code budget or rule')
    device = proposals[0][1].device
    best = torch.zeros(codes.shape, device=device)
    directions = torch.zeros(codes.shape, dtype=torch.int8, device=device)
    for sign, task_gain, reconstruction_gain, legal in proposals:
        if not torch.isfinite(task_gain).all() or not torch.isfinite(reconstruction_gain).all():
            raise ValueError('nonfinite edit scores')
        score = reconstruction_gain if rule == 'local_error' else task_gain
        valid = legal & (score > 0)
        if rule == 'joint':
            valid &= reconstruction_gain > 0
        take = valid & (score > best)
        best = torch.where(take, score, best)
        directions = torch.where(take, sign, directions)
    # Stable sort fixes coordinate tie breaking without random-seed sweeps.
    indices = torch.argsort(best.flatten(), descending=True, stable=True)[:budget]
    indices = indices[best.flatten()[indices] > 0]
    edited = codes.to(device).clone().flatten()
    edited[indices] += directions.flatten()[indices]
    delta = (edited.reshape(codes.shape) - codes.to(device)).float()
    task_total = reconstruction_total = 0.0
    for sign, task_gain, reconstruction_gain, _ in proposals:
        chosen = delta == sign
        task_total += float(task_gain[chosen].sum())
        reconstruction_total += float(reconstruction_gain[chosen].sum())
    return edited.reshape(codes.shape).cpu(), {
        'edited_codes': len(indices), 'task_predicted_gain': task_total,
        'diagonal_reconstruction_predicted_gain': reconstruction_total,
        'rule': rule, 'code_budget': budget,
    }


def choose_energy_limited_neighbours(codes, proposals, budget, response_energy, energy_budget):
    """Task-only density ranking under a joint-matched displacement energy cap.

    This is a control heuristic, not an exact knapsack solver. The selected
    prefix obeys both caps, and may contain fewer edits than the joint rule.
    """
    if energy_budget < 0 or budget < 0:
        raise ValueError('budgets must be nonnegative')
    energy = response_energy.float()
    if energy.shape != codes.shape or not torch.isfinite(energy).all() or (energy < 0).any():
        raise ValueError('invalid response displacement energy')
    best, directions = torch.zeros_like(energy), torch.zeros_like(energy, dtype=torch.int8)
    for sign, gain, _, legal in proposals:
        take = legal & (gain > best)
        best = torch.where(take, gain, best)
        directions = torch.where(take, sign, directions)
    density = best / energy.clamp_min(1e-30)
    ranked = torch.argsort(density.flatten(), descending=True, stable=True)
    ranked = ranked[best.flatten()[ranked] > 0][:budget]
    keep = energy.flatten()[ranked].double().cumsum(0) <= energy_budget
    indices = ranked[keep]
    edited = codes.to(energy.device).clone().flatten()
    edited[indices] += directions.flatten()[indices]
    return edited.reshape(codes.shape).cpu(), {
        'edited_codes': len(indices), 'task_predicted_gain': float(best.flatten()[indices].sum()),
        'rule': 'task_energy_budget', 'code_budget': budget,
        'response_displacement_energy_cap': energy_budget,
        'diagonal_reconstruction_predicted_gain': sum(float(r[(edited.reshape(codes.shape) - codes.to(energy.device)) == sign].sum())
                                                     for sign, _, r, _ in proposals)}


def choose_group_matched_task_neighbours(
    codes, proposals, reference_group_counts, scales, group_size
):
    """Choose task-only edits with the reference's exact row/group histogram.

    Matching edited-code counts per output row and quantization group also
    matches the exact squared scale-implied weight-displacement budget: every
    code step in a row/group uses the same stored scale.  It intentionally does
    not match the activation-weighted response energy, which depends on the
    edited columns, or backend-rounding differences in BF16 deployment.
    """
    if (isinstance(group_size, bool) or not isinstance(group_size, int)
            or group_size <= 0 or codes.ndim != 2 or codes.shape[1] % group_size):
        raise ValueError('codes must be a matrix with a positive divisible group size')
    if not proposals:
        raise ValueError('at least one proposal direction is required')
    device = proposals[0][1].device
    current = codes.to(device)
    if (current < 0).any() or (current > 7).any():
        raise ValueError('current codes must remain in the W3 code range')
    scale_grid = scales.to(device).float().t()
    group_count = current.shape[1] // group_size
    if scale_grid.shape != (current.shape[0], group_count):
        raise ValueError('scales must have shape [groups, output_rows]')
    if not torch.isfinite(scale_grid).all():
        raise ValueError('scales must be finite')
    reference_counts = torch.as_tensor(reference_group_counts, device=device)
    if reference_counts.shape != (current.shape[0], group_count):
        raise ValueError('reference_group_counts must have shape [output_rows, groups]')
    if (reference_counts.dtype == torch.bool or reference_counts.is_floating_point()
            or reference_counts.is_complex()):
        raise ValueError('reference_group_counts must use an integer dtype')
    if (reference_counts < 0).any() or (reference_counts > group_size).any():
        raise ValueError('reference_group_counts are outside the row/group capacity')

    best = torch.zeros(current.shape, device=device, dtype=proposals[0][1].dtype)
    directions = torch.zeros(current.shape, device=device, dtype=torch.int8)
    for sign, task_gain, _reconstruction_gain, legal in proposals:
        if task_gain.shape != current.shape or legal.shape != current.shape:
            raise ValueError('proposal tensors must match codes')
        valid = legal & (task_gain > 0)
        take = valid & (task_gain > best)
        best = torch.where(take, task_gain, best)
        directions = torch.where(take, sign, directions)

    reference_counts_cpu = reference_counts.detach().cpu()
    best_cpu = best.detach().cpu()
    directions_cpu = directions.detach().cpu()
    edited = codes.detach().cpu().clone()
    selected_by_sign = {-1: [], 1: []}
    active_coordinates = torch.nonzero(reference_counts_cpu, as_tuple=False).tolist()
    for row, group in active_coordinates:
        count = int(reference_counts_cpu[row, group])
        start = group * group_size
        stop = start + group_size
        eligible = torch.nonzero(best_cpu[row, start:stop] > 0, as_tuple=False).flatten()
        if eligible.numel() < count:
            raise ValueError(
                f'task-only actions cannot fill matched row/group budget at ({row}, {group})'
            )
        order = torch.argsort(best_cpu[row, start:stop][eligible], descending=True, stable=True)
        selected = eligible[order[:count]] + start
        edited[row, selected] += directions_cpu[row, selected].to(edited.dtype)
        for column in selected.tolist():
            selected_by_sign[int(directions_cpu[row, column])].append((row, column))

    control_delta = edited != codes.detach().cpu()
    control_counts = control_delta.reshape(
        current.shape[0], group_count, group_size
    ).sum(dim=2)
    if not torch.equal(control_counts, reference_counts_cpu):
        raise RuntimeError('group-matched control changed the row/group edit histogram')

    scale_grid_cpu = scale_grid.detach().cpu().double()
    reference_scale_energy = (reference_counts_cpu.double() * scale_grid_cpu.square()).sum()
    control_scale_energy = (control_counts.double() * scale_grid_cpu.square()).sum()
    if reference_scale_energy != control_scale_energy:
        raise RuntimeError('group-matched control changed scale-implied squared displacement')

    task_total = 0.0
    reconstruction_total = 0.0
    for sign, task_gain, reconstruction_gain, _legal in proposals:
        selected = selected_by_sign[sign]
        if not selected:
            continue
        row_indices = torch.tensor([coordinate[0] for coordinate in selected], device=device)
        columns = torch.tensor([coordinate[1] for coordinate in selected], device=device)
        task_total += float(task_gain[row_indices, columns].sum())
        reconstruction_total += float(reconstruction_gain[row_indices, columns].sum())
    return edited.cpu(), {
        'edited_codes': int(control_delta.sum().item()),
        'reference_edited_codes': int(reference_counts_cpu.sum().item()),
        'matched_active_row_groups': len(active_coordinates),
        'row_group_histogram_exact': True,
        'scale_implied_squared_displacement_exact': True,
        'scale_implied_squared_displacement': float(control_scale_energy),
        'task_predicted_gain': task_total,
        'diagonal_reconstruction_predicted_gain': reconstruction_total,
        'rule': 'group_matched_task',
    }


def choose_response_matched_task_neighbours(
    codes,
    proposals,
    reference_actions_by_group,
    scales,
    response_energy,
    group_size,
    relative_tolerance=0.10,
):
    """Build a task-only control matched to joint's group and response energy.

    Every selected task-only action must lie in the same output-row/group as a
    joint action and have scale-weighted input-response energy within the
    relative tolerance of that action. The greedy one-to-one assignment keeps
    the exact row/group code-count histogram and falls back to a joint action
    only when it is the only free compatible coordinate.
    """
    if (isinstance(group_size, bool) or not isinstance(group_size, int)
            or group_size <= 0 or codes.ndim != 2 or codes.shape[1] % group_size):
        raise ValueError('codes must be a matrix with a positive divisible group size')
    if not math.isfinite(float(relative_tolerance)) or not 0.0 <= relative_tolerance < 1.0:
        raise ValueError('relative_tolerance must be finite and in [0, 1)')
    if not proposals:
        raise ValueError('at least one proposal direction is required')

    device = proposals[0][1].device
    current = codes.to(device)
    if (current < 0).any() or (current > 7).any():
        raise ValueError('current codes must remain in the W3 code range')
    energy = response_energy.to(device).float()
    if energy.shape != current.shape or not torch.isfinite(energy).all() or (energy < 0).any():
        raise ValueError('response_energy must be finite, nonnegative, and match codes')

    group_count = current.shape[1] // group_size
    scale_grid = scales.to(device).float().t()
    if scale_grid.shape != (current.shape[0], group_count) or not torch.isfinite(scale_grid).all():
        raise ValueError('scales must be finite with shape [groups, output_rows]')

    best = torch.zeros(current.shape, device=device, dtype=proposals[0][1].dtype)
    directions = torch.zeros(current.shape, device=device, dtype=torch.int8)
    for sign, task_gain, _reconstruction_gain, legal in proposals:
        if task_gain.shape != current.shape or legal.shape != current.shape:
            raise ValueError('proposal tensors must match codes')
        if not torch.isfinite(task_gain).all():
            raise ValueError('task gains must be finite')
        valid = legal & (task_gain > 0)
        take = valid & (task_gain > best)
        best = torch.where(take, task_gain, best)
        directions = torch.where(take, sign, directions)

    best_cpu = best.detach().cpu()
    directions_cpu = directions.detach().cpu()
    energy_cpu = energy.detach().cpu()
    edited = codes.detach().cpu().clone()
    selected_by_sign = {-1: [], 1: []}
    matched_action_count = 0
    exact_action_overlap = 0
    relative_errors = []
    reference_counts = torch.zeros((current.shape[0], group_count), dtype=torch.int64)

    for (row, group), reference_actions in sorted(reference_actions_by_group.items()):
        if (isinstance(row, bool) or not isinstance(row, int) or row < 0 or row >= current.shape[0]
                or isinstance(group, bool) or not isinstance(group, int) or group < 0 or group >= group_count):
            raise ValueError('reference action row/group is outside the code matrix')
        if not reference_actions:
            raise ValueError('reference action groups must contain at least one action')
        start = group * group_size
        stop = start + group_size
        targets = []
        seen_reference_columns = set()
        for action in reference_actions:
            if len(action) != 3:
                raise ValueError('reference actions must be (column, direction, response_energy) triples')
            column, sign, target_energy = action
            if (isinstance(column, bool) or not isinstance(column, int)
                    or column < start or column >= stop or sign not in (-1, 1)):
                raise ValueError('reference action coordinate/direction is invalid')
            target_energy = float(target_energy)
            if not math.isfinite(target_energy) or target_energy < 0:
                raise ValueError('reference response energy must be finite and nonnegative')
            if column in seen_reference_columns:
                raise ValueError('reference row/group repeats a code coordinate')
            seen_reference_columns.add(column)
            if best_cpu[row, column] <= 0:
                raise ValueError('reference action is not a positive task-only proposal')
            if int(directions_cpu[row, column]) != sign:
                raise ValueError('reference action direction is not the task-only direction')
            actual_reference_energy = float(energy_cpu[row, column])
            if abs(actual_reference_energy - target_energy) > 1e-6 * max(abs(target_energy), 1.0):
                raise ValueError('reference response energy does not match the supplied action coordinate')
            allowed = torch.nonzero(
                (best_cpu[row, start:stop] > 0)
                & ((energy_cpu[row, start:stop] - target_energy).abs()
                   <= float(relative_tolerance) * max(abs(target_energy), 1e-30)),
                as_tuple=False,
            ).flatten().add(start).tolist()
            if column not in allowed:
                raise ValueError('reference action fell outside its own response-energy matching window')
            targets.append({'column': column, 'direction': sign, 'energy': target_energy, 'allowed': allowed})

        reference_counts[row, group] = len(targets)
        used = {target['column'] for target in targets}
        for target_index in sorted(range(len(targets)), key=lambda i: (len(targets[i]['allowed']), i)):
            target = targets[target_index]
            available = [column for column in target['allowed'] if column not in used or column == target['column']]
            if not available:
                available = [target['column']]
            candidate = min(available, key=lambda column: (-float(best_cpu[row, column]), column))
            previous = target['column']
            if candidate != previous:
                used.remove(previous)
                used.add(candidate)
            target['selected_column'] = candidate

        for target in targets:
            column = target['selected_column']
            sign = int(directions_cpu[row, column])
            edited[row, column] += sign
            selected_by_sign[sign].append((row, column))
            candidate_energy = float(energy_cpu[row, column])
            relative_error = abs(candidate_energy - target['energy']) / max(abs(target['energy']), 1e-30)
            if relative_error > float(relative_tolerance) + 1e-6:
                raise RuntimeError('selected action violates response-energy matching tolerance')
            relative_errors.append(relative_error)
            matched_action_count += 1
            exact_action_overlap += int(column == target['column'] and sign == target['direction'])

    control_delta = edited != codes.detach().cpu()
    control_counts = control_delta.reshape(
        current.shape[0], group_count, group_size
    ).sum(dim=2)
    if not torch.equal(control_counts, reference_counts):
        raise RuntimeError('response-matched control changed the row/group edit histogram')

    task_total = reconstruction_total = 0.0
    for sign, task_gain, reconstruction_gain, _legal in proposals:
        selected = selected_by_sign[sign]
        if not selected:
            continue
        row_indices = torch.tensor([coordinate[0] for coordinate in selected], device=device)
        columns = torch.tensor([coordinate[1] for coordinate in selected], device=device)
        task_total += float(task_gain[row_indices, columns].sum())
        reconstruction_total += float(reconstruction_gain[row_indices, columns].sum())
    scale_grid_cpu = scale_grid.detach().cpu().double()
    scale_energy = (control_counts.double() * scale_grid_cpu.square()).sum()
    return edited.cpu(), {
        'edited_codes': int(control_delta.sum().item()),
        'reference_edited_codes': int(reference_counts.sum().item()),
        'matched_row_groups': len(reference_actions_by_group),
        'row_group_histogram_exact': True,
        'response_energy_per_action_within_tolerance': True,
        'response_energy_match_tolerance': float(relative_tolerance),
        'response_energy_match_max_relative_error': max(relative_errors, default=0.0),
        'response_energy_match_mean_relative_error': (
            sum(relative_errors) / len(relative_errors) if relative_errors else 0.0
        ),
        'exact_reference_action_overlap': exact_action_overlap,
        'scale_implied_squared_displacement': float(scale_energy),
        'task_predicted_gain': task_total,
        'diagonal_reconstruction_predicted_gain': reconstruction_total,
        'rule': 'response_matched_task',
    }
