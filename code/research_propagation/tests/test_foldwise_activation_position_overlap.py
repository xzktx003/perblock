from __future__ import annotations

import itertools
import inspect
import math

import pytest
import torch

import research_propagation.foldwise_activation_position_overlap as fapo
from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.foldwise_activation_position_overlap import (
    ModuleCallRecord,
    select_foldwise_activation_position_overlap,
)


def _root(
    name: str,
    *,
    row: int,
    receiver: int,
    supplier: int,
    linear: tuple[float, float],
    q: tuple[float, float],
    module: str = "m",
) -> CurvatureRootPair:
    return CurvatureRootPair(
        id=f"id-{name}",
        module=module,
        row=row,
        group=0,
        receiver_col=receiver,
        supplier_col=supplier,
        delta=1.0,
        fold_linear=linear,
        fold_quadratic_energy=(0.0, 0.0),
        fold_penalty=(0.0, 0.0),
        fold_majorized=q,
        robust_cost=max(q),
        mean_cost=sum(q) / 2.0,
        stable_pair_id=f"stable-{name}",
    )


def _records_for_vectors(vectors: list[tuple[list[float], list[float]]]) -> tuple[list[CurvatureRootPair], list[ModuleCallRecord]]:
    roots: list[CurvatureRootPair] = []
    positions = len(vectors[0][0])
    inputs = torch.zeros((2, positions, 2 * len(vectors)), dtype=torch.float64)
    grads = torch.zeros((2, positions, len(vectors)), dtype=torch.float64)
    mask = torch.ones((2, positions), dtype=torch.bool)
    for index, (fold0, fold1) in enumerate(vectors):
        assert len(fold0) == positions
        assert len(fold1) == positions
        receiver = 2 * index
        supplier = receiver + 1
        inputs[0, :, receiver] = torch.tensor(fold0, dtype=torch.float64)
        inputs[1, :, receiver] = torch.tensor(fold1, dtype=torch.float64)
        grads[:, :, index] = 1.0
        roots.append(
            _root(
                chr(ord("a") + index),
                row=index,
                receiver=receiver,
                supplier=supplier,
                linear=(float(sum(fold0)), float(sum(fold1))),
                q=(-10.0 + index, -10.0 + index),
            )
        )
    return roots, [ModuleCallRecord("m", inputs, grads, mask)]


def _run(
    vectors: list[tuple[list[float], list[float]]],
    *,
    budget: int,
    q_values: list[tuple[float, float]] | None = None,
):
    roots, calls = _records_for_vectors(vectors)
    if q_values is not None:
        roots = [
            _root(
                root.stable_pair_id.removeprefix("stable-"),
                row=root.row,
                receiver=root.receiver_col,
                supplier=root.supplier_col,
                linear=root.fold_linear,
                q=q_values[index] if q_values is not None else root.fold_majorized,
            )
            for index, root in enumerate(roots)
        ]
    return select_foldwise_activation_position_overlap(roots=roots, calls=calls, budget=budget)


def test_signature_matches_autograd_directional_derivative_and_central_finite_difference() -> None:
    x = torch.tensor(
        [
            [[1.25, 0.0], [-0.25, 0.0], [0.5, 0.0]],
            [[0.0, 0.0], [2.0, 0.0], [-0.5, 0.0]],
        ],
        dtype=torch.float64,
    )
    coeff = torch.tensor(
        [
            [[1.0], [1.0], [1.0]],
            [[1.0], [1.0], [1.0]],
        ],
        dtype=torch.float64,
    )
    weight = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)

    def loss_for(raw_weight: torch.Tensor) -> torch.Tensor:
        y = torch.einsum("fti,oi->fto", x, raw_weight)
        return (y * coeff).sum()

    loss = loss_for(weight)
    (grad_w,) = torch.autograd.grad(loss, weight)
    direction = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    autograd_directional = float((grad_w * direction).sum().item())
    eps = 1e-6
    finite_difference = float(((loss_for(weight + eps * direction) - loss_for(weight - eps * direction)) / (2.0 * eps)).item())

    root = _root(
        "a",
        row=0,
        receiver=0,
        supplier=1,
        linear=(float((coeff[0, :, 0] * (x[0, :, 0] - x[0, :, 1])).sum().item()), float((coeff[1, :, 0] * (x[1, :, 0] - x[1, :, 1])).sum().item())),
        q=(-1.0, -1.0),
    )
    calls = [ModuleCallRecord("m", x, coeff, torch.ones((2, 3), dtype=torch.bool))]
    result = select_foldwise_activation_position_overlap(roots=[root], calls=calls, budget=1)
    assert result.common_scale == pytest.approx(2.0)
    assert sum(root.fold_linear) == pytest.approx(autograd_directional)
    assert finite_difference == pytest.approx(autograd_directional, abs=1e-8)


def test_causal_future_dependence_position_contribution_is_not_same_token_loss() -> None:
    x = torch.tensor([[[2.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]]], dtype=torch.float64)
    weight = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)
    y = torch.einsum("fti,oi->fto", x, weight)
    y.retain_grad()
    mixed = torch.zeros_like(y)
    mixed[:, 1, 0] = 3.0 * y[:, 0, 0]
    future_only_loss = mixed[:, 1, 0].sum()
    future_only_loss.backward()
    assert y.grad is not None
    output_grads = y.grad.detach()
    same_position_loss = y[:, 0, 0].detach() * 0.0
    assert float(same_position_loss.sum().item()) == 0.0

    root = _root(
        "a",
        row=0,
        receiver=0,
        supplier=1,
        linear=(
            float((output_grads[0, :, 0] * (x[0, :, 0] - x[0, :, 1])).sum().item()),
            float((output_grads[1, :, 0] * (x[1, :, 0] - x[1, :, 1])).sum().item()),
        ),
        q=(-1.0, -1.0),
    )
    calls = [ModuleCallRecord("m", x, output_grads, torch.ones((2, 2), dtype=torch.bool))]
    result = select_foldwise_activation_position_overlap(roots=[root], calls=calls, budget=1)
    assert root.fold_linear == pytest.approx((6.0, 3.0))
    assert output_grads[0, 0, 0].item() != 0.0
    assert output_grads[0, 1, 0].item() == 0.0
    assert result.receipt["local_first_order_position_proxy_only"] is True


def test_shared_module_multiple_calls_sum_before_relu_positive_negative_cancel() -> None:
    root = _root("a", row=0, receiver=0, supplier=1, linear=(0.0, 0.0), q=(-1.0, -1.0))
    mask = torch.ones((2, 2), dtype=torch.bool)
    inputs_pos = torch.zeros((2, 2, 2), dtype=torch.float64)
    inputs_neg = torch.zeros((2, 2, 2), dtype=torch.float64)
    grads = torch.ones((2, 2, 1), dtype=torch.float64)
    inputs_pos[:, :, 0] = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    inputs_neg[:, :, 0] = -inputs_pos[:, :, 0]
    result = select_foldwise_activation_position_overlap(
        roots=[root],
        calls=[
            ModuleCallRecord("m", inputs_pos, grads, mask),
            ModuleCallRecord("m", inputs_neg, grads, mask),
        ],
        budget=1,
    )
    assert result.common_scale == 0.0
    assert result.swaps == ()


def test_misaligned_calls_hard_fail_and_sum_mismatch_hard_fail() -> None:
    roots, calls = _records_for_vectors([([1.0, 2.0], [1.0, 2.0])])
    bad_mask = torch.tensor([[True, False], [True, True]])
    with pytest.raises(ValueError, match="not alignable"):
        select_foldwise_activation_position_overlap(
            roots=roots,
            calls=[calls[0], ModuleCallRecord("m", calls[0].inputs, calls[0].output_grads, bad_mask)],
            budget=1,
        )

    bad_root = _root("a", row=0, receiver=0, supplier=1, linear=(99.0, 3.0), q=(-1.0, -1.0))
    with pytest.raises(ValueError, match="fold_linear mismatch"):
        select_foldwise_activation_position_overlap(roots=[bad_root], calls=calls, budget=1)


def test_zero_scale_returns_s0_without_swap() -> None:
    result = _run([([-1.0, -2.0], [-3.0, -4.0]), ([-2.0, -1.0], [-4.0, -3.0])], budget=1)
    assert result.common_scale == 0.0
    assert result.selected == result.s0
    assert result.receipt["stopped_reason"] == "zero_positive_signature_scale"


def test_identical_orthogonal_and_magnitude_scaled_signatures_bounds() -> None:
    identical = _run([([1.0, 0.0], [1.0, 0.0]), ([2.0, 0.0], [2.0, 0.0])], budget=2)
    assert identical.s0_overlap == pytest.approx((1.0, 1.0))
    assert 0.0 <= identical.s0_overlap[0] <= 2.0

    orthogonal = _run([([1.0, 0.0], [1.0, 0.0]), ([0.0, 2.0], [0.0, 2.0])], budget=2)
    assert orthogonal.s0_overlap == pytest.approx((0.0, 0.0))

    scaled = _run([([1.0, 0.0], [0.0, 0.0]), ([0.25, 0.0], [0.0, 0.0])], budget=2)
    assert scaled.s0_overlap[0] == pytest.approx(0.5)


def test_q_two_fold_constraint_blocks_overlap_improving_conflict() -> None:
    vectors = [
        ([1.0, 0.0], [0.0, 1.0]),
        ([1.0, 0.0], [0.0, 1.0]),
        ([0.0, 1.0], [1.0, 0.0]),
    ]
    q_values = [(-2.0, -2.0), (-2.0, -2.0), (-6.0, -0.1)]
    result = _run(vectors, budget=2, q_values=q_values)
    assert [root.stable_pair_id for root in result.selected] == ["stable-a", "stable-b"]
    assert result.swaps == ()


def test_stable_tie_finite_termination_and_repeat_determinism() -> None:
    vectors = [
        ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
    ]
    q_values = [(-2.0, -2.0), (-2.0, -2.0), (-1.0, -1.0), (-1.0, -1.0)]
    first = _run(vectors, budget=2, q_values=q_values)
    second = _run(vectors, budget=2, q_values=q_values)
    assert [swap.to_dict() for swap in first.swaps] == [swap.to_dict() for swap in second.swaps]
    assert [root.stable_pair_id for root in first.selected] == [root.stable_pair_id for root in second.selected]
    assert all(swap.objective_after < swap.objective_before for swap in first.swaps)


def test_multistep_swaps_receipts_use_canonical_recomputed_state() -> None:
    edges = {
        (0, 1): 0.90,
        (0, 2): 0.60,
        (1, 2): 0.40,
        (0, 3): 0.70,
        (1, 3): 0.80,
        (2, 3): 0.00,
    }
    dims = list(edges)
    vectors: list[tuple[list[float], list[float]]] = []
    for node in range(4):
        vec = []
        for edge in dims:
            weight = edges[edge]
            vec.append(math.sqrt(weight) if node in edge and weight > 0.0 else 0.0)
        vectors.append((vec, vec.copy()))
    q_values = [(-2.0, -2.0)] * 4
    result = _run(vectors, budget=2, q_values=q_values)
    assert len(result.swaps) == 2
    assert result.receipt["canonical_recompute_each_step"] is True

    roots, _calls = _records_for_vectors(vectors)
    stable_to_index = {root.stable_pair_id: index for index, root in enumerate(roots)}
    positive = [torch.tensor(fold0, dtype=torch.float64) for fold0, _fold1 in vectors]
    scale = max(float(torch.linalg.vector_norm(vec).item()) for vec in positive)

    def recompute(ids: set[str]) -> tuple[tuple[float, float], tuple[float, float], tuple[int, int, tuple[str, ...]]]:
        q = (
            sum(q_values[stable_to_index[stable_id]][0] for stable_id in ids),
            sum(q_values[stable_to_index[stable_id]][1] for stable_id in ids),
        )
        hs = [positive[stable_to_index[stable_id]] / scale for stable_id in sorted(ids)]
        sum_h = torch.stack(hs).sum(dim=0)
        norm_sum = sum(float(torch.dot(h, h).item()) for h in hs)
        overlap_value = float(torch.dot(sum_h, sum_h).item()) - norm_sum
        overlap = (overlap_value, overlap_value)
        key = (
            math.floor(max(overlap) / 1e-12 + 0.5),
            math.floor(sum(overlap) / 1e-12 + 0.5),
            tuple(sorted(ids)),
        )
        return q, overlap, key

    current_ids = set(result.receipt["s0_stable_pair_ids"])
    for swap in result.swaps:
        current_ids.remove(swap.out_stable_pair_id)
        current_ids.add(swap.in_stable_pair_id)
        q, overlap, key = recompute(current_ids)
        assert swap.q_after == pytest.approx(q)
        assert swap.overlap_after == pytest.approx(overlap)
        assert swap.objective_after == key


def test_source_uses_seen_sets_and_no_swap_count_heuristic() -> None:
    source = inspect.getsource(fapo.select_foldwise_activation_position_overlap)
    assert "seen_sets: set[frozenset[str]]" in source
    assert "max_swaps" not in source
    assert "_canonical_state(" in source


def test_one_swap_local_not_global_counterexample_is_preserved() -> None:
    # Strict V4-root construction: S0={a,b,c} is selected by robust key.
    # d/e/f together are Q-feasible and overlap-better, but every single swap
    # violates at least one fold constraint, so one-swap correctly stops.
    names = list("abcdef")
    edges: dict[tuple[int, int], float] = {}
    for i, j in itertools.combinations(range(3), 2):
        edges[(i, j)] = 0.10
    for i in range(3):
        for j in range(3, 6):
            edges[(i, j)] = 0.0
    for i, j in itertools.combinations(range(3, 6), 2):
        edges[(i, j)] = 0.0
    dims = list(edges)
    vectors: list[tuple[list[float], list[float]]] = []
    for node in range(6):
        vec = []
        for edge in dims:
            weight = edges[edge]
            vec.append(math.sqrt(weight) if node in edge and weight > 0.0 else 0.0)
        vectors.append((vec, vec.copy()))
    q_values = [(-2.0, -2.0), (-2.0, -2.0), (-2.0, -2.0), (-6.0, -0.1), (-0.1, -6.0), (-0.1, -0.1)]
    result = _run(vectors, budget=3, q_values=q_values)
    assert [root.stable_pair_id for root in result.selected] == [f"stable-{name}" for name in names[:3]]
    assert result.swaps == ()

    assert sum(q[0] for q in q_values[3:6]) <= result.s0_q[0]
    assert sum(q[1] for q in q_values[3:6]) <= result.s0_q[1]
    assert result.s0_overlap[0] > 0.0


def test_nan_inf_root_bounds_duplicates_and_s0_feasible() -> None:
    roots, calls = _records_for_vectors([([1.0], [1.0]), ([0.0], [0.0])])
    result = select_foldwise_activation_position_overlap(roots=roots, calls=calls, budget=1)
    assert result.selected_q[0] <= result.s0_q[0] + 1e-10
    assert result.selected_q[1] <= result.s0_q[1] + 1e-10

    bad_inputs = calls[0].inputs.clone()
    bad_inputs[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        select_foldwise_activation_position_overlap(
            roots=roots,
            calls=[ModuleCallRecord("m", bad_inputs, calls[0].output_grads, calls[0].valid_position_mask)],
            budget=1,
        )

    duplicate = roots[0]
    with pytest.raises(ValueError, match="duplicate stable_pair_id"):
        select_foldwise_activation_position_overlap(roots=[roots[0], duplicate], calls=calls, budget=1)

    out_of_bounds = _root("z", row=99, receiver=0, supplier=1, linear=(0.0, 0.0), q=(-1.0, -1.0))
    with pytest.raises(ValueError, match="row out of bounds"):
        select_foldwise_activation_position_overlap(roots=[out_of_bounds], calls=calls, budget=1)


def test_invalid_call_records_and_root_invariants_hard_fail() -> None:
    roots, calls = _records_for_vectors([([1.0], [1.0])])
    call = calls[0]

    with pytest.raises(ValueError, match="at least one position"):
        select_foldwise_activation_position_overlap(
            roots=roots,
            calls=[
                ModuleCallRecord(
                    "m",
                    torch.zeros((2, 0, 2), dtype=torch.float64),
                    torch.zeros((2, 0, 1), dtype=torch.float64),
                    torch.zeros((2, 0), dtype=torch.bool),
                )
            ],
            budget=1,
        )

    with pytest.raises(ValueError, match="floating dtypes"):
        select_foldwise_activation_position_overlap(
            roots=roots,
            calls=[ModuleCallRecord("m", call.inputs.to(dtype=torch.long), call.output_grads, call.valid_position_mask)],
            budget=1,
        )

    bad_mask = torch.tensor([[False], [True]])
    with pytest.raises(ValueError, match="each fold"):
        select_foldwise_activation_position_overlap(
            roots=roots,
            calls=[ModuleCallRecord("m", call.inputs, call.output_grads, bad_mask)],
            budget=1,
        )

    non_strict = _root("a", row=0, receiver=0, supplier=1, linear=(1.0, 1.0), q=(-1.0, 0.0))
    with pytest.raises(ValueError, match="strictly negative"):
        select_foldwise_activation_position_overlap(roots=[non_strict], calls=calls, budget=1)

    bad_robust = CurvatureRootPair(
        id=roots[0].id,
        module=roots[0].module,
        row=roots[0].row,
        group=roots[0].group,
        receiver_col=roots[0].receiver_col,
        supplier_col=roots[0].supplier_col,
        delta=roots[0].delta,
        fold_linear=roots[0].fold_linear,
        fold_quadratic_energy=roots[0].fold_quadratic_energy,
        fold_penalty=roots[0].fold_penalty,
        fold_majorized=(-2.0, -3.0),
        robust_cost=-9.0,
        mean_cost=-2.5,
        stable_pair_id=roots[0].stable_pair_id,
    )
    with pytest.raises(ValueError, match="robust_cost"):
        select_foldwise_activation_position_overlap(roots=[bad_robust], calls=calls, budget=1)
