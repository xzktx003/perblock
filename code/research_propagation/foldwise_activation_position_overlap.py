"""Foldwise activation-position overlap exchange for CIRO roots.

This module implements the pure CPU, toy-proof core of the CIRO-V6/FAPO
selector.  It is a deterministic set exchange over already-discovered
Grid-Young roots.  The activation-position signatures are first-order
coordinate contributions indexed by the perturbed activation position; they are
not per-token harm estimates and they are not a Transformer loss certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence, TypeAlias

import torch

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair


PROTOCOL = "foldwise_activation_position_overlap_v1"
FOLDS = 2
DEFAULT_TAU_I = 1e-12
DEFAULT_Q_TOL = 1e-10
LINEAR_GATE_ATOL = 1e-5
LINEAR_GATE_RTOL = 1e-5
NEGATIVE_OVERLAP_TOL = 1e-10
ROOT_INVARIANT_TOL = 1e-9

ObjectiveKey: TypeAlias = tuple[int, int, tuple[str, ...]]
FoldSums: TypeAlias = tuple[torch.Tensor, torch.Tensor]
FoldFloats: TypeAlias = tuple[float, float]
BestSwap: TypeAlias = tuple[ObjectiveKey, str, str, FoldFloats, FoldSums, FoldFloats, FoldFloats]
CanonicalState: TypeAlias = tuple[FoldFloats, FoldSums, FoldFloats, FoldFloats, ObjectiveKey]


@dataclass(frozen=True)
class ModuleCallRecord:
    """Baseline activation and gradient record for one physical module call.

    ``inputs`` has shape ``[2, T, in_features]`` and ``output_grads`` has shape
    ``[2, T, out_features]``.  Multiple records for the same ``module_name``
    are allowed only when their fold/position axes, feature dimensions and valid
    masks are exactly alignable.
    """

    module_name: str
    inputs: torch.Tensor
    output_grads: torch.Tensor
    valid_position_mask: torch.Tensor


@dataclass(frozen=True)
class FAPOSwapRecord:
    step: int
    out_id: str
    in_id: str
    out_stable_pair_id: str
    in_stable_pair_id: str
    q_before: tuple[float, float]
    q_after: tuple[float, float]
    overlap_before: tuple[float, float]
    overlap_after: tuple[float, float]
    objective_before: tuple[int, int, tuple[str, ...]]
    objective_after: tuple[int, int, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "out_id": self.out_id,
            "in_id": self.in_id,
            "out_stable_pair_id": self.out_stable_pair_id,
            "in_stable_pair_id": self.in_stable_pair_id,
            "q_before": list(self.q_before),
            "q_after": list(self.q_after),
            "overlap_before": list(self.overlap_before),
            "overlap_after": list(self.overlap_after),
            "objective_before": [self.objective_before[0], self.objective_before[1], list(self.objective_before[2])],
            "objective_after": [self.objective_after[0], self.objective_after[1], list(self.objective_after[2])],
        }


@dataclass(frozen=True)
class FAPOSelectionResult:
    selected: tuple[CurvatureRootPair, ...]
    s0: tuple[CurvatureRootPair, ...]
    swaps: tuple[FAPOSwapRecord, ...]
    common_scale: float
    s0_q: tuple[float, float]
    selected_q: tuple[float, float]
    s0_overlap: tuple[float, float]
    selected_overlap: tuple[float, float]
    receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [root.to_dict() for root in self.selected],
            "s0": [root.to_dict() for root in self.s0],
            "swaps": [swap.to_dict() for swap in self.swaps],
            "common_scale": self.common_scale,
            "s0_q": list(self.s0_q),
            "selected_q": list(self.selected_q),
            "s0_overlap": list(self.s0_overlap),
            "selected_overlap": list(self.selected_overlap),
            "receipt": self.receipt,
        }


def select_foldwise_activation_position_overlap(
    *,
    roots: Sequence[CurvatureRootPair],
    calls: Sequence[ModuleCallRecord],
    budget: int,
    epsilon: tuple[float, float] = (0.0, 0.0),
    tau_i: float = DEFAULT_TAU_I,
    q_tol: float = DEFAULT_Q_TOL,
) -> FAPOSelectionResult:
    """Select a budgeted root set by deterministic one-swap FAPO exchange.

    The starting set ``S0`` is the top-``budget`` roots by the existing global
    key ``(robust_cost, mean_cost, stable_pair_id)``.  Swaps are accepted only
    if both foldwise sums of ``fold_majorized`` stay within ``S0 + epsilon`` and
    the quantized overlap objective strictly decreases.
    """

    _validate_scalar_controls(budget=budget, epsilon=epsilon, tau_i=tau_i, q_tol=q_tol)
    root_list = list(roots)
    call_groups = _validate_records_and_roots(root_list, calls)
    if len(root_list) < budget:
        raise ValueError("root pool size must be at least budget")

    s0 = tuple(sorted(root_list, key=_global_root_key)[:budget])
    _validate_row_unique(s0, what="S0")
    q_base = _q_sums(s0)
    signatures = _build_positive_signatures(root_list, call_groups)
    common_scale = _common_positive_scale(signatures)

    if common_scale == 0.0:
        zero_overlap = (0.0, 0.0)
        receipt = _receipt(
            budget=budget,
            common_scale=0.0,
            s0=s0,
            selected=s0,
            q_base=q_base,
            q_selected=q_base,
            s0_overlap=zero_overlap,
            selected_overlap=zero_overlap,
            swaps=(),
            epsilon=epsilon,
            tau_i=tau_i,
            q_tol=q_tol,
            stopped_reason="zero_positive_signature_scale",
        )
        return FAPOSelectionResult(
            selected=s0,
            s0=s0,
            swaps=(),
            common_scale=0.0,
            s0_q=q_base,
            selected_q=q_base,
            s0_overlap=zero_overlap,
            selected_overlap=zero_overlap,
            receipt=receipt,
        )

    normalized: dict[str, FoldSums] = {
        root.stable_pair_id: (folds[0] / common_scale, folds[1] / common_scale)
        for root, folds in signatures.items()
    }
    norm_sq: dict[str, FoldFloats] = {
        stable_id: (float(torch.dot(folds[0], folds[0]).item()), float(torch.dot(folds[1], folds[1]).item()))
        for stable_id, folds in normalized.items()
    }
    selected_ids = frozenset(root.stable_pair_id for root in s0)
    all_by_id = {root.stable_pair_id: root for root in root_list}
    s0_sums = _sum_h(selected_ids, normalized)
    s0_norms = _sum_norms(selected_ids, norm_sq)
    s0_overlap = _overlap_from_sums(s0_sums, s0_norms, budget)

    current_ids = selected_ids
    current_q, current_sums, current_norms, current_overlap, current_key = _canonical_state(
        current_ids,
        all_by_id=all_by_id,
        normalized=normalized,
        norm_sq=norm_sq,
        budget=budget,
        tau_i=tau_i,
    )
    if current_q != q_base or current_overlap != s0_overlap:
        raise RuntimeError("internal error: initial FAPO canonical state mismatch")
    seen_sets: set[frozenset[str]] = {current_ids}
    swaps: list[FAPOSwapRecord] = []

    step = 0
    while True:
        best: BestSwap | None = None
        for out_id in sorted(current_ids):
            out_root = all_by_id[out_id]
            for in_id in sorted(set(all_by_id) - set(current_ids)):
                in_root = all_by_id[in_id]
                trial_q = (
                    current_q[0] - float(out_root.fold_majorized[0]) + float(in_root.fold_majorized[0]),
                    current_q[1] - float(out_root.fold_majorized[1]) + float(in_root.fold_majorized[1]),
                )
                if not _q_feasible(trial_q, q_base, epsilon, q_tol):
                    continue
                trial_sums = (
                    current_sums[0] - normalized[out_id][0] + normalized[in_id][0],
                    current_sums[1] - normalized[out_id][1] + normalized[in_id][1],
                )
                trial_norms = (
                    current_norms[0] - norm_sq[out_id][0] + norm_sq[in_id][0],
                    current_norms[1] - norm_sq[out_id][1] + norm_sq[in_id][1],
                )
                trial_ids = frozenset((current_ids - {out_id}) | {in_id})
                trial_overlap = _overlap_from_sums(trial_sums, trial_norms, budget)
                trial_key = _objective_key(trial_overlap, trial_ids, tau_i)
                if trial_key >= current_key:
                    continue
                if best is None or trial_key < best[0]:
                    best = (trial_key, out_id, in_id, trial_q, trial_sums, trial_norms, trial_overlap)

        if best is None:
            break

        _trial_key, out_id, in_id, _trial_q, _trial_sums, _trial_norms, _trial_overlap = best
        next_ids = frozenset((current_ids - {out_id}) | {in_id})
        if next_ids in seen_sets:
            raise RuntimeError("internal error: FAPO exchange repeated a previous selected set")
        next_q, next_sums, next_norms, next_overlap, next_key = _canonical_state(
            next_ids,
            all_by_id=all_by_id,
            normalized=normalized,
            norm_sq=norm_sq,
            budget=budget,
            tau_i=tau_i,
        )
        if next_key >= current_key:
            raise RuntimeError("internal error: accepted FAPO swap did not strictly decrease canonical objective")
        if not _q_feasible(next_q, q_base, epsilon, q_tol):
            raise RuntimeError("internal error: accepted FAPO swap violates canonical Q constraints")
        seen_sets.add(next_ids)
        step += 1
        out_root = all_by_id[out_id]
        in_root = all_by_id[in_id]
        swaps.append(
            FAPOSwapRecord(
                step=step,
                out_id=out_root.id,
                in_id=in_root.id,
                out_stable_pair_id=out_id,
                in_stable_pair_id=in_id,
                q_before=current_q,
                q_after=next_q,
                overlap_before=current_overlap,
                overlap_after=next_overlap,
                objective_before=current_key,
                objective_after=next_key,
            )
        )
        current_ids = next_ids
        current_q = next_q
        current_sums = next_sums
        current_norms = next_norms
        current_overlap = next_overlap
        current_key = next_key

    selected = tuple(sorted((all_by_id[root_id] for root_id in current_ids), key=_global_root_key))
    receipt = _receipt(
        budget=budget,
        common_scale=common_scale,
        s0=s0,
        selected=selected,
        q_base=q_base,
        q_selected=current_q,
        s0_overlap=s0_overlap,
        selected_overlap=current_overlap,
        swaps=tuple(swaps),
        epsilon=epsilon,
        tau_i=tau_i,
        q_tol=q_tol,
        stopped_reason="one_swap_local_optimum",
    )
    return FAPOSelectionResult(
        selected=selected,
        s0=s0,
        swaps=tuple(swaps),
        common_scale=common_scale,
        s0_q=q_base,
        selected_q=current_q,
        s0_overlap=s0_overlap,
        selected_overlap=current_overlap,
        receipt=receipt,
    )


def _validate_scalar_controls(
    *,
    budget: int,
    epsilon: tuple[float, float],
    tau_i: float,
    q_tol: float,
) -> None:
    if int(budget) != budget or int(budget) <= 0:
        raise ValueError("budget must be a positive integer")
    if len(epsilon) != FOLDS:
        raise ValueError("epsilon must have exactly two folds")
    if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in epsilon):
        raise ValueError("epsilon values must be finite nonnegative")
    if not math.isfinite(float(tau_i)) or float(tau_i) <= 0.0:
        raise ValueError("tau_i must be finite positive")
    if not math.isfinite(float(q_tol)) or float(q_tol) < 0.0:
        raise ValueError("q_tol must be finite nonnegative")


def _validate_records_and_roots(
    roots: Sequence[CurvatureRootPair],
    calls: Sequence[ModuleCallRecord],
) -> dict[str, tuple[ModuleCallRecord, ...]]:
    if not roots:
        raise ValueError("root pool must be nonempty")
    stable_ids: set[str] = set()
    ids: set[str] = set()
    by_module: dict[str, list[ModuleCallRecord]] = {}
    for record in calls:
        _validate_call_record(record)
        by_module.setdefault(record.module_name, []).append(record)
    for module, records in by_module.items():
        _validate_module_records_aligned(module, records)
    for root in roots:
        _validate_root_fields(root)
        if root.stable_pair_id in stable_ids:
            raise ValueError(f"duplicate stable_pair_id: {root.stable_pair_id}")
        stable_ids.add(root.stable_pair_id)
        if root.id in ids:
            raise ValueError(f"duplicate root id: {root.id}")
        ids.add(root.id)
        root_records = by_module.get(root.module)
        if root_records is None:
            raise ValueError(f"root module has no call record: {root.module}")
        sample = root_records[0]
        if not 0 <= int(root.receiver_col) < sample.inputs.shape[-1]:
            raise ValueError(f"receiver_col out of bounds for root {root.stable_pair_id}")
        if not 0 <= int(root.supplier_col) < sample.inputs.shape[-1]:
            raise ValueError(f"supplier_col out of bounds for root {root.stable_pair_id}")
        if not 0 <= int(root.row) < sample.output_grads.shape[-1]:
            raise ValueError(f"row out of bounds for root {root.stable_pair_id}")
    _validate_row_unique(roots, what="root pool")
    return {module: tuple(records) for module, records in by_module.items()}


def _validate_call_record(record: ModuleCallRecord) -> None:
    if not record.module_name:
        raise ValueError("module_name must be nonempty")
    if record.inputs.ndim != 3 or record.output_grads.ndim != 3:
        raise ValueError("inputs and output_grads must have shape [2, T, features]")
    if record.inputs.shape[0] != FOLDS or record.output_grads.shape[0] != FOLDS:
        raise ValueError("inputs and output_grads must have exactly two folds")
    if record.inputs.shape[1] <= 0:
        raise ValueError("call records must contain at least one position")
    if record.inputs.shape[1] != record.output_grads.shape[1]:
        raise ValueError("inputs and output_grads must share the position dimension")
    if record.valid_position_mask.shape != record.inputs.shape[:2]:
        raise ValueError("valid_position_mask must have shape [2, T]")
    if record.inputs.shape[-1] <= 0 or record.output_grads.shape[-1] <= 0:
        raise ValueError("feature dimensions must be positive")
    if (
        record.inputs.device.type != "cpu"
        or record.output_grads.device.type != "cpu"
        or record.valid_position_mask.device.type != "cpu"
    ):
        raise ValueError("ModuleCallRecord tensors must be CPU tensors")
    if not record.inputs.dtype.is_floating_point or not record.output_grads.dtype.is_floating_point:
        raise ValueError("inputs and output_grads must use floating dtypes")
    if record.inputs.device != record.output_grads.device or record.inputs.device != record.valid_position_mask.device:
        raise ValueError("inputs, output_grads and valid_position_mask must share one device")
    if not torch.isfinite(record.inputs).all().item():
        raise ValueError("inputs must be finite")
    if not torch.isfinite(record.output_grads).all().item():
        raise ValueError("output_grads must be finite")
    if record.valid_position_mask.dtype != torch.bool:
        raise ValueError("valid_position_mask must be bool")
    if not record.valid_position_mask.any(dim=1).all().item():
        raise ValueError("each fold must have at least one valid position")


def _validate_module_records_aligned(module: str, records: Sequence[ModuleCallRecord]) -> None:
    first = records[0]
    shape_key = (tuple(first.inputs.shape), tuple(first.output_grads.shape), tuple(first.valid_position_mask.shape))
    for record in records[1:]:
        next_key = (tuple(record.inputs.shape), tuple(record.output_grads.shape), tuple(record.valid_position_mask.shape))
        if next_key != shape_key or not torch.equal(record.valid_position_mask, first.valid_position_mask):
            raise ValueError(f"module call records are not alignable for {module}")


def _validate_root_fields(root: CurvatureRootPair) -> None:
    int_fields = {
        "row": root.row,
        "group": root.group,
        "receiver_col": root.receiver_col,
        "supplier_col": root.supplier_col,
    }
    for name, value in int_fields.items():
        if int(value) != value or int(value) < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if int(root.receiver_col) == int(root.supplier_col):
        raise ValueError("receiver_col and supplier_col must differ")
    if not root.module or not root.id or not root.stable_pair_id:
        raise ValueError("root module/id/stable_pair_id must be nonempty")
    scalars = [root.delta, root.robust_cost, root.mean_cost]
    pairs = [root.fold_linear, root.fold_quadratic_energy, root.fold_penalty, root.fold_majorized]
    if any(len(pair) != FOLDS for pair in pairs):
        raise ValueError("root fold fields must have exactly two entries")
    for pair in pairs:
        scalars.extend(pair)
    if any(not math.isfinite(float(value)) for value in scalars):
        raise ValueError("root scalar fields must be finite")
    major0 = float(root.fold_majorized[0])
    major1 = float(root.fold_majorized[1])
    if not (major0 < 0.0 and major1 < 0.0):
        raise ValueError("root fold_majorized values must both be strictly negative")
    expected_robust = max(major0, major1)
    expected_mean = (major0 + major1) / 2.0
    if abs(float(root.robust_cost) - expected_robust) > ROOT_INVARIANT_TOL:
        raise ValueError("root robust_cost must equal max(fold_majorized)")
    if abs(float(root.mean_cost) - expected_mean) > ROOT_INVARIANT_TOL:
        raise ValueError("root mean_cost must equal average(fold_majorized)")


def _validate_row_unique(roots: Sequence[CurvatureRootPair], *, what: str) -> None:
    rows: set[tuple[str, int]] = set()
    for root in roots:
        key = (root.module, int(root.row))
        if key in rows:
            raise ValueError(f"{what} must have at most one root per module row")
        rows.add(key)


def _build_positive_signatures(
    roots: Sequence[CurvatureRootPair],
    call_groups: Mapping[str, Sequence[ModuleCallRecord]],
) -> dict[CurvatureRootPair, tuple[torch.Tensor, torch.Tensor]]:
    signatures: dict[CurvatureRootPair, tuple[torch.Tensor, torch.Tensor]] = {}
    for root in roots:
        records = call_groups[root.module]
        sample = records[0]
        u = torch.zeros((FOLDS, sample.inputs.shape[1]), dtype=torch.float64)
        for record in records:
            inputs = record.inputs.detach().to(dtype=torch.float64, device="cpu")
            grads = record.output_grads.detach().to(dtype=torch.float64, device="cpu")
            mask = record.valid_position_mask.detach().to(device="cpu")
            contribution = (
                grads[:, :, int(root.row)]
                * float(root.delta)
                * (inputs[:, :, int(root.receiver_col)] - inputs[:, :, int(root.supplier_col)])
            )
            u += contribution.masked_fill(~mask, 0.0)
        if not torch.isfinite(u).all().item():
            raise ValueError(f"nonfinite signature for root {root.stable_pair_id}")
        for fold in range(FOLDS):
            linear = float(root.fold_linear[fold])
            actual = float(u[fold].sum().item())
            tolerance = LINEAR_GATE_ATOL + LINEAR_GATE_RTOL * abs(linear)
            if abs(actual - linear) > tolerance:
                raise ValueError(
                    f"fold_linear mismatch for root {root.stable_pair_id} fold {fold}: "
                    f"signature sum {actual} vs root linear {linear}"
                )
        signatures[root] = (torch.relu(u[0]), torch.relu(u[1]))
    return signatures


def _common_positive_scale(signatures: Mapping[CurvatureRootPair, tuple[torch.Tensor, torch.Tensor]]) -> float:
    scale = 0.0
    for folds in signatures.values():
        for fold in folds:
            norm = float(torch.linalg.vector_norm(fold).item())
            if not math.isfinite(norm):
                raise ValueError("signature norm must be finite")
            scale = max(scale, norm)
    return scale


def _sum_h(
    stable_ids: frozenset[str],
    normalized: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    first = normalized[next(iter(normalized))]
    sums = (torch.zeros_like(first[0]), torch.zeros_like(first[1]))
    for stable_id in sorted(stable_ids):
        sums = (sums[0] + normalized[stable_id][0], sums[1] + normalized[stable_id][1])
    return sums


def _sum_norms(
    stable_ids: frozenset[str],
    norm_sq: Mapping[str, tuple[float, float]],
) -> tuple[float, float]:
    return (
        sum(norm_sq[stable_id][0] for stable_id in sorted(stable_ids)),
        sum(norm_sq[stable_id][1] for stable_id in sorted(stable_ids)),
    )


def _canonical_state(
    stable_ids: frozenset[str],
    *,
    all_by_id: Mapping[str, CurvatureRootPair],
    normalized: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    norm_sq: Mapping[str, tuple[float, float]],
    budget: int,
    tau_i: float,
) -> CanonicalState:
    roots = tuple(all_by_id[stable_id] for stable_id in sorted(stable_ids))
    q = _q_sums(roots)
    sums = _sum_h(stable_ids, normalized)
    norms = _sum_norms(stable_ids, norm_sq)
    overlap = _overlap_from_sums(sums, norms, budget)
    key = _objective_key(overlap, stable_ids, tau_i)
    return q, sums, norms, overlap, key


def _overlap_from_sums(
    sums: tuple[torch.Tensor, torch.Tensor],
    norm_sums: tuple[float, float],
    budget: int,
) -> tuple[float, float]:
    values: list[float] = []
    upper = float(budget * (budget - 1))
    for fold in range(FOLDS):
        raw = float(torch.dot(sums[fold], sums[fold]).item()) - float(norm_sums[fold])
        if not math.isfinite(raw):
            raise ValueError("overlap must be finite")
        if raw < 0.0:
            if raw >= -NEGATIVE_OVERLAP_TOL:
                raw = 0.0
            else:
                raise ValueError(f"overlap became negative: {raw}")
        if raw > upper + 1e-8:
            raise ValueError(f"overlap exceeds theoretical bound: {raw} > {upper}")
        values.append(raw)
    return (values[0], values[1])


def _objective_key(
    overlap: tuple[float, float],
    stable_ids: frozenset[str],
    tau_i: float,
) -> ObjectiveKey:
    max_i = max(overlap)
    sum_i = overlap[0] + overlap[1]
    return (
        math.floor(max_i / tau_i + 0.5),
        math.floor(sum_i / tau_i + 0.5),
        tuple(sorted(stable_ids)),
    )


def _q_sums(roots: Sequence[CurvatureRootPair]) -> tuple[float, float]:
    q = (
        sum(float(root.fold_majorized[0]) for root in roots),
        sum(float(root.fold_majorized[1]) for root in roots),
    )
    if not all(math.isfinite(value) for value in q):
        raise ValueError("Q sums must be finite")
    return q


def _q_feasible(
    q: tuple[float, float],
    base: tuple[float, float],
    epsilon: tuple[float, float],
    tol: float,
) -> bool:
    return all(q[fold] <= base[fold] + float(epsilon[fold]) + float(tol) for fold in range(FOLDS))


def _global_root_key(root: CurvatureRootPair) -> tuple[float, float, str]:
    return (float(root.robust_cost), float(root.mean_cost), root.stable_pair_id)


def _receipt(
    *,
    budget: int,
    common_scale: float,
    s0: Sequence[CurvatureRootPair],
    selected: Sequence[CurvatureRootPair],
    q_base: tuple[float, float],
    q_selected: tuple[float, float],
    s0_overlap: tuple[float, float],
    selected_overlap: tuple[float, float],
    swaps: Sequence[FAPOSwapRecord],
    epsilon: tuple[float, float],
    tau_i: float,
    q_tol: float,
    stopped_reason: str,
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "budget": budget,
        "pool_frontier_only": True,
        "claims_global_optimum": False,
        "transformer_nll_certificate": False,
        "local_first_order_position_proxy_only": True,
        "canonical_recompute_each_step": True,
        "epsilon": list(epsilon),
        "tau_i": tau_i,
        "q_tol": q_tol,
        "common_scale": common_scale,
        "s0_ids": [root.id for root in s0],
        "selected_ids": [root.id for root in selected],
        "s0_stable_pair_ids": [root.stable_pair_id for root in s0],
        "selected_stable_pair_ids": [root.stable_pair_id for root in selected],
        "s0_q": list(q_base),
        "selected_q": list(q_selected),
        "s0_overlap": list(s0_overlap),
        "selected_overlap": list(selected_overlap),
        "swap_count": len(swaps),
        "swaps": [swap.to_dict() for swap in swaps],
        "stopped_reason": stopped_reason,
    }
