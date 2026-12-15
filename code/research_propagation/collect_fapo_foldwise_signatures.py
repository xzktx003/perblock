"""CPU-only FAPO hook signature collection for frozen CIRO root pools.

This module is the CIRO-V6 Slice A+B bridge between real autograd hooks and the
pure CPU FAPO selector.  The default real-admissible mode runs one serial
forward/backward per construction fold, stores only the endpoint activation
columns and output gradient rows needed by the frozen root pool, and returns compact
``ModuleCallRecord`` objects plus roots remapped onto those compact tensors.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.collect_ciro_twofold_streaming import per_lane_causal_mean_nll
from research_propagation.foldwise_activation_position_overlap import (
    FOLDS,
    LINEAR_GATE_ATOL,
    LINEAR_GATE_RTOL,
    ModuleCallRecord,
)
from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_GROUP_SIZE,
    bf16_code_delta,
    unpack_module_quant_state,
)


PROTOCOL = "ciro_v6_fapo_foldwise_signature_collector_cpu_v1"


@dataclass(frozen=True)
class FAPOFoldwiseSignatureCollectionResult:
    """Collected compact hook records for FAPO CPU selection."""

    roots: tuple[CurvatureRootPair, ...]
    original_roots: tuple[CurvatureRootPair, ...]
    calls: tuple[ModuleCallRecord, ...]
    receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "roots": [root.to_dict() for root in self.roots],
            "original_roots": [root.to_dict() for root in self.original_roots],
            "calls": [
                {
                    "module_name": call.module_name,
                    "inputs_shape": list(call.inputs.shape),
                    "output_grads_shape": list(call.output_grads.shape),
                    "valid_position_mask_shape": list(call.valid_position_mask.shape),
                }
                for call in self.calls
            ],
            "receipt": self.receipt,
        }


@dataclass(frozen=True)
class _ModulePlan:
    module_name: str
    roots: tuple[CurvatureRootPair, ...]
    needed_cols: tuple[int, ...]
    needed_rows: tuple[int, ...]
    col_to_compact: Mapping[int, int]
    row_to_compact: Mapping[int, int]
    remapped_roots: tuple[CurvatureRootPair, ...]
    in_features: int
    out_features: int


def collect_fapo_foldwise_signatures(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    pool_roots: Sequence[CurvatureRootPair],
    device: torch.device | None = None,
    quant_state_loader: Callable[..., Mapping[str, torch.Tensor]] = unpack_module_quant_state,
    valid_position_mask: torch.Tensor | None = None,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    execution_mode: str = "serial_twofold",
    batch2_equivalence_validated: bool = False,
) -> FAPOFoldwiseSignatureCollectionResult:
    """Collect compact FAPO signatures with CPU autograd hooks.

    ``pool_roots`` is treated as frozen input.  The returned ``roots`` are
    dataclass copies with row/endpoint coordinates remapped to the compact
    tensors in ``calls``; ``original_roots`` preserves the exact caller objects.
    """

    started = time.perf_counter()
    if device is None:
        device = torch.device("cpu")
    if device.type != "cpu":
        raise ValueError("CIRO-V6 FAPO Slice A+B collector is CPU-only")
    if execution_mode not in ("serial_twofold", "batch2_algebra"):
        raise ValueError("execution_mode must be 'serial_twofold' or 'batch2_algebra'")
    if execution_mode == "batch2_algebra" and not batch2_equivalence_validated:
        raise ValueError("batch2_algebra requires batch2_equivalence_validated=true")
    _ensure_twofold_inputs(input_ids)
    ids = input_ids.to(device)
    mask = _prepare_mask(valid_position_mask, ids)
    original_roots = tuple(pool_roots)
    _validate_root_pool(original_roots)
    if not original_roots:
        raise ValueError("pool_roots must be nonempty")
    module_plans = _build_module_plans(
        modules=modules,
        roots=original_roots,
        quant_state_loader=quant_state_loader,
        expected_group_size=expected_group_size,
    )
    remapped_roots = tuple(root for plan in module_plans.values() for root in plan.remapped_roots)

    handles: list[Any] = []
    live_holders: list[dict[str, Any]] = []
    calls: list[ModuleCallRecord] = []
    call_counts: Counter[str] = Counter()
    hook_state: dict[str, int | None] = {"active_fold": None}
    forward_passes = 0
    backward_passes = 0
    per_fold_nll_values: list[float] = []
    objective_value = 0.0
    hooks_removed = False
    unpaired_hook_count = 0
    max_activation_endpoint_shape = [0, 0, 0]
    max_grad_row_shape = [0, 0, 0]
    errors: list[dict[str, Any]] = []
    try:
        for module_name, plan in module_plans.items():
            module = modules[module_name]
            handles.append(
                module.register_forward_hook(
                    _make_hook(
                        plan,
                        mask,
                        live_holders,
                        calls,
                        call_counts,
                        max_activation_endpoint_shape,
                        max_grad_row_shape,
                        hook_state,
                    )
                )
            )
        model.eval()
        for parameter in model.parameters():
            if parameter.requires_grad:
                raise ValueError("model parameters must be frozen before FAPO signature collection")
        if execution_mode == "serial_twofold":
            for fold in range(FOLDS):
                hook_state["active_fold"] = fold
                lane_ids = ids[fold : fold + 1].contiguous()
                model.zero_grad(set_to_none=True)
                logits = model(input_ids=lane_ids, use_cache=False).logits
                forward_passes += 1
                loss = single_lane_causal_mean_nll(logits, lane_ids)
                per_fold_nll_values.append(float(loss.detach().cpu()))
                objective_value += float(loss.detach().cpu())
                loss.backward()
                backward_passes += 1
            hook_state["active_fold"] = None
        else:
            hook_state["active_fold"] = None
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits
            forward_passes = 1
            per_fold_nll = per_lane_causal_mean_nll(logits, ids)
            objective = per_fold_nll.sum()
            per_fold_nll_values = [float(value) for value in per_fold_nll.detach().cpu().tolist()]
            objective_value = float(objective.detach().cpu())
            objective.backward()
            backward_passes = 1
    finally:
        for handle in handles:
            handle.remove()
        hooks_removed = True
        unpaired_hook_count = len(live_holders)
        for holder in live_holders:
            holder.clear()

    if unpaired_hook_count:
        raise ValueError("unpaired FAPO hooks: forward holder leaked without matching backward")
    missing_modules = sorted(set(module_plans) - set(call_counts))
    if missing_modules:
        raise ValueError(f"requested root modules were not visited: {missing_modules}")
    _validate_call_alignment(calls)
    linear_errors = _linear_gate_errors(remapped_roots, calls)
    errors.extend(linear_errors)
    if linear_errors:
        first = linear_errors[0]
        raise ValueError(
            "fold_linear mismatch for root "
            f"{first['stable_pair_id']} fold {first['fold']}: "
            f"signature sum {first['actual']} vs root linear {first['expected']}"
        )

    signature_bytes = sum(call.inputs.numel() * call.inputs.element_size() + call.output_grads.numel() * call.output_grads.element_size() for call in calls)
    receipt = {
        "protocol": PROTOCOL,
        "candidate_models": 0,
        "candidate_checkpoints": 0,
        "checkpoints0": True,
        "heldout": False,
        "forward_passes": forward_passes,
        "backward_passes": backward_passes,
        "F": forward_passes,
        "B": backward_passes,
        "execution_mode": execution_mode,
        "real_quantized_batch_serial_equivalence_validated": False,
        "batch2_used": execution_mode == "batch2_algebra",
        "batch2_equivalence_validated": bool(batch2_equivalence_validated),
        "per_fold_nll": per_fold_nll_values,
        "objective": objective_value,
        "root_count": len(original_roots),
        "module_count": len(module_plans),
        "call_counts": dict(sorted((name, int(count)) for name, count in call_counts.items())),
        "call_shapes": _call_shapes(calls),
        "signature_bytes": int(signature_bytes),
        "full_activation_bank_stored": False,
        "dense_full_activation_bank_stored": False,
        "max_roots_per_module": max(len(plan.roots) for plan in module_plans.values()),
        "max_endpoint_columns_per_module": max(len(plan.needed_cols) for plan in module_plans.values()),
        "max_rows_per_module": max(len(plan.needed_rows) for plan in module_plans.values()),
        "max_activation_endpoint_shape": max_activation_endpoint_shape,
        "max_grad_row_shape": max_grad_row_shape,
        "hooks_removed": hooks_removed,
        "forward_backward_paired": True,
        "batch_lanes_preserved": True,
        "mask_sha256": _tensor_sha256(mask),
        "max_abs_linear_error": 0.0,
        "max_rel_linear_error": 0.0,
        "linear_gate_atol": LINEAR_GATE_ATOL,
        "linear_gate_rtol": LINEAR_GATE_RTOL,
        "raw_u_summed_before_relu": True,
        "compact_endpoint_columns_only": True,
        "compact_output_rows_only": True,
        "timing_seconds": time.perf_counter() - started,
    }
    return FAPOFoldwiseSignatureCollectionResult(
        roots=remapped_roots,
        original_roots=original_roots,
        calls=tuple(calls),
        receipt=receipt,
    )


def _make_hook(
    plan: _ModulePlan,
    mask: torch.Tensor,
    live_holders: list[dict[str, Any]],
    calls: list[ModuleCallRecord],
    call_counts: Counter[str],
    max_activation_endpoint_shape: list[int],
    max_grad_row_shape: list[int],
    hook_state: Mapping[str, int | None],
):
    def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise ValueError(f"forward input for {plan.module_name} must be a tensor")
        if not isinstance(output, torch.Tensor):
            raise ValueError(f"forward output for {plan.module_name} must be a tensor")
        x = inputs[0]
        active_fold = hook_state["active_fold"]
        expected_batch = 1 if active_fold is not None else FOLDS
        _validate_forward_tensor(plan, x, mask, expected_batch=expected_batch)
        col_index = torch.tensor(plan.needed_cols, device=x.device, dtype=torch.long)
        x_cols = x.detach().index_select(-1, col_index).to(device="cpu", dtype=torch.float64).contiguous()
        if not torch.isfinite(x_cols).all().item():
            raise ValueError(f"nonfinite endpoint activation slice for {plan.module_name}")
        compact_inputs = _fold_padded_tensor(x_cols, active_fold=active_fold)
        holder = {
            "module_name": plan.module_name,
            "inputs": compact_inputs,
            "mask": mask.detach().cpu().clone(),
            "shape": tuple(x.shape),
            "active_fold": active_fold,
        }
        live_holders.append(holder)
        _update_max_shape(max_activation_endpoint_shape, compact_inputs.shape)
        if not output.requires_grad:
            output.requires_grad_(True)

        def backward(gradient: torch.Tensor) -> torch.Tensor:
            if holder not in live_holders:
                raise ValueError(f"duplicate backward hook pairing for {plan.module_name}")
            live_holders.remove(holder)
            holder_active_fold = holder["active_fold"]
            holder_expected_batch = 1 if holder_active_fold is not None else FOLDS
            _validate_backward_tensor(plan, gradient, mask, expected_batch=holder_expected_batch)
            row_index = torch.tensor(plan.needed_rows, device=gradient.device, dtype=torch.long)
            g_rows = gradient.detach().index_select(-1, row_index).to(device="cpu", dtype=torch.float64).contiguous()
            if not torch.isfinite(g_rows).all().item():
                raise ValueError(f"nonfinite output gradient slice for {plan.module_name}")
            compact_grads = _fold_padded_tensor(g_rows, active_fold=holder_active_fold)
            _update_max_shape(max_grad_row_shape, compact_grads.shape)
            calls.append(
                ModuleCallRecord(
                    module_name=plan.module_name,
                    inputs=holder["inputs"],
                    output_grads=compact_grads,
                    valid_position_mask=holder["mask"],
                )
            )
            call_counts[plan.module_name] += 1
            return gradient

        output.register_hook(backward)

    return hook


def _ensure_twofold_inputs(input_ids: torch.Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] != FOLDS:
        raise ValueError("input_ids must have exact shape [2, T]")
    if input_ids.shape[1] < 2:
        raise ValueError("input_ids seqlen must be at least two")
    if input_ids.dtype not in (torch.int32, torch.int64, torch.long):
        raise ValueError("input_ids must be integer typed")


def single_lane_causal_mean_nll(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Return causal mean NLL for one serial construction fold without batch repeat."""

    if logits.ndim != 3 or ids.ndim != 2:
        raise ValueError("logits must be [1,T,V] and ids must be [1,T]")
    if logits.shape[0] != 1 or ids.shape[0] != 1 or logits.shape[1] != ids.shape[1]:
        raise ValueError("logits/ids must share exact [1,T] serial fold dimensions")
    if logits.shape[1] < 2:
        raise ValueError("sequence length must be at least two")
    targets = ids[:, 1:].to(logits.device).long()
    log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    losses = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return losses.mean()


def _prepare_mask(valid_position_mask: torch.Tensor | None, input_ids: torch.Tensor) -> torch.Tensor:
    if valid_position_mask is None:
        return torch.ones(tuple(input_ids.shape), dtype=torch.bool, device="cpu")
    if tuple(valid_position_mask.shape) != tuple(input_ids.shape):
        raise ValueError("valid_position_mask must have shape [2, T]")
    if valid_position_mask.dtype != torch.bool:
        raise ValueError("valid_position_mask must be bool")
    mask = valid_position_mask.detach().cpu().clone()
    if not mask.any(dim=1).all().item():
        raise ValueError("each fold must have at least one valid position")
    return mask


def _validate_root_pool(roots: Sequence[CurvatureRootPair]) -> None:
    stable_ids: set[str] = set()
    ids: set[str] = set()
    rows: set[tuple[str, int]] = set()
    for root in roots:
        if root.stable_pair_id in stable_ids:
            raise ValueError(f"duplicate stable_pair_id: {root.stable_pair_id}")
        stable_ids.add(root.stable_pair_id)
        if root.id in ids:
            raise ValueError(f"duplicate root id: {root.id}")
        ids.add(root.id)
        row_key = (root.module, int(root.row))
        if row_key in rows:
            raise ValueError("root pool must have at most one root per module row")
        rows.add(row_key)
        if not root.module:
            raise ValueError("root module must be nonempty")
        if int(root.row) != root.row or int(root.row) < 0:
            raise ValueError("root row must be a nonnegative integer")
        if int(root.receiver_col) != root.receiver_col or int(root.supplier_col) != root.supplier_col:
            raise ValueError("root endpoint columns must be integers")
        if int(root.receiver_col) < 0 or int(root.supplier_col) < 0:
            raise ValueError("root endpoint columns must be nonnegative")
        if int(root.receiver_col) == int(root.supplier_col):
            raise ValueError("root endpoint columns must differ")
        if int(root.group) != root.group or int(root.group) < 0:
            raise ValueError("root group must be a nonnegative integer")
        values = [
            root.delta,
            root.robust_cost,
            root.mean_cost,
            *root.fold_linear,
            *root.fold_quadratic_energy,
            *root.fold_penalty,
            *root.fold_majorized,
        ]
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("root scalar fields must be finite")


def _build_module_plans(
    *,
    modules: Mapping[str, torch.nn.Module],
    roots: Sequence[CurvatureRootPair],
    quant_state_loader: Callable[..., Mapping[str, torch.Tensor]],
    expected_group_size: int,
) -> dict[str, _ModulePlan]:
    by_module: dict[str, list[CurvatureRootPair]] = {}
    for root in roots:
        if root.module not in modules:
            raise ValueError(f"root module missing from modules mapping: {root.module}")
        by_module.setdefault(root.module, []).append(root)
    physical_to_names: dict[int, list[str]] = {}
    for module_name in by_module:
        physical_to_names.setdefault(id(modules[module_name]), []).append(module_name)
    aliases = {physical_id: sorted(names) for physical_id, names in physical_to_names.items() if len(names) > 1}
    if aliases:
        raise ValueError(f"multiple root module names alias the same physical module: {aliases}")
    plans: dict[str, _ModulePlan] = {}
    for module_name, module_roots in sorted(by_module.items()):
        module = modules[module_name]
        state = quant_state_loader(module)
        codes = state["codes"].detach().cpu().long()
        zeros = state["zeros"].detach().cpu()
        scales = state["scales"].detach().cpu()
        if codes.ndim != 2 or zeros.ndim != 2 or scales.ndim != 2 or tuple(zeros.shape) != tuple(scales.shape):
            raise ValueError(f"invalid quant state tensor shapes for {module_name}")
        out_features, in_features = int(codes.shape[0]), int(codes.shape[1])
        if zeros.shape[0] != out_features:
            raise ValueError(f"quant state row dimension mismatch for {module_name}")
        needed_cols = tuple(sorted({int(root.receiver_col) for root in module_roots} | {int(root.supplier_col) for root in module_roots}))
        needed_rows = tuple(sorted({int(root.row) for root in module_roots}))
        col_to_compact = {col: index for index, col in enumerate(needed_cols)}
        row_to_compact = {row: index for index, row in enumerate(needed_rows)}
        remapped = []
        for root in module_roots:
            _validate_root_quant_state(
                root=root,
                module_name=module_name,
                codes=codes,
                zeros=zeros,
                scales=scales,
                in_features=in_features,
                out_features=out_features,
                expected_group_size=expected_group_size,
            )
            remapped.append(
                replace(
                    root,
                    row=row_to_compact[int(root.row)],
                    receiver_col=col_to_compact[int(root.receiver_col)],
                    supplier_col=col_to_compact[int(root.supplier_col)],
                )
            )
        plans[module_name] = _ModulePlan(
            module_name=module_name,
            roots=tuple(module_roots),
            needed_cols=needed_cols,
            needed_rows=needed_rows,
            col_to_compact=col_to_compact,
            row_to_compact=row_to_compact,
            remapped_roots=tuple(remapped),
            in_features=in_features,
            out_features=out_features,
        )
    return plans


def _validate_root_quant_state(
    *,
    root: CurvatureRootPair,
    module_name: str,
    codes: torch.Tensor,
    zeros: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    out_features: int,
    expected_group_size: int,
) -> None:
    row = int(root.row)
    receiver_col = int(root.receiver_col)
    supplier_col = int(root.supplier_col)
    group = int(root.group)
    if not 0 <= row < out_features:
        raise ValueError(f"root row out of bounds for {module_name}")
    if not 0 <= receiver_col < in_features or not 0 <= supplier_col < in_features:
        raise ValueError(f"root endpoint column out of bounds for {module_name}")
    if receiver_col // expected_group_size != group or supplier_col // expected_group_size != group:
        raise ValueError(f"root endpoint/group mismatch for {root.stable_pair_id}")
    if group >= zeros.shape[1] or group >= scales.shape[1]:
        raise ValueError(f"root group out of quant state bounds for {root.stable_pair_id}")
    recv_code = int(codes[row, receiver_col])
    send_code = int(codes[row, supplier_col])
    recv_new = recv_code + 1
    send_new = send_code - 1
    if not (0 <= recv_new <= 7 and 0 <= send_new <= 7):
        raise ValueError(f"root transport violates W3 code box for {root.stable_pair_id}")
    scale = scales[row, group]
    zero = zeros[row, group]
    actual_recv_delta = float(bf16_code_delta(scale, zero, recv_code, 1))
    actual_send_delta = float(bf16_code_delta(scale, zero, send_code, -1))
    if actual_recv_delta != float(root.delta) or actual_send_delta != -float(root.delta):
        raise ValueError(f"root delta does not match packed quant state for {root.stable_pair_id}")


def _validate_forward_tensor(plan: _ModulePlan, x: torch.Tensor, mask: torch.Tensor, *, expected_batch: int) -> None:
    if x.ndim != 3:
        raise ValueError(f"forward input for {plan.module_name} must have shape [2, T, in_features]")
    if x.shape[0] != expected_batch or x.shape[1] != mask.shape[1]:
        raise ValueError(f"forward input batch/position mismatch for {plan.module_name}")
    if x.shape[-1] != plan.in_features:
        raise ValueError(f"forward input feature mismatch for {plan.module_name}")
    if not x.dtype.is_floating_point:
        raise ValueError(f"forward input for {plan.module_name} must be floating typed")


def _validate_backward_tensor(plan: _ModulePlan, gradient: torch.Tensor, mask: torch.Tensor, *, expected_batch: int) -> None:
    if gradient.ndim != 3:
        raise ValueError(f"output gradient for {plan.module_name} must have shape [2, T, out_features]")
    if gradient.shape[0] != expected_batch or gradient.shape[1] != mask.shape[1]:
        raise ValueError(f"output gradient batch/position mismatch for {plan.module_name}")
    if gradient.shape[-1] != plan.out_features:
        raise ValueError(f"output gradient feature mismatch for {plan.module_name}")
    if not gradient.dtype.is_floating_point:
        raise ValueError(f"output gradient for {plan.module_name} must be floating typed")


def _validate_call_alignment(calls: Sequence[ModuleCallRecord]) -> None:
    by_module: dict[str, list[ModuleCallRecord]] = {}
    for call in calls:
        by_module.setdefault(call.module_name, []).append(call)
    for module_name, records in by_module.items():
        first = records[0]
        key = (tuple(first.inputs.shape), tuple(first.output_grads.shape), tuple(first.valid_position_mask.shape))
        for record in records[1:]:
            next_key = (tuple(record.inputs.shape), tuple(record.output_grads.shape), tuple(record.valid_position_mask.shape))
            if next_key != key or not torch.equal(record.valid_position_mask, first.valid_position_mask):
                raise ValueError(f"module call records are not alignable for {module_name}")


def _linear_gate_errors(
    roots: Sequence[CurvatureRootPair],
    calls: Sequence[ModuleCallRecord],
) -> list[dict[str, Any]]:
    by_module: dict[str, list[ModuleCallRecord]] = {}
    for call in calls:
        by_module.setdefault(call.module_name, []).append(call)
    errors: list[dict[str, Any]] = []
    for root in roots:
        records = by_module[root.module]
        sample = records[0]
        u = torch.zeros((FOLDS, sample.inputs.shape[1]), dtype=torch.float64)
        for record in records:
            contribution = (
                record.output_grads[:, :, int(root.row)]
                * float(root.delta)
                * (record.inputs[:, :, int(root.receiver_col)] - record.inputs[:, :, int(root.supplier_col)])
            )
            u += contribution.masked_fill(~record.valid_position_mask, 0.0)
        if not torch.isfinite(u).all().item():
            errors.append({"stable_pair_id": root.stable_pair_id, "fold": -1, "actual": float("nan"), "expected": 0.0, "abs_error": float("inf")})
            continue
        for fold in range(FOLDS):
            expected = float(root.fold_linear[fold])
            actual = float(u[fold].sum().item())
            abs_error = abs(actual - expected)
            tolerance = LINEAR_GATE_ATOL + LINEAR_GATE_RTOL * abs(expected)
            if abs_error > tolerance:
                errors.append(
                    {
                        "stable_pair_id": root.stable_pair_id,
                        "fold": fold,
                        "actual": actual,
                        "expected": expected,
                        "abs_error": abs_error,
                        "rel_error": abs_error / max(abs(expected), 1e-300),
                    }
                )
    return errors


def _call_shapes(calls: Sequence[ModuleCallRecord]) -> dict[str, list[dict[str, Any]]]:
    shapes: dict[str, list[dict[str, Any]]] = {}
    for index, call in enumerate(calls):
        shapes.setdefault(call.module_name, []).append(
            {
                "call_index": index,
                "inputs": list(call.inputs.shape),
                "output_grads": list(call.output_grads.shape),
                "mask": list(call.valid_position_mask.shape),
            }
        )
    return shapes


def _update_max_shape(current: list[int], shape: Sequence[int]) -> None:
    for index, value in enumerate(shape):
        current[index] = max(current[index], int(value))


def _fold_padded_tensor(tensor: torch.Tensor, *, active_fold: int | None) -> torch.Tensor:
    if active_fold is None:
        return tensor.contiguous()
    if tensor.shape[0] != 1:
        raise ValueError("serial fold tensor must have batch size one")
    padded = torch.zeros((FOLDS, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
    padded[int(active_fold)] = tensor[0]
    return padded.contiguous()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    payload = {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "bytes": cpu.numpy().tobytes().hex(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
