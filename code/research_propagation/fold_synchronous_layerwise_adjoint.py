"""Fold-synchronous layerwise adjoint streaming for serial two-fold objectives."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch


FOLDS = 2
PROTOCOL = "fslas_cpu_fold_synchronous_layerwise_adjoint_v2"


class TensorLayer(Protocol):
    """Minimal callable accepted by FSLAS."""

    def __call__(self, x: torch.Tensor, **kwargs: Any) -> Any: ...


OutputExtractor = Callable[[Any], torch.Tensor]
LossFn = Callable[[torch.Tensor, int], torch.Tensor]
LayerCallback = Callable[["FSLASLocalTensors"], None]


def identity_output_extractor(output: Any) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise TypeError("layer output must be a tensor or provide output_extractor")
    return output


@dataclass(frozen=True)
class FSLASLayerSpec:
    """Layer adapter with per-fold kwargs, output extraction, and quant hooks."""

    name: str
    layer: TensorLayer
    fold_kwargs: tuple[Mapping[str, Any], Mapping[str, Any]] = field(default_factory=lambda: ({}, {}))
    output_extractor: OutputExtractor = identity_output_extractor
    quant_modules: Mapping[str, torch.nn.Module] = field(default_factory=dict)


@dataclass(frozen=True)
class FSLASQuantCall:
    """One quant submodule call aligned by call order across the two folds."""

    quant_module_name: str
    call_index: int
    global_call_index: int
    fold_inputs: tuple[torch.Tensor, torch.Tensor]
    fold_outputs: tuple[torch.Tensor, torch.Tensor]
    fold_output_adjoints: tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class FSLASLocalTensors:
    """Per-layer local quantities delivered to the callback."""

    layer_name: str
    layer_index: int
    fold_inputs: tuple[torch.Tensor, torch.Tensor]
    fold_outputs: tuple[torch.Tensor, torch.Tensor]
    fold_output_adjoints: tuple[torch.Tensor, torch.Tensor]
    quant_calls: tuple[FSLASQuantCall, ...] = ()


@dataclass(frozen=True)
class FSLASResult:
    """Terminal losses, input adjoints, and an audit receipt."""

    losses: tuple[float, float]
    input_adjoints: tuple[torch.Tensor, torch.Tensor]
    receipt: dict[str, Any]


@dataclass
class _QuantFoldRecord:
    name: str
    call_index: int
    global_call_index: int
    activation: torch.Tensor
    output: torch.Tensor
    output_adjoint: torch.Tensor | None = None


def run_fold_synchronous_layerwise_adjoint(
    *,
    layers: Sequence[FSLASLayerSpec | tuple[str, TensorLayer] | TensorLayer],
    fold_inputs: tuple[torch.Tensor, torch.Tensor] | Sequence[torch.Tensor],
    loss_fn: LossFn,
    layer_callback: LayerCallback,
    checkpoint_atol: float = 0.0,
    checkpoint_rtol: float = 0.0,
) -> FSLASResult:
    """Run CPU-only serial two-fold layerwise adjoint streaming.

    Checkpointing stores one ``L+1`` hidden chain per fold.  Reverse replay hooks
    only explicitly named quant submodules inside the current layer, validates
    recompute equality, exposes layer-local tensors, then releases buffers.
    """

    specs = _normalize_layers(layers)
    if not specs:
        raise ValueError("layers must be nonempty")
    folds = _normalize_fold_inputs(fold_inputs)
    if checkpoint_atol < 0.0 or checkpoint_rtol < 0.0:
        raise ValueError("checkpoint tolerances must be nonnegative")
    _require_cpu_tensors(folds, "fold_inputs")
    _require_batch1_folds(folds)
    _require_frozen_parameters(specs)
    _validate_quant_module_aliases(specs)

    kwarg_hashes = [[_nested_hash(spec.fold_kwargs[fold]) for fold in range(FOLDS)] for spec in specs]
    hidden_chains: list[list[torch.Tensor | None]] = []
    checkpoint_resident_peak_bytes = 0

    with torch.no_grad():
        for fold, start in enumerate(folds):
            x = start.detach().clone()
            chain: list[torch.Tensor | None] = [x.detach().clone()]
            for layer_index, spec in enumerate(specs):
                _validate_kwargs_unchanged(spec, layer_index, fold, kwarg_hashes)
                hidden = _extract_hidden(spec, spec.layer(x, **dict(spec.fold_kwargs[fold])))
                _require_cpu_tensors((hidden,), f"layer {spec.name} output")
                x = hidden.detach().clone()
                chain.append(x)
                checkpoint_resident_peak_bytes = max(checkpoint_resident_peak_bytes, _resident_bytes(hidden_chains) + _chain_bytes(chain))
            hidden_chains.append(chain)
            checkpoint_resident_peak_bytes = max(checkpoint_resident_peak_bytes, _resident_bytes(hidden_chains))

    terminal_adjoints: list[torch.Tensor] = []
    losses: list[float] = []
    terminal_objective_forward_calls = 0
    terminal_objective_vjp_calls = 0
    for fold in range(FOLDS):
        terminal_checkpoint = hidden_chains[fold][-1]
        if terminal_checkpoint is None:
            raise RuntimeError("terminal checkpoint was unexpectedly released")
        terminal = terminal_checkpoint.detach().clone().requires_grad_(True)
        loss = loss_fn(terminal, fold)
        terminal_objective_forward_calls += 1
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("loss_fn must return a scalar tensor")
        if not torch.isfinite(loss).item():
            raise ValueError("loss_fn returned a nonfinite loss")
        (adjoint,) = torch.autograd.grad(loss, terminal)
        terminal_objective_vjp_calls += 1
        terminal_adjoints.append(adjoint.detach())
        losses.append(float(loss.detach().cpu()))

    next_adjoints = terminal_adjoints
    layer_errors: list[dict[str, Any]] = []
    quant_call_counts: dict[str, int] = {}
    hooks_registered = 0
    hooks_removed = True
    max_local_bytes = 0
    local_callback_count = 0
    local_release_count = 0

    for layer_index in reversed(range(len(specs))):
        spec = specs[layer_index]
        local_inputs: list[torch.Tensor] = []
        local_outputs: list[torch.Tensor] = []
        local_output_adjoints: list[torch.Tensor] = []
        input_adjoints: list[torch.Tensor] = []
        quant_records_by_fold: list[dict[str, list[_QuantFoldRecord]]] = [dict(), dict()]
        layer_local_bytes = 0
        try:
            for fold in range(FOLDS):
                expected_input = hidden_chains[fold][layer_index]
                expected_output = hidden_chains[fold][layer_index + 1]
                if expected_input is None or expected_output is None:
                    raise RuntimeError(f"checkpoint already released at layer {spec.name} fold {fold}")
                _validate_kwargs_unchanged(spec, layer_index, fold, kwarg_hashes)
                x = expected_input.detach().clone().requires_grad_(True)
                hidden, layer_input_adjoint, records, registered, removed = _recompute_with_quant_hooks(
                    spec=spec,
                    x=x,
                    kwargs=spec.fold_kwargs[fold],
                    output_adjoint=next_adjoints[fold].detach(),
                    fold=fold,
                )
                hooks_registered += registered
                hooks_removed = hooks_removed and removed
                quant_records_by_fold[fold] = records
                output_adjoint = next_adjoints[fold].detach()
                if tuple(hidden.shape) != tuple(expected_output.shape):
                    raise RuntimeError(f"checkpoint shape mismatch at layer {spec.name} fold {fold}")
                if tuple(output_adjoint.shape) != tuple(hidden.shape):
                    raise RuntimeError(f"adjoint shape mismatch at layer {spec.name} fold {fold}")
                error = _checkpoint_error(hidden.detach(), expected_output)
                layer_errors.append(
                    {"layer_name": spec.name, "layer_index": layer_index, "fold": fold, "max_abs_error": error, "shape": list(hidden.shape)}
                )
                if not torch.allclose(hidden.detach(), expected_output, atol=checkpoint_atol, rtol=checkpoint_rtol):
                    raise RuntimeError(f"checkpoint recompute mismatch at layer {spec.name} fold {fold}: max_abs_error={error}")
                _validate_unpaired_records_cleared(records, spec.name, fold)
                local_inputs.append(x.detach())
                local_outputs.append(hidden.detach())
                local_output_adjoints.append(output_adjoint.detach())
                input_adjoints.append(layer_input_adjoint.detach())
                layer_local_bytes += _tensor_bytes(x) + _tensor_bytes(hidden) + _tensor_bytes(output_adjoint) + _tensor_bytes(layer_input_adjoint)
                layer_local_bytes += _quant_records_bytes(records)

            quant_calls = _align_quant_calls(spec, quant_records_by_fold)
            for call in quant_calls:
                key = f"{spec.name}.{call.quant_module_name}"
                quant_call_counts[key] = quant_call_counts.get(key, 0) + 1
            max_local_bytes = max(max_local_bytes, layer_local_bytes)
            layer_callback(
                FSLASLocalTensors(
                    layer_name=spec.name,
                    layer_index=layer_index,
                    fold_inputs=(local_inputs[0], local_inputs[1]),
                    fold_outputs=(local_outputs[0], local_outputs[1]),
                    fold_output_adjoints=(local_output_adjoints[0], local_output_adjoints[1]),
                    quant_calls=quant_calls,
                )
            )
            local_callback_count += 1
            next_adjoints = [input_adjoints[0].detach(), input_adjoints[1].detach()]
            for fold in range(FOLDS):
                hidden_chains[fold][layer_index + 1] = None
        finally:
            local_inputs.clear()
            local_outputs.clear()
            local_output_adjoints.clear()
            input_adjoints.clear()
            quant_records_by_fold.clear()
            local_release_count += 1

    for fold in range(FOLDS):
        hidden_chains[fold][0] = None

    receipt = {
        "protocol": PROTOCOL,
        "execution_mode": "serial_twofold_layerwise_adjoint_streaming",
        "canonical_objective": "two independent batch=1 folds",
        "batch2_used": False,
        "dense_full_model_term_bank_stored": False,
        "candidate_models": 0,
        "equivalent_backbone_forward_passes": 4,
        "equivalent_backbone_backward_passes": 2,
        "forward_passes": 4,
        "backward_passes": 2,
        "equivalent_pass_accounting": "2 checkpoint forwards + 2 layerwise recompute forwards + 2 VJP backwards = 4F+2B",
        "terminal_objective_forward_calls": terminal_objective_forward_calls,
        "terminal_objective_vjp_calls": terminal_objective_vjp_calls,
        "terminal_objective_counted_separately": True,
        "checkpoint_forward_passes": 2,
        "layerwise_recompute_forward_passes": 2,
        "layerwise_vjp_backward_passes": 2,
        "fold_count": FOLDS,
        "layer_count": len(specs),
        "layer_names": [spec.name for spec in specs],
        "losses": losses,
        "max_local_bytes": int(max_local_bytes),
        "local_resident_peak_bytes": int(max_local_bytes),
        "checkpoint_bytes": int(checkpoint_resident_peak_bytes),
        "checkpoint_resident_peak_bytes": int(checkpoint_resident_peak_bytes),
        "checkpoint_final_resident_bytes": int(_resident_bytes(hidden_chains)),
        "checkpoint_chain_form": "one L+1 hidden chain per fold",
        "checkpoint_duplicates_input_output": False,
        "hooks_registered": hooks_registered,
        "hooks_removed": hooks_removed,
        "local_callbacks": local_callback_count,
        "local_buffers_released": local_release_count,
        "callback_order": "reverse_layer_order",
        "quant_call_counts": dict(sorted(quant_call_counts.items())),
        "per_layer_fold_recompute_errors": layer_errors,
        "max_checkpoint_abs_error": max((float(item["max_abs_error"]) for item in layer_errors), default=0.0),
        "checkpoint_atol": float(checkpoint_atol),
        "checkpoint_rtol": float(checkpoint_rtol),
        "input_sha256": [_tensor_sha256(tensor) for tensor in folds],
        "fold_kwargs_sha256": kwarg_hashes,
        "terminal_loss_from_checkpoint": True,
        "parameters_frozen": True,
    }
    return FSLASResult(losses=(losses[0], losses[1]), input_adjoints=(next_adjoints[0], next_adjoints[1]), receipt=receipt)


def quant_like_linear_terms(
    local: FSLASLocalTensors | FSLASQuantCall,
    *,
    row: int,
    receiver_col: int,
    supplier_col: int,
) -> tuple[float, float]:
    values: list[float] = []
    for fold in range(FOLDS):
        x = local.fold_inputs[fold]
        g = local.fold_output_adjoints[fold]
        if x.ndim < 2 or g.ndim < 2:
            raise ValueError("linear term tensors must have at least batch and feature dimensions")
        if not 0 <= row < g.shape[-1]:
            raise ValueError("row out of bounds")
        if not 0 <= receiver_col < x.shape[-1] or not 0 <= supplier_col < x.shape[-1]:
            raise ValueError("endpoint column out of bounds")
        term = (g[..., row].double() * (x[..., receiver_col].double() - x[..., supplier_col].double())).sum()
        values.append(float(term.item()))
    return (values[0], values[1])


def _recompute_with_quant_hooks(
    *,
    spec: FSLASLayerSpec,
    x: torch.Tensor,
    kwargs: Mapping[str, Any],
    output_adjoint: torch.Tensor,
    fold: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, list[_QuantFoldRecord]], int, bool]:
    handles: list[Any] = []
    live_holders: list[_QuantFoldRecord] = []
    quant: dict[str, list[_QuantFoldRecord]] = {name: [] for name in spec.quant_modules}
    global_call_index = 0
    removed = False

    def make_hook(name: str) -> Callable[[torch.nn.Module, tuple[Any, ...], Any], None]:
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal global_call_index
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise TypeError(f"quant module {spec.name}.{name} must receive a tensor input")
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"quant module {spec.name}.{name} must return a tensor")
            record = _QuantFoldRecord(
                name=name,
                call_index=len(quant[name]),
                global_call_index=global_call_index,
                activation=inputs[0].detach(),
                output=output.detach(),
            )
            global_call_index += 1
            quant[name].append(record)
            live_holders.append(record)

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                if record not in live_holders:
                    raise RuntimeError(f"duplicate output-gradient hook for {spec.name}.{name} fold {fold}")
                live_holders.remove(record)
                record.output_adjoint = gradient.detach()
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name, module in spec.quant_modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        hidden = _extract_hidden(spec, spec.layer(x, **dict(kwargs)))
        if tuple(hidden.shape) != tuple(output_adjoint.shape):
            raise RuntimeError(f"adjoint shape mismatch before VJP at layer {spec.name} fold {fold}")
        (input_adjoint,) = torch.autograd.grad(hidden, x, grad_outputs=output_adjoint)
        _validate_unpaired_records_cleared(quant, spec.name, fold)
        removed = True
        return hidden, input_adjoint.detach(), quant, len(handles), removed
    finally:
        for handle in handles:
            handle.remove()
        removed = True
        live_holders.clear()


def _extract_hidden(spec: FSLASLayerSpec, raw: Any) -> torch.Tensor:
    hidden = spec.output_extractor(raw)
    if not isinstance(hidden, torch.Tensor):
        raise TypeError(f"output_extractor for {spec.name} must return a tensor")
    return hidden


def _validate_unpaired_records_cleared(quant: Mapping[str, Sequence[_QuantFoldRecord]], layer_name: str, fold: int) -> None:
    for name, records in quant.items():
        for record in records:
            if record.output_adjoint is None:
                raise RuntimeError(f"unpaired quant hook for {layer_name}.{name} call {record.call_index} fold {fold}")


def _align_quant_calls(spec: FSLASLayerSpec, quant_records_by_fold: Sequence[Mapping[str, Sequence[_QuantFoldRecord]]]) -> tuple[FSLASQuantCall, ...]:
    for name in spec.quant_modules:
        left = list(quant_records_by_fold[0].get(name, ()))
        right = list(quant_records_by_fold[1].get(name, ()))
        if not left or not right:
            raise RuntimeError(f"missing quant module calls for {spec.name}.{name}")
        if len(left) != len(right):
            raise RuntimeError(f"quant module call count mismatch for {spec.name}.{name}: {len(left)} vs {len(right)}")

    left_sequence = _global_quant_sequence(quant_records_by_fold[0])
    right_sequence = _global_quant_sequence(quant_records_by_fold[1])
    left_keys = [(record.name, record.call_index, record.global_call_index) for record in left_sequence]
    right_keys = [(record.name, record.call_index, record.global_call_index) for record in right_sequence]
    if left_keys != right_keys:
        raise RuntimeError(f"global quant call sequence mismatch for {spec.name}: {left_keys} vs {right_keys}")
    calls: list[FSLASQuantCall] = []
    for a, b in zip(left_sequence, right_sequence, strict=True):
        if a.output_adjoint is None or b.output_adjoint is None:
            raise RuntimeError(f"unpaired quant hook for {spec.name}.{a.name} global call {a.global_call_index}")
        calls.append(
            FSLASQuantCall(
                quant_module_name=a.name,
                call_index=a.call_index,
                global_call_index=a.global_call_index,
                fold_inputs=(a.activation, b.activation),
                fold_outputs=(a.output, b.output),
                fold_output_adjoints=(a.output_adjoint, b.output_adjoint),
            )
        )
    return tuple(calls)


def _global_quant_sequence(records_by_name: Mapping[str, Sequence[_QuantFoldRecord]]) -> tuple[_QuantFoldRecord, ...]:
    records = [record for per_name in records_by_name.values() for record in per_name]
    records.sort(key=lambda record: record.global_call_index)
    expected = list(range(len(records)))
    actual = [record.global_call_index for record in records]
    if actual != expected:
        raise RuntimeError(f"non-contiguous global quant call indices: {actual}")
    return tuple(records)


def _normalize_layers(layers: Sequence[FSLASLayerSpec | tuple[str, TensorLayer] | TensorLayer]) -> tuple[FSLASLayerSpec, ...]:
    specs: list[FSLASLayerSpec] = []
    seen_names: set[str] = set()
    for index, item in enumerate(layers):
        if isinstance(item, FSLASLayerSpec):
            spec = item
        elif isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("layer tuples must be (name, layer)")
            spec = FSLASLayerSpec(name=str(item[0]), layer=item[1])
        else:
            name = getattr(item, "_get_name", lambda: type(item).__name__)()
            spec = FSLASLayerSpec(name=f"{index}:{name}", layer=item)
        if not spec.name:
            raise ValueError("layer names must be nonempty")
        if spec.name in seen_names:
            raise ValueError(f"duplicate layer name: {spec.name}")
        if len(spec.fold_kwargs) != FOLDS:
            raise ValueError(f"layer {spec.name} must provide exactly two fold kwargs dictionaries")
        seen_names.add(spec.name)
        specs.append(spec)
    return tuple(specs)


def _normalize_fold_inputs(fold_inputs: tuple[torch.Tensor, torch.Tensor] | Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if len(fold_inputs) != FOLDS:
        raise ValueError("fold_inputs must contain exactly two batch=1 tensors")
    first, second = fold_inputs
    if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
        raise TypeError("fold_inputs must be tensors")
    if not first.dtype.is_floating_point or not second.dtype.is_floating_point:
        raise ValueError("fold_inputs must be floating tensors")
    if first.ndim >= 1 and first.shape[0] != 1:
        raise ValueError("fold 0 must be an independent batch=1 tensor; batch2 is forbidden")
    if second.ndim >= 1 and second.shape[0] != 1:
        raise ValueError("fold 1 must be an independent batch=1 tensor; batch2 is forbidden")
    if tuple(first.shape) != tuple(second.shape):
        raise ValueError("fold input shapes must match")
    return (first, second)


def _require_batch1_folds(folds: tuple[torch.Tensor, torch.Tensor]) -> None:
    for index, tensor in enumerate(folds):
        if tensor.ndim < 2:
            raise ValueError("each fold input must include batch and feature dimensions")
        if tensor.shape[0] != 1:
            raise ValueError(f"fold {index} must be an independent batch=1 tensor; batch2 is forbidden")


def _require_cpu_tensors(tensors: Sequence[torch.Tensor], label: str) -> None:
    for tensor in tensors:
        if tensor.device.type != "cpu":
            raise ValueError(f"{label} must be CPU tensors")


def _require_frozen_parameters(specs: Sequence[FSLASLayerSpec]) -> None:
    for spec in specs:
        if isinstance(spec.layer, torch.nn.Module):
            for name, parameter in spec.layer.named_parameters(recurse=True):
                if parameter.requires_grad:
                    raise ValueError(f"layer parameters must be frozen before FSLAS: {spec.name}.{name}")


def _validate_quant_module_aliases(specs: Sequence[FSLASLayerSpec]) -> None:
    for spec in specs:
        seen: dict[int, str] = {}
        for name, module in spec.quant_modules.items():
            if not name:
                raise ValueError(f"quant module name under {spec.name} must be nonempty")
            physical = id(module)
            if physical in seen:
                raise ValueError(f"physical alias in quant_modules for {spec.name}: {seen[physical]} and {name}")
            seen[physical] = name


def _validate_kwargs_unchanged(spec: FSLASLayerSpec, layer_index: int, fold: int, hashes: Sequence[Sequence[str]]) -> None:
    current = _nested_hash(spec.fold_kwargs[fold])
    expected = hashes[layer_index][fold]
    if current != expected:
        raise RuntimeError(f"fold kwargs changed before replay for layer {spec.name} fold {fold}")


def _checkpoint_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.numel() == 0:
        return 0.0
    return float((actual.double() - expected.double()).abs().max().item())


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _quant_records_bytes(records: Mapping[str, Sequence[_QuantFoldRecord]]) -> int:
    total = 0
    for per_name in records.values():
        for record in per_name:
            total += _tensor_bytes(record.activation) + _tensor_bytes(record.output)
            if record.output_adjoint is not None:
                total += _tensor_bytes(record.output_adjoint)
    return total


def _chain_bytes(chain: Sequence[torch.Tensor | None]) -> int:
    return sum(_tensor_bytes(tensor) for tensor in chain if tensor is not None)


def _resident_bytes(chains: Sequence[Sequence[torch.Tensor | None]]) -> int:
    return sum(_chain_bytes(chain) for chain in chains)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    if contiguous.dtype is torch.bfloat16:
        raw = contiguous.view(torch.uint16).numpy().tobytes()
    else:
        raw = contiguous.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _nested_hash(value: Any) -> str:
    digest = hashlib.sha256()

    def update(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            tensor = obj.detach().cpu().contiguous()
            digest.update(b"tensor")
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(_tensor_sha256(tensor).encode())
        elif isinstance(obj, Mapping):
            digest.update(b"mapping")
            for key in sorted(obj.keys(), key=repr):
                digest.update(repr(key).encode())
                update(obj[key])
        elif isinstance(obj, (tuple, list)):
            digest.update(type(obj).__name__.encode())
            digest.update(str(len(obj)).encode())
            for item in obj:
                update(item)
        elif isinstance(obj, (str, int, float, bool, type(None))):
            digest.update(type(obj).__name__.encode())
            digest.update(repr(obj).encode())
        else:
            raise TypeError(f"unsupported kwarg value for reproducible hash: {type(obj).__name__}")

    update(value)
    return digest.hexdigest()
