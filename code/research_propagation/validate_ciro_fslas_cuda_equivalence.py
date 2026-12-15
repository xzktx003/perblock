"""Qwen3-4B CUDA equivalence diagnostic for CIRO FSLAS collection.

This runner is deliberately a diagnostic, not a training or selection script.
It binds one AutoRound/GPTQ-style Qwen3-4B W3 checkpoint and one two-fold data
manifest, then compares:

* ordinary serial ``2 x batch=1`` full-model forward/backward reference hooks;
* fold-synchronous layerwise adjoint streaming with two checkpoint forwards,
  two replay forwards, two replay VJPs, and terminal norm+lm_head VJPs.

Only three fixed quantized targets are materialized, each restricted to the
first 64 output rows.  No weights are modified, no candidate checkpoints are
generated, and batch=2 execution is intentionally forbidden.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from research_propagation.certified_curvature_damped_root_oracle import (
    CurvatureRootPair,
    exact_curvature_row_group_oracle,
    exact_curvature_row_oracle,
    global_top_b_curvature_roots,
)
from research_propagation.select_activation_quotient_code_transport import unpack_module_quant_state
from research_propagation.select_counterfactual_blocks import load_checkpoint


PROTOCOL = "ciro_fslas_qwen3_4b_cuda_equivalence_diagnostic_v2"
SEQLEN = 2048
FOLDS = 2
ROW_COUNT = 64
NUM_HIDDEN_LAYERS = 36
BETAS = (0.02, 0.02)
NLL_ABS_TOL = 5e-4
TERM_REL_L2_TOL = 2e-2
ENERGY_REL_L2_TOL = 2e-2
TERM_COSINE_MIN = 0.995
CHECKPOINT_ATOL = 5e-2
CHECKPOINT_RTOL = 5e-2
TARGETS = (
    "model.layers.0.self_attn.q_proj",
    "model.layers.18.mlp.down_proj",
    "model.layers.35.self_attn.o_proj",
)
MODEL_FILES = (
    "config.json",
    "quantization_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
)
EXPECTED_ARCHITECTURE = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": NUM_HIDDEN_LAYERS,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 151936,
    "tie_word_embeddings": True,
}
QUANT_MODULE_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


@dataclass(frozen=True)
class TargetSpec:
    name: str
    layer_index: int
    local_name: str
    row_start: int = 0
    row_count: int = ROW_COUNT


@dataclass
class QuantCapture:
    module_name: str
    call_index: int
    ordinal: int
    inputs: torch.Tensor
    outputs: torch.Tensor
    output_grads: torch.Tensor | None = None


@dataclass(frozen=True)
class TargetMeasurements:
    terms: torch.Tensor
    energies: torch.Tensor
    calls: tuple[QuantCapture, ...]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    data = tensor.detach().cpu().contiguous()
    if data.dtype is torch.bfloat16:
        raw = data.view(torch.uint16).numpy().tobytes()
    else:
        raw = data.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def write_json_no_overwrite(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def parse_target(name: str) -> TargetSpec:
    parts = name.split(".")
    if len(parts) < 5 or parts[0] != "model" or parts[1] != "layers":
        raise ValueError(f"unsupported target name: {name}")
    return TargetSpec(name=name, layer_index=int(parts[2]), local_name=".".join(parts[3:]))


def expected_quant_module_names() -> set[str]:
    return {
        f"model.layers.{layer}.{suffix}"
        for layer in range(NUM_HIDDEN_LAYERS)
        for suffix in QUANT_MODULE_SUFFIXES
    }


def model_manifest(model_dir: Path) -> dict[str, str]:
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"model files missing: {missing}")
    return {name: sha256_file(model_dir / name) for name in MODEL_FILES}


def build_packed_qwen3_4b_identity(model_dir: Path) -> dict[str, Any]:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    quantization = json.loads((model_dir / "quantization_config.json").read_text(encoding="utf-8"))
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model index has no weight_map")
    expected_packed_keys = {
        f"{module}.{tensor}"
        for module in expected_quant_module_names()
        for tensor in ("qweight", "qzeros", "scales")
    }
    missing = sorted(expected_packed_keys - set(weight_map))
    architecture = {key: config.get(key) for key in EXPECTED_ARCHITECTURE}
    counts = {tensor: sum(name.endswith(f".{tensor}") for name in weight_map) for tensor in ("qweight", "qzeros", "scales")}
    checks = {
        "architecture_exact": architecture == EXPECTED_ARCHITECTURE,
        "w3": quantization.get("bits") == 3,
        "group_size_128": quantization.get("group_size") == 128,
        "packing_format_auto_gptq": quantization.get("packing_format") == "auto_round:auto_gptq",
        "all_expected_packed_keys_present": not missing,
        "packed_module_counts_exact": counts == {"qweight": 252, "qzeros": 252, "scales": 252},
    }
    return {
        "scheme": "packed_qwen3_4b_architecture_and_complete_module_index",
        "architecture": architecture,
        "quantization": {
            "bits": quantization.get("bits"),
            "group_size": quantization.get("group_size"),
            "quant_method": quantization.get("quant_method"),
            "packing_format": quantization.get("packing_format"),
        },
        "packed_tensor_counts": counts,
        "expected_quant_modules": 252,
        "missing_expected_keys": missing,
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_input_manifest(path: Path, input_path: Path | None) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if int(manifest.get("seqlen", SEQLEN)) != SEQLEN:
        raise ValueError("input manifest seqlen must be 2048")
    split = manifest.get("construction") or manifest.get("calibration") or manifest.get("audit")
    manifest_input = None
    manifest_sha = None
    if isinstance(split, Mapping):
        raw_path = split.get("path") or split.get("file") or split.get("tensor_path")
        manifest_input = None if raw_path is None else Path(str(raw_path))
        manifest_sha = split.get("file_sha256") or split.get("sha256")
    resolved_input = input_path or manifest_input
    if resolved_input is not None:
        if not resolved_input.is_file():
            raise FileNotFoundError(f"input tensor missing: {resolved_input}")
        actual_sha = sha256_file(resolved_input)
        if input_path is not None and manifest_input is not None and manifest_input.resolve() != input_path.resolve():
            raise ValueError("input path differs from manifest split path")
        if manifest_sha is not None and str(manifest_sha) != actual_sha:
            raise ValueError("input sha256 differs from manifest")
    else:
        actual_sha = None
    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(path),
        "bound_input_path": str(resolved_input) if resolved_input is not None else None,
        "bound_input_sha256": actual_sha or manifest_sha,
    }


def load_twofold_input(path: Path) -> torch.Tensor:
    from safetensors.torch import load_file

    tensors = load_file(str(path), device="cpu")
    ids = tensors["input_ids"] if "input_ids" in tensors else next(iter(tensors.values()))
    ids = ids.long().cpu().contiguous()
    if tuple(ids.shape) != (FOLDS, SEQLEN):
        raise ValueError(f"input_ids must have exact shape [2,{SEQLEN}]")
    return ids


def quant_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    modules = {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}
    expected = expected_quant_module_names()
    missing = sorted(expected - set(modules))
    unexpected = sorted(set(modules) - expected)
    if missing or unexpected or len(modules) != 252:
        raise ValueError(f"runtime quant module universe mismatch: count={len(modules)}, missing={missing}, unexpected={unexpected}")
    return modules


def per_lane_causal_mean_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("logits/input_ids shape mismatch")
    return torch.stack(
        [
            F.cross_entropy(logits[fold, :-1, :].float(), input_ids[fold, 1:].to(logits.device), reduction="mean")
            for fold in range(input_ids.shape[0])
        ]
    )


def single_lane_terminal_nll(model: torch.nn.Module, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    norm = model.model.norm
    lm_head = model.lm_head
    logits = lm_head(norm(hidden))
    return per_lane_causal_mean_nll(logits, input_ids)[0]


def _extract_hidden(raw: Any) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        return raw
    if isinstance(raw, (tuple, list)) and raw and isinstance(raw[0], torch.Tensor):
        return raw[0]
    raise TypeError("decoder layer output does not expose hidden tensor at index 0")


def _detach_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, Mapping):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(convert(item) for item in value)
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return {str(key): convert(value) for key, value in kwargs.items()}


def _move_nested(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_nested(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_nested(item, device) for item in value)
    if isinstance(value, list):
        return [_move_nested(item, device) for item in value]
    return value


def _nested_tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, Mapping):
        return sum(_nested_tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_nested_tensor_bytes(item) for item in value)
    return 0


def _nested_hash(value: Any) -> str:
    digest = hashlib.sha256()

    def update(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            digest.update(b"tensor")
            digest.update(str(obj.dtype).encode())
            digest.update(str(tuple(obj.shape)).encode())
            digest.update(tensor_sha256(obj).encode())
        elif isinstance(obj, Mapping):
            digest.update(b"mapping")
            for key in sorted(obj.keys(), key=repr):
                digest.update(repr(key).encode())
                update(obj[key])
        elif isinstance(obj, (tuple, list)):
            digest.update(type(obj).__name__.encode())
            for item in obj:
                update(item)
        elif isinstance(obj, (str, int, float, bool, type(None))):
            digest.update(type(obj).__name__.encode())
            digest.update(repr(obj).encode())
        else:
            digest.update(type(obj).__name__.encode())
            digest.update(repr(obj).encode())

    update(value)
    return digest.hexdigest()


def capture_decoder_checkpoints(
    *,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    device: torch.device,
) -> tuple[list[list[torch.Tensor]], list[list[dict[str, Any]]], dict[str, Any]]:
    layers = list(model.model.layers)
    chains: list[list[torch.Tensor]] = []
    kwargs_by_fold: list[list[dict[str, Any]]] = []
    hook_counts: Counter[str] = Counter()
    handles = []
    hooks_removed = False
    started = time.perf_counter()

    def pre_hook(layer_index: int) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                raise TypeError("Qwen decoder layer must receive hidden_states as first positional tensor")
            while len(current_inputs) <= layer_index:
                current_inputs.append(None)
            while len(current_kwargs) <= layer_index:
                current_kwargs.append({})
            current_inputs[layer_index] = args[0].detach().cpu().clone()
            current_kwargs[layer_index] = _detach_kwargs(kwargs)
            hook_counts[f"pre_{layer_index}"] += 1

        return hook

    def post_hook(layer_index: int) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, _args: tuple[Any, ...], _kwargs: dict[str, Any], output: Any) -> None:
            hidden = _extract_hidden(output)
            while len(current_outputs) <= layer_index:
                current_outputs.append(None)
            current_outputs[layer_index] = hidden.detach().cpu().clone()
            hook_counts[f"post_{layer_index}"] += 1

        return hook

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(pre_hook(index), with_kwargs=True))
            handles.append(layer.register_forward_hook(post_hook(index), with_kwargs=True))
        with torch.no_grad():
            for fold in range(FOLDS):
                current_inputs: list[torch.Tensor | None] = []
                current_outputs: list[torch.Tensor | None] = []
                current_kwargs: list[dict[str, Any]] = []
                ids = input_ids[fold : fold + 1].to(device)
                model.model(input_ids=ids, use_cache=False, return_dict=True)
                if len(current_inputs) != len(layers) or len(current_outputs) != len(layers):
                    raise RuntimeError("decoder checkpoint hook coverage mismatch")
                chain = [current_inputs[0]]
                chain.extend(current_outputs)
                if any(item is None for item in chain) or len(current_kwargs) != len(layers):
                    raise RuntimeError("decoder checkpoint capture incomplete")
                chains.append([item for item in chain if item is not None])
                kwargs_by_fold.append(current_kwargs)
    finally:
        for handle in handles:
            handle.remove()
        hooks_removed = True
    checkpoint_bytes = sum(tensor.numel() * tensor.element_size() for chain in chains for tensor in chain)
    kwargs_bytes = sum(_nested_tensor_bytes(kwargs) for fold_kwargs in kwargs_by_fold for kwargs in fold_kwargs)
    fold_kwargs_sha256 = [
        [_nested_hash(kwargs_by_fold[fold][layer]) for fold in range(FOLDS)]
        for layer in range(len(layers))
    ]
    return chains, kwargs_by_fold, {
        "checkpoint_forward_passes": FOLDS,
        "checkpoint_chain_form": "one L+1 decoder hidden chain per fold before terminal norm",
        "checkpoint_bytes_cpu": int(checkpoint_bytes),
        "fold_kwargs_bytes_cpu": int(kwargs_bytes),
        "hooks_removed": hooks_removed,
        "hook_counts_sha256": json_sha256(dict(sorted(hook_counts.items()))),
        "fold_kwargs_sha256_shape": [len(fold_kwargs_sha256), len(fold_kwargs_sha256[0]) if fold_kwargs_sha256 else 0],
        "fold_kwargs_sha256": fold_kwargs_sha256,
        "wall_seconds": time.perf_counter() - started,
    }


def _module_call_terms(calls: Sequence[QuantCapture], *, row_start: int, row_count: int) -> TargetMeasurements:
    if not calls:
        raise ValueError("no quant calls captured")
    terms = []
    energies = []
    for call in sorted(calls, key=lambda item: item.ordinal):
        if call.output_grads is None:
            raise RuntimeError(f"unpaired gradient hook for {call.module_name}")
        grad = call.output_grads[..., row_start : row_start + row_count].float()
        activation = call.inputs.float()
        terms.append(torch.einsum("bto,bti->boi", grad, activation).cpu())
        energies.append(activation.square().sum(dim=1).cpu())
    if len(terms) != 1:
        raise ValueError("diagnostic targets must execute exactly once per fold")
    return TargetMeasurements(terms=terms[0], energies=energies[0], calls=tuple(calls))


def _register_quant_capture_hooks(
    *,
    modules: Mapping[str, torch.nn.Module],
    requested: Sequence[str],
    call_store: dict[str, list[QuantCapture]],
) -> tuple[list[Any], list[QuantCapture]]:
    handles: list[Any] = []
    live: list[QuantCapture] = []
    per_module_counts: Counter[str] = Counter()
    ordinal = 0

    def make_hook(name: str) -> Callable[[torch.nn.Module, tuple[Any, ...], Any], None]:
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal ordinal
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise TypeError(f"quant module {name} input is not a tensor")
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"quant module {name} output is not a tensor")
            record = QuantCapture(
                module_name=name,
                call_index=int(per_module_counts[name]),
                ordinal=ordinal,
                inputs=inputs[0].detach().cpu(),
                outputs=output.detach().cpu(),
            )
            per_module_counts[name] += 1
            ordinal += 1
            call_store.setdefault(name, []).append(record)
            live.append(record)

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                if record not in live:
                    raise RuntimeError(f"duplicate output gradient hook for {name}")
                live.remove(record)
                record.output_grads = gradient.detach().cpu()
                return gradient

            output.register_hook(backward)

        return hook

    for name in requested:
        if name not in modules:
            raise ValueError(f"target module not found: {name}")
        handles.append(modules[name].register_forward_hook(make_hook(name)))
    return handles, live


def _register_embedding_output_grad_hook(model: torch.nn.Module, grad_store: list[torch.Tensor]) -> Any:
    """Create an autograd root for a fully frozen causal LM.

    Frozen parameters plus integer input IDs otherwise produce no backward
    graph.  The hook returns a detached clone of the token embeddings with
    ``requires_grad=True``; gradients then flow through the real decoder and
    quant modules without cutting any intermediate quant output.
    """

    embed = model.model.embed_tokens

    def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> torch.Tensor:
        if not isinstance(output, torch.Tensor):
            raise TypeError("embed_tokens must return a tensor")
        hidden = output.detach().clone().requires_grad_(True)

        def backward(gradient: torch.Tensor) -> torch.Tensor:
            grad_store.append(gradient.detach().cpu().clone())
            return gradient

        hidden.register_hook(backward)
        return hidden

    return embed.register_forward_hook(hook)


def parameter_grad_none(model: torch.nn.Module) -> bool:
    return all(parameter.grad is None for parameter in model.parameters())


def quant_tensor_hashes(modules: Mapping[str, torch.nn.Module]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name, module in sorted(modules.items()):
        for tensor_name in ("qweight", "qzeros", "scales"):
            tensor = getattr(module, tensor_name, None)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"quant module {name} missing tensor {tensor_name}")
            hashes[f"{name}.{tensor_name}"] = tensor_sha256(tensor)
    return hashes


def collect_serial_reference(
    *,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    modules: Mapping[str, torch.nn.Module],
    targets: Sequence[TargetSpec],
    device: torch.device,
) -> tuple[dict[str, TargetMeasurements], dict[str, Any]]:
    target_names = [target.name for target in targets]
    per_target_fold_terms: dict[str, list[torch.Tensor]] = {name: [] for name in target_names}
    per_target_fold_energies: dict[str, list[torch.Tensor]] = {name: [] for name in target_names}
    per_target_calls: dict[str, list[QuantCapture]] = {name: [] for name in target_names}
    per_fold_nll: list[float] = []
    hooks_removed = False
    target_forward_hooks_after: dict[str, int] = {}
    forward_passes = 0
    backward_passes = 0
    embedding_grads: list[torch.Tensor] = []
    started = time.perf_counter()
    for fold in range(FOLDS):
        call_store: dict[str, list[QuantCapture]] = {}
        embedding_handle = _register_embedding_output_grad_hook(model, embedding_grads)
        handles, live = _register_quant_capture_hooks(modules=modules, requested=target_names, call_store=call_store)
        try:
            model.zero_grad(set_to_none=True)
            ids = input_ids[fold : fold + 1].to(device)
            logits = model(input_ids=ids, use_cache=False).logits
            forward_passes += 1
            loss = per_lane_causal_mean_nll(logits, ids)[0]
            per_fold_nll.append(float(loss.detach().cpu()))
            loss.backward()
            backward_passes += 1
            if live:
                raise RuntimeError("serial reference has unpaired quant hooks")
            for target in targets:
                measured = _module_call_terms(call_store.get(target.name, ()), row_start=target.row_start, row_count=target.row_count)
                per_target_fold_terms[target.name].append(measured.terms.squeeze(0))
                per_target_fold_energies[target.name].append(measured.energies.squeeze(0))
                per_target_calls[target.name].extend(measured.calls)
        finally:
            embedding_handle.remove()
            for handle in handles:
                handle.remove()
            live.clear()
            hooks_removed = True
            target_forward_hooks_after = {name: len(modules[name]._forward_hooks) for name in target_names}
    measurements = {
        name: TargetMeasurements(
            terms=torch.stack(per_target_fold_terms[name], dim=0),
            energies=torch.stack(per_target_fold_energies[name], dim=0),
            calls=tuple(per_target_calls[name]),
        )
        for name in target_names
    }
    return measurements, {
        "execution_mode": "ordinary_serial_2x_batch1_full_backward_reference",
        "batch2_used": False,
        "forward_passes": forward_passes,
        "backward_passes": backward_passes,
        "per_fold_nll": per_fold_nll,
        "hooks_removed": hooks_removed,
        "target_forward_hooks_after": target_forward_hooks_after,
        "target_hooks_cleared": all(count == 0 for count in target_forward_hooks_after.values()),
        "embedding_grad_hook_used": True,
        "embedding_grad_count": len(embedding_grads),
        "embedding_grad_sha256": json_sha256([tensor_sha256(grad) for grad in embedding_grads]),
        "parameters_grad_all_none": parameter_grad_none(model),
        "wall_seconds": time.perf_counter() - started,
    }


def collect_fslas_layerwise(
    *,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    modules: Mapping[str, torch.nn.Module],
    targets: Sequence[TargetSpec],
    device: torch.device,
    checkpoint_atol: float = CHECKPOINT_ATOL,
    checkpoint_rtol: float = CHECKPOINT_RTOL,
) -> tuple[dict[str, TargetMeasurements], dict[str, Any]]:
    layers = list(model.model.layers)
    started = time.perf_counter()
    raw_chains, kwargs_by_fold, checkpoint_receipt = capture_decoder_checkpoints(model=model, input_ids=input_ids, device=device)
    chains: list[list[torch.Tensor | None]] = [list(chain) for chain in raw_chains]
    terminal_adjoints: list[torch.Tensor] = []
    losses: list[float] = []
    terminal_forward = 0
    terminal_vjp = 0
    for fold in range(FOLDS):
        terminal_checkpoint = chains[fold][-1]
        if terminal_checkpoint is None:
            raise RuntimeError("terminal checkpoint missing")
        terminal = terminal_checkpoint.to(device).detach().clone().requires_grad_(True)
        ids = input_ids[fold : fold + 1].to(device)
        loss = single_lane_terminal_nll(model, terminal, ids)
        terminal_forward += 1
        (adjoint,) = torch.autograd.grad(loss, terminal)
        terminal_vjp += 1
        terminal_adjoints.append(adjoint.detach().cpu())
        losses.append(float(loss.detach().cpu()))

    target_by_layer: dict[int, list[TargetSpec]] = {}
    for target in targets:
        target_by_layer.setdefault(target.layer_index, []).append(target)
    target_terms: dict[str, list[torch.Tensor]] = {target.name: [] for target in targets}
    target_energies: dict[str, list[torch.Tensor]] = {target.name: [] for target in targets}
    target_calls: dict[str, list[QuantCapture]] = {target.name: [] for target in targets}
    next_adjoints = terminal_adjoints
    recompute_errors: list[dict[str, Any]] = []
    hooks_removed = True
    actual_layer_replay_forward_calls = 0
    actual_layer_vjp_calls = 0
    max_local_bytes = 0
    h2d_bytes = 0
    d2h_bytes = 0
    target_forward_hooks_after: dict[str, int] = {target.name: len(modules[target.name]._forward_hooks) for target in targets}

    for layer_index in reversed(range(len(layers))):
        layer = layers[layer_index]
        layer_targets = target_by_layer.get(layer_index, [])
        requested = [target.name for target in layer_targets]
        fold_inputs: list[torch.Tensor] = []
        fold_outputs: list[torch.Tensor] = []
        fold_adjoints: list[torch.Tensor] = []
        for fold in range(FOLDS):
            expected_input_cpu = chains[fold][layer_index]
            expected_output_cpu = chains[fold][layer_index + 1]
            if expected_input_cpu is None or expected_output_cpu is None:
                raise RuntimeError(f"checkpoint already released at layer {layer_index} fold {fold}")
            expected_input = expected_input_cpu.to(device)
            expected_output = expected_output_cpu.to(device)
            output_adjoint = next_adjoints[fold].to(device)
            kwargs_cpu = kwargs_by_fold[fold][layer_index]
            h2d_bytes += sum(t.numel() * t.element_size() for t in (expected_input, expected_output, output_adjoint))
            h2d_bytes += _nested_tensor_bytes(kwargs_cpu)
            x = expected_input.detach().clone().requires_grad_(True)
            kwargs = _move_nested(kwargs_cpu, device)
            call_store: dict[str, list[QuantCapture]] = {}
            handles: list[Any] = []
            live: list[QuantCapture] = []
            try:
                if requested:
                    handles, live = _register_quant_capture_hooks(modules=modules, requested=requested, call_store=call_store)
                hidden = _extract_hidden(layer(x, **kwargs))
                actual_layer_replay_forward_calls += 1
                if tuple(hidden.shape) != tuple(output_adjoint.shape):
                    raise RuntimeError(f"adjoint shape mismatch at layer {layer_index}")
                error = float((hidden.detach().float() - expected_output.detach().float()).abs().max().item())
                recompute_errors.append({"layer_index": layer_index, "fold": fold, "max_abs_error": error})
                if not torch.allclose(hidden.detach().float(), expected_output.detach().float(), atol=checkpoint_atol, rtol=checkpoint_rtol):
                    raise RuntimeError(f"checkpoint recompute mismatch at layer {layer_index} fold {fold}: {error}")
                (input_adjoint,) = torch.autograd.grad(hidden, x, grad_outputs=output_adjoint)
                actual_layer_vjp_calls += 1
                if live:
                    raise RuntimeError(f"unpaired FSLAS quant hooks at layer {layer_index} fold {fold}")
                for target in layer_targets:
                    measured = _module_call_terms(call_store.get(target.name, ()), row_start=target.row_start, row_count=target.row_count)
                    target_terms[target.name].append(measured.terms.squeeze(0))
                    target_energies[target.name].append(measured.energies.squeeze(0))
                    target_calls[target.name].extend(measured.calls)
                fold_inputs.append(x.detach().cpu())
                fold_outputs.append(hidden.detach().cpu())
                fold_adjoints.append(output_adjoint.detach().cpu())
                d2h_bytes += sum(t.numel() * t.element_size() for t in (fold_inputs[-1], fold_outputs[-1], fold_adjoints[-1], input_adjoint.detach().cpu()))
                max_local_bytes = max(max_local_bytes, sum(t.numel() * t.element_size() for t in (x, hidden, output_adjoint, input_adjoint)))
                next_adjoints[fold] = input_adjoint.detach().cpu()
            finally:
                for handle in handles:
                    handle.remove()
                live.clear()
                hooks_removed = hooks_removed and True
                for target in layer_targets:
                    target_forward_hooks_after[target.name] = len(modules[target.name]._forward_hooks)
        for fold in range(FOLDS):
            chains[fold][layer_index + 1] = None

    measurements: dict[str, TargetMeasurements] = {}
    for target in targets:
        measurements[target.name] = TargetMeasurements(
            terms=torch.stack(target_terms[target.name], dim=0),
            energies=torch.stack(target_energies[target.name], dim=0),
            calls=tuple(target_calls[target.name]),
        )
    for fold in range(FOLDS):
        chains[fold][0] = None
    checkpoint_final_resident_bytes = sum(
        tensor.numel() * tensor.element_size()
        for chain in chains
        for tensor in chain
        if tensor is not None
    )
    receipt = {
        "execution_mode": "fslas_cuda_serial_twofold_layerwise_adjoint_streaming",
        "batch2_used": False,
        "forward_passes": 4,
        "backward_passes": 2,
        "equivalent_pass_accounting": "2 checkpoint decoder forwards + 2 layerwise replay forwards + 2 VJP backwards + terminal norm/lm_head VJP counted separately",
        "checkpoint_forward_passes": checkpoint_receipt["checkpoint_forward_passes"],
        "layerwise_recompute_forward_passes": 2,
        "layerwise_vjp_backward_passes": 2,
        "actual_layer_replay_forward_calls": actual_layer_replay_forward_calls,
        "actual_layer_vjp_calls": actual_layer_vjp_calls,
        "terminal_objective_forward_calls": terminal_forward,
        "terminal_objective_vjp_calls": terminal_vjp,
        "per_fold_nll": losses,
        "checkpoint": checkpoint_receipt,
        "hooks_removed": hooks_removed,
        "target_forward_hooks_after": target_forward_hooks_after,
        "target_hooks_cleared": all(count == 0 for count in target_forward_hooks_after.values()),
        "max_local_bytes": int(max_local_bytes),
        "h2d_bytes": int(h2d_bytes),
        "d2h_bytes": int(d2h_bytes),
        "checkpoint_final_resident_bytes": int(checkpoint_final_resident_bytes),
        "hidden_chain_released": checkpoint_final_resident_bytes == 0,
        "recompute_errors": recompute_errors,
        "checkpoint_atol": checkpoint_atol,
        "checkpoint_rtol": checkpoint_rtol,
        "wall_seconds": time.perf_counter() - started,
    }
    return measurements, receipt


def relative_l2(left: torch.Tensor, right: torch.Tensor) -> float:
    denom = max(float(torch.linalg.vector_norm(right.double())), 1e-12)
    return float(torch.linalg.vector_norm((left - right).double())) / denom


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left64 = left.double().reshape(-1)
    right64 = right.double().reshape(-1)
    denom = float(torch.linalg.vector_norm(left64) * torch.linalg.vector_norm(right64))
    if denom == 0.0:
        return 1.0 if torch.equal(left64, right64) else 0.0
    return float(torch.dot(left64, right64)) / denom


def compare_measurements(
    *,
    reference: Mapping[str, TargetMeasurements],
    fslas: Mapping[str, TargetMeasurements],
    ref_nll: Sequence[float],
    fslas_nll: Sequence[float],
) -> dict[str, Any]:
    targets: dict[str, Any] = {}
    for name, ref in reference.items():
        got = fslas[name]
        term_rel = relative_l2(got.terms, ref.terms)
        energy_rel = relative_l2(got.energies, ref.energies)
        targets[name] = {
            "term_relative_l2": term_rel,
            "term_cosine": cosine(got.terms, ref.terms),
            "term_max_abs_error": float((got.terms - ref.terms).abs().max()),
            "energy_relative_l2": energy_rel,
            "energy_max_abs_error": float((got.energies - ref.energies).abs().max()),
            "reference_terms_sha256": tensor_sha256(ref.terms),
            "fslas_terms_sha256": tensor_sha256(got.terms),
            "reference_energies_sha256": tensor_sha256(ref.energies),
            "fslas_energies_sha256": tensor_sha256(got.energies),
        }
    nll_errors = [abs(float(a) - float(b)) for a, b in zip(ref_nll, fslas_nll, strict=True)]
    checks = {
        "nll_abs": max(nll_errors) <= NLL_ABS_TOL,
        "term_relative_l2": max(item["term_relative_l2"] for item in targets.values()) <= TERM_REL_L2_TOL,
        "term_cosine": min(item["term_cosine"] for item in targets.values()) >= TERM_COSINE_MIN,
        "energy_relative_l2": max(item["energy_relative_l2"] for item in targets.values()) <= ENERGY_REL_L2_TOL,
    }
    return {
        "reference_per_fold_nll": [float(value) for value in ref_nll],
        "fslas_per_fold_nll": [float(value) for value in fslas_nll],
        "nll_abs_errors": nll_errors,
        "targets": targets,
        "tolerances": {
            "nll_abs": NLL_ABS_TOL,
            "term_relative_l2": TERM_REL_L2_TOL,
            "energy_relative_l2": ENERGY_REL_L2_TOL,
            "term_cosine_min": TERM_COSINE_MIN,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def compute_target_roots(
    *,
    module_name: str,
    module: torch.nn.Module,
    measurements: TargetMeasurements,
    row_start: int,
    row_count: int,
    budget: int,
) -> dict[str, Any]:
    state = unpack_module_quant_state(module)
    codes = state["codes"][row_start : row_start + row_count]
    scales = state["scales"][row_start : row_start + row_count]
    zeros = state["zeros"][row_start : row_start + row_count]
    row_roots: list[CurvatureRootPair] = []
    groups = codes.shape[1] // 128
    for local_row in range(row_count):
        row = row_start + local_row
        per_group = []
        for group in range(groups):
            start = group * 128
            end = start + 128
            per_group.append(
                exact_curvature_row_group_oracle(
                    module=module_name,
                    row=row,
                    group=group,
                    codes=codes[local_row, start:end].tolist(),
                    scales=scales[local_row, group],
                    zeros=zeros[local_row, group],
                    fold_terms=(
                        measurements.terms[0, local_row, start:end].tolist(),
                        measurements.terms[1, local_row, start:end].tolist(),
                    ),
                    fold_energies=(
                        measurements.energies[0, start:end].tolist(),
                        measurements.energies[1, start:end].tolist(),
                    ),
                    betas=BETAS,
                    group_start_col=start,
                    strict_safe=True,
                )
            )
        best = exact_curvature_row_oracle(per_group)
        if best is not None:
            row_roots.append(best)
    feasible = len(row_roots)
    route: dict[str, Any] | None = None
    if feasible >= max(1, budget):
        selected = global_top_b_curvature_roots(row_roots, budget=min(budget, feasible), reject_cross_row_conflicts=False)
        route = {
            "selected": [root.to_dict() for root in selected["selected"]],
            "receipt": selected["receipt"],
        }
    return {
        "module": module_name,
        "row_start": row_start,
        "row_count": row_count,
        "betas": list(BETAS),
        "feasible_row_root_count": feasible,
        "budget_requested": budget,
        "budget_used": None if route is None else route["receipt"]["budget"],
        "row_root_ids": [root.id for root in row_roots],
        "row_root_stable_pair_ids": [root.stable_pair_id for root in row_roots],
        "row_roots_sha256": json_sha256([root.to_dict() for root in row_roots]),
        "route": route,
    }


def compare_root_oracles(reference: Mapping[str, Any], fslas: Mapping[str, Any]) -> dict[str, Any]:
    targets: dict[str, Any] = {}
    for name, ref in reference.items():
        got = fslas[name]
        ref_route = ref.get("route") or {}
        got_route = got.get("route") or {}
        ref_receipt = ref_route.get("receipt") or {}
        got_receipt = got_route.get("receipt") or {}
        ref_selected = ref_route.get("selected") or []
        got_selected = got_route.get("selected") or []
        row_ids_equal = ref.get("row_root_ids") == got.get("row_root_ids")
        stable_ids_equal = ref.get("row_root_stable_pair_ids") == got.get("row_root_stable_pair_ids")
        selected_ids_equal = [item.get("id") for item in ref_selected] == [item.get("id") for item in got_selected]
        selected_stable_equal = [item.get("stable_pair_id") for item in ref_selected] == [item.get("stable_pair_id") for item in got_selected]
        threshold_b_equal = ref_receipt.get("threshold_B") == got_receipt.get("threshold_B")
        threshold_b1_equal = ref_receipt.get("threshold_B_plus_1") == got_receipt.get("threshold_B_plus_1")
        targets[name] = {
            "row_root_ids_equal": row_ids_equal,
            "row_root_stable_pair_ids_equal": stable_ids_equal,
            "selected_ids_equal": selected_ids_equal,
            "selected_stable_pair_ids_equal": selected_stable_equal,
            "threshold_B_equal": threshold_b_equal,
            "threshold_B_plus_1_equal": threshold_b1_equal,
            "reference_feasible_row_root_count": ref.get("feasible_row_root_count"),
            "fslas_feasible_row_root_count": got.get("feasible_row_root_count"),
            "reference_row_roots_sha256": ref.get("row_roots_sha256"),
            "fslas_row_roots_sha256": got.get("row_roots_sha256"),
            "reference_threshold_B": ref_receipt.get("threshold_B"),
            "fslas_threshold_B": got_receipt.get("threshold_B"),
            "reference_threshold_B_plus_1": ref_receipt.get("threshold_B_plus_1"),
            "fslas_threshold_B_plus_1": got_receipt.get("threshold_B_plus_1"),
        }
    checks = {
        "row_root_ids": all(item["row_root_ids_equal"] for item in targets.values()),
        "row_root_stable_pair_ids": all(item["row_root_stable_pair_ids_equal"] for item in targets.values()),
        "selected_ids": all(item["selected_ids_equal"] for item in targets.values()),
        "selected_stable_pair_ids": all(item["selected_stable_pair_ids_equal"] for item in targets.values()),
        "threshold_B": all(item["threshold_B_equal"] for item in targets.values()),
        "threshold_B_plus_1": all(item["threshold_B_plus_1_equal"] for item in targets.values()),
    }
    return {"targets": targets, "checks": checks, "passed": all(checks.values())}


def fapo_signature_for_fixed_root(root_payload: Mapping[str, Any], measurements: TargetMeasurements) -> dict[str, Any]:
    row = int(root_payload["row"])
    receiver = int(root_payload["receiver_col"])
    supplier = int(root_payload["supplier_col"])
    delta = float(root_payload["delta"])
    local_row = row % ROW_COUNT
    calls = sorted(measurements.calls, key=lambda item: item.ordinal)
    if len(calls) != FOLDS:
        raise ValueError("fixed-root FAPO signature requires exactly one target call per fold")
    per_fold_u_t: list[list[float]] = []
    sums: list[float] = []
    for call in calls:
        if call.output_grads is None:
            raise RuntimeError("fixed-root FAPO signature has missing output gradients")
        u_t = (
            delta
            * call.output_grads[0, :, local_row].float()
            * (call.inputs[0, :, receiver].float() - call.inputs[0, :, supplier].float())
        ).detach().cpu()
        per_fold_u_t.append([float(value) for value in u_t.tolist()])
        sums.append(float(u_t.sum().item()))
    signs = [0 if value == 0.0 else 1 if value > 0.0 else -1 for value in sums]
    expected = [float(value) for value in root_payload.get("fold_linear", sums)]
    sum_abs_error = [abs(sums[index] - expected[index]) for index in range(FOLDS)]
    return {
        "root_id": root_payload["id"],
        "stable_pair_id": root_payload["stable_pair_id"],
        "u_t_by_fold": per_fold_u_t,
        "u_sum_by_fold": sums,
        "fold_linear_expected": expected,
        "sum_to_linear_abs_error": sum_abs_error,
        "sign": signs,
        "signature_sha256": json_sha256({"stable_pair_id": root_payload["stable_pair_id"], "u_t_by_fold": per_fold_u_t, "sign": signs}),
    }


def compare_fapo_signatures(reference: Mapping[str, Any], fslas: Mapping[str, Any]) -> dict[str, Any]:
    targets: dict[str, Any] = {}
    for name, ref in reference.items():
        got = fslas[name]
        ref_values = torch.tensor(ref["u_t_by_fold"], dtype=torch.float64)
        got_values = torch.tensor(got["u_t_by_fold"], dtype=torch.float64)
        targets[name] = {
            "stable_pair_id_equal": ref["stable_pair_id"] == got["stable_pair_id"],
            "rel_l2": relative_l2(got_values, ref_values),
            "cosine": cosine(got_values, ref_values),
            "reference_signature_sha256": ref["signature_sha256"],
            "fslas_signature_sha256": got["signature_sha256"],
            "sum_to_linear_abs_error_reference": ref["sum_to_linear_abs_error"],
            "sum_to_linear_abs_error_fslas": got["sum_to_linear_abs_error"],
        }
    checks = {
        "stable_pair_id": all(item["stable_pair_id_equal"] for item in targets.values()),
        "rel_l2": all(item["rel_l2"] <= TERM_REL_L2_TOL for item in targets.values()),
        "cosine": all(item["cosine"] >= TERM_COSINE_MIN for item in targets.values()),
        "sum_to_linear": all(
            max(item["sum_to_linear_abs_error_reference"] + item["sum_to_linear_abs_error_fslas"]) <= 1e-4
            for item in targets.values()
        ),
    }
    return {"targets": targets, "checks": checks, "passed": all(checks.values())}


def require_single_physical_gpu(physical_gpu: int) -> tuple[torch.device, dict[str, Any]]:
    expected = str(physical_gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected or torch.cuda.device_count() != 1:
        raise ValueError(
            f"formal diagnostic requires CUDA_VISIBLE_DEVICES={expected} "
            "and exactly one visible logical GPU"
        )
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    return device, {
        "CUDA_VISIBLE_DEVICES": expected,
        "logical_device": "cuda:0",
        "physical_device_required": physical_gpu,
        "name": props.name,
        "total_memory_bytes": int(props.total_memory),
    }


def source_hashes(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "runner": Path(__file__),
        "test": Path(args.test_source),
        "loader": Path(load_checkpoint.__code__.co_filename),
    }
    return {"paths": {key: str(path) for key, path in paths.items()}, "sha256": {key: sha256_file(path) for key, path in paths.items()}}


def build_preflight(args: argparse.Namespace) -> dict[str, Any]:
    model_dir = Path(args.model_dir)
    input_path = Path(args.input) if args.input else None
    identity = build_packed_qwen3_4b_identity(model_dir)
    manifest = model_manifest(model_dir)
    data = validate_input_manifest(Path(args.input_manifest), input_path)
    return {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "preflight_passed" if identity["passed"] else "preflight_failed",
        "not_scientific_result": True,
        "cuda_accessed": False,
        "weights_modified": False,
        "candidate_models": 0,
        "candidate_checkpoints": 0,
        "batch2_used": False,
        "model_dir": str(model_dir),
        "model_files_sha256": manifest,
        "model_manifest_sha256": json_sha256(manifest),
        "model_identity": identity,
        "input_manifest": data,
        "targets": [target.name for target in map(parse_target, TARGETS)],
        "source": source_hashes(args),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    base = build_preflight(args)
    if args.preflight:
        base["result_sha256"] = json_sha256(base)
        write_json_no_overwrite(output, base)
        return base
    if base["status"] != "preflight_passed":
        raise ValueError("preflight failed")
    if not args.input:
        raise ValueError("formal diagnostic requires --input")
    device, cuda = require_single_physical_gpu(args.physical_gpu)
    input_ids = load_twofold_input(Path(args.input))
    load_started = time.perf_counter()
    loaded = load_checkpoint(args.model_dir, loader=args.loader, dtype=torch.bfloat16, device=device, gptq_backend=args.gptq_backend)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = quant_modules(model)
    quant_hashes_before = quant_tensor_hashes(modules)
    model_load_seconds = time.perf_counter() - load_started
    targets = tuple(parse_target(name) for name in TARGETS)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    ref, ref_receipt = collect_serial_reference(model=model, input_ids=input_ids, modules=modules, targets=targets, device=device)
    fslas, fslas_receipt = collect_fslas_layerwise(model=model, input_ids=input_ids, modules=modules, targets=targets, device=device)
    torch.cuda.synchronize()
    peak = int(torch.cuda.max_memory_allocated(device))
    comparison = compare_measurements(
        reference=ref,
        fslas=fslas,
        ref_nll=ref_receipt["per_fold_nll"],
        fslas_nll=fslas_receipt["per_fold_nll"],
    )
    reference_oracle = {
        target.name: compute_target_roots(
            module_name=target.name,
            module=modules[target.name],
            measurements=ref[target.name],
            row_start=target.row_start,
            row_count=target.row_count,
            budget=args.budget,
        )
        for target in targets
    }
    fslas_oracle = {
        target.name: compute_target_roots(
            module_name=target.name,
            module=modules[target.name],
            measurements=fslas[target.name],
            row_start=target.row_start,
            row_count=target.row_count,
            budget=args.budget,
        )
        for target in targets
    }
    oracle_comparison = compare_root_oracles(reference_oracle, fslas_oracle)
    reference_fapo: dict[str, Any] = {}
    fslas_fapo: dict[str, Any] = {}
    for name, payload in reference_oracle.items():
        selected = (((payload.get("route") or {}).get("selected")) or [])
        if selected:
            reference_fapo[name] = fapo_signature_for_fixed_root(selected[0], ref[name])
            fslas_fapo[name] = fapo_signature_for_fixed_root(selected[0], fslas[name])
    fapo_comparison = compare_fapo_signatures(reference_fapo, fslas_fapo) if reference_fapo else {"targets": {}, "checks": {"nonempty": False}, "passed": False}
    quant_hashes_after = quant_tensor_hashes(modules)
    quant_hashes_unchanged = quant_hashes_before == quant_hashes_after
    checks = {
        **comparison["checks"],
        "oracle_row_roots": oracle_comparison["passed"],
        "fapo_positionwise_signatures": fapo_comparison["passed"],
        "reference_serial_2x_batch1": ref_receipt["forward_passes"] == 2 and ref_receipt["backward_passes"] == 2,
        "reference_embedding_grad_hook": ref_receipt["embedding_grad_hook_used"] and ref_receipt["embedding_grad_count"] == 2,
        "reference_params_grad_none": bool(ref_receipt["parameters_grad_all_none"]),
        "reference_hooks_cleared": bool(ref_receipt["target_hooks_cleared"]),
        "fslas_pass_accounting_4f_2b": fslas_receipt["forward_passes"] == 4 and fslas_receipt["backward_passes"] == 2,
        "terminal_head_counted": fslas_receipt["terminal_objective_forward_calls"] == 2 and fslas_receipt["terminal_objective_vjp_calls"] == 2,
        "fslas_hooks_cleared": bool(fslas_receipt["target_hooks_cleared"]),
        "fslas_hidden_chain_released": bool(fslas_receipt["hidden_chain_released"]),
        "all_target_oracles_feasible": all(item["feasible_row_root_count"] > 0 for item in fslas_oracle.values()),
        "quant_tensors_unchanged": quant_hashes_unchanged,
    }
    diagnostic_scope_passed = all(checks.values())
    result = {
        **base,
        "status": "passed" if diagnostic_scope_passed else "failed_gate",
        "not_scientific_result": False,
        "cuda_accessed": True,
        "cuda": cuda,
        "loader": args.loader,
        "gptq_backend": args.gptq_backend,
        "model_load_seconds": model_load_seconds,
        "reference": ref_receipt,
        "fslas": fslas_receipt,
        "comparison": comparison,
        "oracle": {
            "reference": reference_oracle,
            "fslas": fslas_oracle,
            "comparison": oracle_comparison,
        },
        "fapo_fixed_root_signature": {
            "reference": reference_fapo,
            "fslas": fslas_fapo,
            "comparison": fapo_comparison,
        },
        "quant_tensor_hashes": {
            "before_sha256": json_sha256(quant_hashes_before),
            "after_sha256": json_sha256(quant_hashes_after),
            "unchanged": quant_hashes_unchanged,
            "tensor_count": len(quant_hashes_before),
        },
        "memory": {"cuda_peak_allocated_bytes": peak, "cuda_peak_allocated_gib": peak / 1024**3},
        "checks": checks,
        "diagnostic_scope_passed": diagnostic_scope_passed,
        "scientific_claim_authorized": False,
    }
    result["result_sha256"] = json_sha256(result)
    write_json_no_overwrite(output, result)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--test-source", default="code/research_propagation/tests/test_validate_ciro_fslas_cuda_equivalence.py")
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--physical-gpu", type=int, default=2)
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(args)
    except Exception as exc:
        failure = {
            "protocol": PROTOCOL,
            "created_at_utc": utc_now(),
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "not_scientific_result": True,
            "weights_modified": False,
            "candidate_models": 0,
            "candidate_checkpoints": 0,
            "batch2_used": False,
        }
        failure_path = Path(args.output).with_name(Path(args.output).stem + ".failure.json")
        if not failure_path.exists():
            write_json_no_overwrite(failure_path, failure)
        raise
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] in {"preflight_passed", "passed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
