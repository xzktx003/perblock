#!/usr/bin/env python3
"""Export TCAP-synthesized AutoRound block edits into GPTQ checkpoint tensors.

The helper intentionally reuses AutoRound's vendored AutoGPTQ/GPTQ reference
``QuantLinear`` packer.  It does not implement a private W3 bit packer.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from auto_round.export.utils import get_autogptq_packing_qlinear


_PATCH_SHARD = "model-tcap-synth-patch.safetensors"
_INDEX_NAME = "model.safetensors.index.json"


class _AnchorStore:
    """Small random-access reader for indexed or single-file safetensors roots."""

    def __init__(self, root: Path, stack: ExitStack) -> None:
        self.root = root.resolve()
        self.index_path = self.root / _INDEX_NAME
        self.index: dict[str, Any] | None
        if self.index_path.is_file():
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
            raw_map = self.index.get("weight_map")
            if not isinstance(raw_map, dict) or not raw_map:
                raise ValueError(f"invalid safetensors index: {self.index_path}")
            self.weight_map = {str(key): str(value) for key, value in raw_map.items()}
        else:
            single = self.root / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"no safetensors checkpoint under {self.root}")
            handle = stack.enter_context(safe_open(single, framework="pt", device="cpu"))
            self.index = None
            self.weight_map = {str(key): single.name for key in handle.keys()}
        self._stack = stack
        self._handles: dict[str, Any] = {}

    def handle(self, filename: str) -> Any:
        if filename not in self._handles:
            path = self.root / filename
            if not path.is_file():
                raise FileNotFoundError(f"checkpoint shard is missing: {path}")
            self._handles[filename] = self._stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
        return self._handles[filename]

    def tensor(self, key: str) -> torch.Tensor:
        try:
            filename = self.weight_map[key]
        except KeyError as exc:
            raise KeyError(f"anchor checkpoint has no tensor {key!r}") from exc
        return self.handle(filename).get_tensor(key)


def _clone_for_qdq(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return value


def _is_wrapped_linear(module: torch.nn.Module) -> bool:
    return (
        hasattr(module, "_qdq_weight")
        and hasattr(module, "orig_layer")
        and isinstance(getattr(module, "params", None), dict)
        and "value" in module.params
    )


def _as_linear_for_packing(weight: torch.Tensor, bias: torch.Tensor | None) -> torch.nn.Linear:
    if weight.ndim != 2:
        raise ValueError(f"only rank-2 linear weights are supported, got shape {tuple(weight.shape)}")
    linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    linear.weight.data.copy_(weight.detach().to(dtype=linear.weight.dtype, device="cpu"))
    if bias is not None:
        if bias.ndim != 1 or bias.numel() != weight.shape[0]:
            raise ValueError(
                f"bias shape {tuple(bias.shape)} is incompatible with weight shape {tuple(weight.shape)}"
            )
        linear.bias.data.copy_(bias.detach().to(dtype=linear.bias.dtype, device="cpu"))
    return linear


def _normalise_scale_zero(
    scale: torch.Tensor | Any,
    zero: torch.Tensor | int | float | Any,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor | int]:
    groups = (in_features + group_size - 1) // group_size
    if not isinstance(scale, torch.Tensor):
        raise ValueError("WrapperLinearV2 _qdq_weight must return a tensor scale for W3/G128 export")
    if scale.numel() == out_features * groups:
        scale = scale.reshape(out_features, groups)
    if scale.shape != (out_features, groups):
        raise ValueError(
            f"scale shape {tuple(scale.shape)} must be {(out_features, groups)}"
        )
    scale = scale.detach().to(device="cpu", dtype=torch.float32).contiguous()

    if isinstance(zero, torch.Tensor):
        if zero.ndim == 1:
            if zero.numel() != out_features * groups:
                raise ValueError(
                    f"zero point has {zero.numel()} values, expected {out_features * groups}"
                )
            zero = zero.reshape(out_features, groups)
        if zero.shape != (out_features, groups):
            raise ValueError(
                f"zero-point shape {tuple(zero.shape)} must be {(out_features, groups)}"
            )
        zero = zero.detach().to(device="cpu", dtype=torch.float32).contiguous()
    elif isinstance(zero, (int, float)):
        zero = int(zero)
    else:
        raise ValueError("WrapperLinearV2 _qdq_weight must return tensor or scalar zero points")
    return scale, zero


def _pack_one_wrapper(
    wrapper: torch.nn.Module,
    *,
    packing_backend: str,
) -> dict[str, torch.Tensor]:
    orig_layer = wrapper.orig_layer
    bits = int(getattr(orig_layer, "bits", -1))
    group_size = int(getattr(orig_layer, "group_size", -1))
    if bits != 3 or group_size != 128:
        raise ValueError(f"only W3/G128 wrappers are supported, got bits={bits}, group_size={group_size}")
    if not hasattr(orig_layer, "weight"):
        raise ValueError("wrapped orig_layer must expose a weight tensor")

    value = _clone_for_qdq(wrapper.params["value"])
    min_scale = _clone_for_qdq(getattr(wrapper, "min_scale", wrapper.params.get("min_scale", None)))
    max_scale = _clone_for_qdq(getattr(wrapper, "max_scale", wrapper.params.get("max_scale", None)))
    if min_scale is None or max_scale is None:
        raise ValueError("wrapped module must expose min_scale and max_scale tensors")

    with torch.no_grad():
        qdq_weight, scale, zero = wrapper._qdq_weight(value, min_scale, max_scale)
    if qdq_weight is None:
        raise ValueError("WrapperLinearV2 _qdq_weight returned no weight")
    qdq_weight = qdq_weight.detach().to(device="cpu")
    if qdq_weight.ndim != 2:
        raise ValueError(f"only linear W3 tensors are supported, got shape {tuple(qdq_weight.shape)}")
    out_features, in_features = qdq_weight.shape
    if in_features % 32 != 0 or out_features % 32 != 0:
        raise ValueError(
            "AutoGPTQ W3 packing requires in_features and out_features divisible by 32; "
            f"got {(in_features, out_features)}"
        )
    scale, zero = _normalise_scale_zero(
        scale,
        zero,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
    )

    bias = getattr(orig_layer, "bias", None)
    linear = _as_linear_for_packing(qdq_weight, bias if isinstance(bias, torch.Tensor) else None)
    backend = "auto_gptq:cuda" if packing_backend == "auto_gptq" else packing_backend
    QuantLinear = get_autogptq_packing_qlinear(
        backend,
        bits=bits,
        group_size=group_size,
        sym=bool(getattr(orig_layer, "sym", False)),
    )
    packed = QuantLinear(bits, group_size, in_features, out_features, linear.bias is not None, g_idx=True)
    packed.to("cpu")
    packed.pack(linear, scale, zero, None, device="cpu")
    return {
        "qweight": packed.qweight.detach().cpu().contiguous(),
        "qzeros": packed.qzeros.detach().cpu().contiguous(),
        "scales": packed.scales.detach().cpu().contiguous(),
    }


def pack_wrapped_block_tensors(
    block: torch.nn.Module,
    block_index: int,
    *,
    packing_backend: str = "auto_gptq",
) -> dict[str, torch.Tensor]:
    """Pack W3/G128 AutoRound ``WrapperLinearV2`` modules in one block.

    Returned keys match GPTQ checkpoint tensor names, e.g.
    ``model.layers.12.self_attn.q_proj.qweight``.  The function uses cloned
    tuning tensors when calling ``_qdq_weight`` so the source wrapper's learned
    parameters/min-max tensors are not clamped or otherwise mutated by export.
    """

    if int(block_index) < 0:
        raise ValueError("block_index must be non-negative")
    tensors: dict[str, torch.Tensor] = {}
    for module_name, module in block.named_modules():
        if not module_name:
            continue
        if not _is_wrapped_linear(module):
            continue
        packed = _pack_one_wrapper(module, packing_backend=packing_backend)
        prefix = f"model.layers.{int(block_index)}.{module_name}"
        for suffix, tensor in packed.items():
            key = f"{prefix}.{suffix}"
            if key in tensors:
                raise ValueError(f"duplicate packed tensor key: {key}")
            tensors[key] = tensor
    if not tensors:
        raise ValueError("block contains no supported AutoRound wrapped W3/G128 linear modules")
    return tensors


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_anchor_tree(anchor_root: Path, temp_root: Path) -> None:
    for src in anchor_root.rglob("*"):
        rel = src.relative_to(anchor_root)
        dst = temp_root / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(src, dst)
        elif src.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            target = os.readlink(src)
            os.symlink(target, dst)


def materialize_patched_anchor(
    anchor_root: str | Path,
    output_root: str | Path,
    packed_tensors: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Create a loadable checkpoint overlaying selected packed tensors.

    The anchor directory is hardlinked into ``output_root`` (copy fallback), the
    replacements are written into one private safetensors shard, and only the
    output checkpoint's index is rewritten to point selected keys at that shard.
    """

    anchor_root = Path(anchor_root).resolve()
    output_root = Path(output_root).resolve()
    if not anchor_root.is_dir():
        raise FileNotFoundError(f"anchor checkpoint directory does not exist: {anchor_root}")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output checkpoint: {output_root}")
    if output_root == anchor_root:
        raise ValueError("output_root must differ from anchor_root")
    # An empty patch is a valid, deployable null arm: the selector rejected
    # every candidate and the unchanged anchor is the selected checkpoint.
    # ``safetensors`` can represent an empty shard, so preserving the same
    # output/index schema keeps downstream loaders and audit tooling uniform.

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent))
    try:
        with ExitStack() as stack:
            anchor = _AnchorStore(anchor_root, stack)
            validated: dict[str, torch.Tensor] = {}
            replaced_payload_bytes = 0
            for key, tensor in sorted(packed_tensors.items()):
                if not isinstance(key, str) or not key:
                    raise ValueError("packed tensor keys must be non-empty strings")
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"packed tensor {key!r} is not a torch.Tensor")
                anchor_tensor = anchor.tensor(key)
                if tuple(tensor.shape) != tuple(anchor_tensor.shape):
                    raise ValueError(
                        f"shape mismatch for {key}: patch {tuple(tensor.shape)} vs "
                        f"anchor {tuple(anchor_tensor.shape)}"
                    )
                if tensor.dtype != anchor_tensor.dtype:
                    raise ValueError(f"dtype mismatch for {key}: patch {tensor.dtype} vs anchor {anchor_tensor.dtype}")
                validated[key] = tensor.detach().cpu().contiguous()
                replaced_payload_bytes += tensor.numel() * tensor.element_size()

            _copy_anchor_tree(anchor_root, temp_root)
            patch_path = temp_root / _PATCH_SHARD
            if patch_path.exists():
                raise FileExistsError(f"private patch shard already exists in copied anchor: {_PATCH_SHARD}")
            save_file(validated, patch_path, metadata={"format": "pt"})

            if anchor.index is None:
                index_payload: dict[str, Any] = {
                    "metadata": {},
                    "weight_map": dict(anchor.weight_map),
                }
            else:
                index_payload = dict(anchor.index)
                index_payload["metadata"] = dict(index_payload.get("metadata") or {})
                index_payload["weight_map"] = dict(anchor.weight_map)
            for key in validated:
                index_payload["weight_map"][key] = _PATCH_SHARD
            total_size = 0
            for key, filename in index_payload["weight_map"].items():
                if filename == _PATCH_SHARD:
                    tensor = validated[key]
                else:
                    tensor = anchor.tensor(key)
                total_size += tensor.numel() * tensor.element_size()
            index_payload["metadata"]["total_size"] = total_size
            output_index_path = temp_root / _INDEX_NAME
            # The copied anchor tree may contain hardlinks.  Rewriting a
            # hardlinked index in-place would mutate the anchor inode, so break
            # the link before writing the private output mapping.
            output_index_path.unlink(missing_ok=True)
            output_index_path.write_text(
                json.dumps(index_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        temp_root.rename(output_root)
        return {
            "anchor": str(anchor_root),
            "output": str(output_root),
            "patch_shard": _PATCH_SHARD,
            "index": _INDEX_NAME,
            "replaced_tensors": len(packed_tensors),
            "replaced_payload_bytes": replaced_payload_bytes,
            "source_anchor_mutated": False,
        }
    except BaseException:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise
