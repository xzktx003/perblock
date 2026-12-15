#!/usr/bin/env python3
"""Materialize certified block substitutions in a standard GPTQ checkpoint."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch


@dataclass(frozen=True)
class PackingSpec:
    """Zero-point convention used by an AutoRound packed checkpoint."""

    bits: int
    group_size: int
    packing_format: str
    zero_point_offset: int


_ZERO_POINT_OFFSETS = {
    "auto_round": 0,
    "auto_round:auto_gptq": 1,
}


class TensorStore:
    """Random-access reader for indexed or single-file safetensors checkpoints."""

    def __init__(self, root: Path, stack: ExitStack) -> None:
        self.root = root.resolve()
        index_path = self.root / "model.safetensors.index.json"
        if index_path.is_file():
            self.index = json.loads(index_path.read_text(encoding="utf-8"))
            raw_map = self.index.get("weight_map")
            if not isinstance(raw_map, dict) or not raw_map:
                raise ValueError(f"invalid checkpoint index: {index_path}")
            self.weight_map = {str(key): str(value) for key, value in raw_map.items()}
        else:
            single = self.root / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"no safetensors checkpoint under {self.root}")
            handle = stack.enter_context(safe_open(single, framework="pt", device="cpu"))
            self.weight_map = {name: single.name for name in handle.keys()}
            self.index = None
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

    def tensor(self, name: str):
        try:
            filename = self.weight_map[name]
        except KeyError as exc:
            raise KeyError(f"checkpoint {self.root} has no tensor {name!r}") from exc
        return self.handle(filename).get_tensor(name)


def _accepted_blocks(selection_path: Path) -> tuple[list[int], dict[str, Any]]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    raw_blocks = selection.get("accepted_blocks")
    if not isinstance(raw_blocks, list):
        raise ValueError("selection manifest must contain an accepted_blocks list")
    blocks = [int(index) for index in raw_blocks]
    if len(set(blocks)) != len(blocks) or any(index < 0 for index in blocks):
        raise ValueError("accepted block indices must be unique and non-negative")
    return sorted(blocks), selection


def _packing_spec(root: Path) -> PackingSpec | None:
    path = root / "quantization_config.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    packing_format = str(config.get("packing_format", ""))
    if (not packing_format and config.get('quant_method') == 'gptq'
            and config.get('provider') == 'auto-round'
            and not config.get('desc_act', False)
            and config.get('checkpoint_format', 'gptq') == 'gptq'):
        # Local AutoRound GPTQ-v1 exporter: qzeros stores real zero minus one.
        # Only this known provider/layout is admitted, not arbitrary GPTQ files.
        packing_format = 'auto_round:auto_gptq'
    if packing_format not in _ZERO_POINT_OFFSETS:
        raise ValueError(
            f"unsupported packing format {packing_format!r} in {path}; "
            f"supported formats are {sorted(_ZERO_POINT_OFFSETS)}"
        )
    return PackingSpec(
        bits=int(config["bits"]),
        group_size=int(config["group_size"]),
        packing_format=packing_format,
        zero_point_offset=_ZERO_POINT_OFFSETS[packing_format],
    )


def _unpack_zero_codes(qzeros: torch.Tensor, *, bits: int, out_features: int) -> torch.Tensor:
    """Decode little-endian bit-packed zero codes without applying a format offset."""

    if qzeros.ndim != 2 or qzeros.dtype != torch.int32:
        raise ValueError("qzeros must be a rank-2 int32 tensor")
    if bits not in {2, 3, 4, 8}:
        raise ValueError(f"unsupported zero-point width: {bits}")
    positions = torch.arange(out_features, dtype=torch.int64) * bits
    word_indices = torch.div(positions, 32, rounding_mode="floor")
    shifts = positions.remainder(32)
    if int(word_indices[-1]) >= qzeros.shape[1]:
        raise ValueError("qzeros tensor is too short for the scale tensor")

    words = qzeros.to(torch.int64).bitwise_and(0xFFFFFFFF)
    mask = (1 << bits) - 1
    codes = torch.bitwise_right_shift(words[:, word_indices], shifts).bitwise_and(mask)
    crosses = shifts + bits > 32
    if torch.any(crosses):
        next_indices = word_indices[crosses] + 1
        if int(next_indices[-1]) >= qzeros.shape[1]:
            raise ValueError("cross-word zero code exceeds qzeros tensor")
        high = torch.bitwise_left_shift(
            words[:, next_indices], 32 - shifts[crosses]
        )
        codes[:, crosses] = torch.bitwise_or(codes[:, crosses], high).bitwise_and(mask)
    return codes


def _pack_zero_codes(codes: torch.Tensor, *, bits: int, packed_words: int) -> torch.Tensor:
    """Encode zero codes using the AutoRound/GPTQ little-endian word layout."""

    if codes.ndim != 2:
        raise ValueError("zero codes must be rank 2")
    mask = (1 << bits) - 1
    codes = codes.to(torch.int64)
    if torch.any(codes < 0) or torch.any(codes > mask):
        raise ValueError(f"zero code cannot be represented in {bits} bits")

    positions = torch.arange(codes.shape[1], dtype=torch.int64) * bits
    word_indices = torch.div(positions, 32, rounding_mode="floor")
    shifts = positions.remainder(32)
    if int(word_indices[-1]) >= packed_words:
        raise ValueError("packed qzeros shape is too short for zero codes")

    packed = torch.zeros((codes.shape[0], packed_words), dtype=torch.int64)
    low = torch.bitwise_left_shift(codes, shifts).bitwise_and(0xFFFFFFFF)
    packed.index_add_(1, word_indices, low)
    crosses = shifts + bits > 32
    if torch.any(crosses):
        next_indices = word_indices[crosses] + 1
        if int(next_indices[-1]) >= packed_words:
            raise ValueError("cross-word zero code exceeds packed qzeros shape")
        high = torch.bitwise_right_shift(codes[:, crosses], 32 - shifts[crosses])
        packed.index_add_(1, next_indices, high)
    packed = packed.bitwise_and(0xFFFFFFFF)
    packed = torch.where(packed >= 1 << 31, packed - (1 << 32), packed)
    return packed.to(torch.int32)


def _convert_qzeros(
    qzeros: torch.Tensor,
    *,
    bits: int,
    out_features: int,
    source_offset: int,
    target_offset: int,
) -> torch.Tensor:
    """Translate stored codes while preserving the dequantized zero points."""

    codes = _unpack_zero_codes(qzeros, bits=bits, out_features=out_features)
    target_codes = codes + source_offset - target_offset
    converted = _pack_zero_codes(
        target_codes, bits=bits, packed_words=qzeros.shape[1]
    )
    recovered = _unpack_zero_codes(converted, bits=bits, out_features=out_features)
    if not torch.equal(recovered + target_offset, codes + source_offset):
        raise RuntimeError("zero-point format conversion failed its round-trip audit")
    return converted


def compose_checkpoint(
    *,
    anchor_root: Path,
    candidate_root: Path,
    selection_path: Path,
    output_root: Path,
    manifest_path: Path,
    output_packing_format: str | None = None,
) -> dict[str, Any]:
    """Copy the anchor and replace every tensor belonging to accepted blocks."""

    anchor_root = anchor_root.resolve()
    candidate_root = candidate_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output checkpoint: {output_root}")
    if anchor_root == candidate_root:
        raise ValueError("anchor and candidate checkpoints must differ")
    accepted, selection = _accepted_blocks(selection_path)
    expected_anchor = selection.get("anchor")
    expected_candidate = selection.get("candidate")
    if expected_anchor and Path(str(expected_anchor)).resolve() != anchor_root:
        raise ValueError("selection manifest anchor does not match --anchor")
    if expected_candidate and Path(str(expected_candidate)).resolve() != candidate_root:
        raise ValueError("selection manifest candidate does not match --candidate")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent)
    )
    replaced_tensors = 0
    replaced_payload_bytes = 0
    total_payload_bytes = 0
    converted_qzeros = 0
    omitted_redundant_g_idx = []
    try:
        with ExitStack() as stack:
            anchor = TensorStore(anchor_root, stack)
            candidate = TensorStore(candidate_root, stack)
            anchor_packing = _packing_spec(anchor_root)
            candidate_packing = _packing_spec(candidate_root)
            target_packing = anchor_packing
            if output_packing_format is not None:
                if anchor_packing is None or output_packing_format not in _ZERO_POINT_OFFSETS:
                    raise ValueError("output packing requires supported packing metadata")
                target_packing = PackingSpec(
                    anchor_packing.bits, anchor_packing.group_size,
                    output_packing_format, _ZERO_POINT_OFFSETS[output_packing_format],
                )
            if (anchor_packing is None) != (candidate_packing is None):
                raise ValueError(
                    "anchor and candidate must either both declare packing metadata or neither"
                )
            if anchor_packing and candidate_packing:
                if (
                    anchor_packing.bits != candidate_packing.bits
                    or anchor_packing.group_size != candidate_packing.group_size
                ):
                    raise ValueError("anchor and candidate quantization widths differ")
            if anchor.index is None:
                output_shards = ["model.safetensors"]
            else:
                output_shards = sorted(set(anchor.weight_map.values()))

            selected_prefixes = tuple(f"model.layers.{index}." for index in accepted)
            selected_anchor_names = {
                name for name in anchor.weight_map if name.startswith(selected_prefixes)
            }
            selected_candidate_names = {
                name for name in candidate.weight_map if name.startswith(selected_prefixes)
            }
            for name in sorted(selected_candidate_names - selected_anchor_names):
                if not name.endswith('.g_idx') or candidate_packing is None:
                    continue
                group_index = candidate.tensor(name)
                qweight = candidate.tensor(name[:-len('.g_idx')] + '.qweight')
                width = qweight.shape[0] * 32 // candidate_packing.bits
                expected = torch.arange(width, dtype=torch.int32) // candidate_packing.group_size
                if group_index.ndim != 1 or group_index.dtype not in (torch.int32, torch.int64):
                    raise ValueError(f'invalid group index tensor: {name}')
                if not torch.equal(group_index, expected):
                    raise ValueError(f'cannot omit nonsequential group indices: {name}')
                selected_candidate_names.remove(name)
                omitted_redundant_g_idx.append(name)
            if selected_anchor_names != selected_candidate_names:
                missing = sorted(selected_anchor_names - selected_candidate_names)[:8]
                extra = sorted(selected_candidate_names - selected_anchor_names)[:8]
                raise ValueError(
                    f"selected block tensor sets differ; missing={missing}, extra={extra}"
                )

            for shard in output_shards:
                names = sorted(name for name, filename in anchor.weight_map.items() if filename == shard)
                tensors = {}
                for name in names:
                    source = candidate if name in selected_anchor_names else anchor
                    tensor = source.tensor(name)
                    if source is candidate:
                        anchor_slice = anchor.handle(anchor.weight_map[name]).get_slice(name)
                        if list(tensor.shape) != list(anchor_slice.get_shape()):
                            raise ValueError(f"shape mismatch for replacement tensor {name}")
                        replaced_tensors += 1
                        replaced_payload_bytes += tensor.numel() * tensor.element_size()
                    source_packing = candidate_packing if source is candidate else anchor_packing
                    if (name.endswith(".qzeros") and source_packing and target_packing
                            and source_packing.zero_point_offset != target_packing.zero_point_offset):
                        scales_name = f"{name[:-len('.qzeros')]}.scales"
                        scales = source.tensor(scales_name)
                        if scales.ndim != 2 or scales.shape[0] != tensor.shape[0]:
                            raise ValueError(f"incompatible scales tensor: {scales_name}")
                        tensor = _convert_qzeros(
                            tensor, bits=source_packing.bits, out_features=scales.shape[1],
                            source_offset=source_packing.zero_point_offset,
                            target_offset=target_packing.zero_point_offset,
                        )
                        converted_qzeros += 1
                    tensors[name] = tensor
                    total_payload_bytes += tensor.numel() * tensor.element_size()
                save_file(tensors, temp_root / shard, metadata={"format": "pt"})

            ignore = shutil.ignore_patterns("*.safetensors", "model.safetensors.index.json")
            shutil.copytree(anchor_root, temp_root, dirs_exist_ok=True, ignore=ignore)
            if output_packing_format is not None:
                for filename in ("quantization_config.json", "config.json"):
                    config_path = temp_root / filename
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    quant_config = config if filename == "quantization_config.json" else config.get("quantization_config")
                    if quant_config is not None:
                        quant_config["packing_format"] = output_packing_format
                        # Mixed parents may have asymmetric zero points.
                        if candidate_packing and accepted:
                            candidate_config = json.loads((candidate_root / "quantization_config.json").read_text())
                            quant_config["sym"] = bool(quant_config.get("sym", False) and candidate_config.get("sym", False))
                        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            if anchor.index is not None:
                index_payload = dict(anchor.index)
                index_payload["metadata"] = dict(index_payload.get("metadata") or {})
                index_payload["metadata"]["total_size"] = total_payload_bytes
                (temp_root / "model.safetensors.index.json").write_text(
                    json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
                )

        manifest = {
            "omitted_redundant_g_idx": omitted_redundant_g_idx,
            "purpose": "materialize_conditionally_certified_gptq_blocks",
            "anchor": str(anchor_root),
            "candidate": str(candidate_root),
            "selection_manifest": str(selection_path.resolve()),
            "output": str(output_root),
            "accepted_blocks": accepted,
            "accepted_block_count": len(accepted),
            "replaced_tensors": replaced_tensors,
            "replaced_payload_bytes": replaced_payload_bytes,
            "total_payload_bytes": total_payload_bytes,
            "empty_set_fallback": len(accepted) == 0,
            "inference_topology_changed": False,
            "extra_inference_parameters": 0,
            "packing_bridge": {
                "source_format": (
                    candidate_packing.packing_format if candidate_packing else None
                ),
                "target_format": target_packing.packing_format if target_packing else None,
                "converted_qzeros": converted_qzeros,
                "dequantized_zero_points_preserved": True,
            },
        }
        (temp_root / "dprq_composition.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        temp_root.rename(output_root)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    except BaseException:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-packing-format", choices=sorted(_ZERO_POINT_OFFSETS), default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compose_checkpoint(
        anchor_root=args.anchor,
        candidate_root=args.candidate,
        selection_path=args.selection,
        output_root=args.output_dir,
        manifest_path=args.manifest,
        output_packing_format=args.output_packing_format,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
