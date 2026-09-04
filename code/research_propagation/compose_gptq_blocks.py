#!/usr/bin/env python3
"""Materialize certified block substitutions in a standard GPTQ checkpoint."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file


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


def compose_checkpoint(
    *,
    anchor_root: Path,
    candidate_root: Path,
    selection_path: Path,
    output_root: Path,
    manifest_path: Path,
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
    try:
        with ExitStack() as stack:
            anchor = TensorStore(anchor_root, stack)
            candidate = TensorStore(candidate_root, stack)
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
                    tensors[name] = tensor
                    total_payload_bytes += tensor.numel() * tensor.element_size()
                save_file(tensors, temp_root / shard, metadata={"format": "pt"})

            ignore = shutil.ignore_patterns("*.safetensors", "model.safetensors.index.json")
            shutil.copytree(anchor_root, temp_root, dirs_exist_ok=True, ignore=ignore)
            if anchor.index is not None:
                index_payload = dict(anchor.index)
                index_payload["metadata"] = dict(index_payload.get("metadata") or {})
                index_payload["metadata"]["total_size"] = total_payload_bytes
                (temp_root / "model.safetensors.index.json").write_text(
                    json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
                )

        manifest = {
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compose_checkpoint(
        anchor_root=args.anchor,
        candidate_root=args.candidate,
        selection_path=args.selection,
        output_root=args.output_dir,
        manifest_path=args.manifest,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
