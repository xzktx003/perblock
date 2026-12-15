#!/usr/bin/env python3
"""Create a deployable Qwen3.5 text-only AutoRound view.

AutoRound currently writes a ``model_extra_tensors.safetensors`` overlay for
Qwen3.5 because the source model uses ``model.language_model.layers`` while
the exported text-only model uses ``model.layers``.  The overlay duplicates
the full BF16 language checkpoint and would invalidate a W3 storage claim.
The quantized shards already contain the complete text-only model, so this
utility copies the checkpoint without the redundant overlay and normalizes
the block prefix in the copied config.  The source directory is never
modified; the manifest records the removed overlay for auditability.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if not (source / "config.json").is_file():
        raise FileNotFoundError(source / "config.json")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True)

    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else None
    excluded_files: set[str] = set()
    excluded_keys: list[str] = []
    if index is not None:
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("invalid safetensors index: weight_map is not a mapping")
        for name, filename in list(weight_map.items()):
            if str(filename) == "model_extra_tensors.safetensors":
                excluded_keys.append(str(name))
                excluded_files.add(str(filename))
                del weight_map[name]
        index["metadata"] = dict(index.get("metadata") or {})
        index["metadata"]["qwen35_extra_tensor_overlay_removed"] = True
        index["metadata"]["removed_extra_tensor_count"] = len(excluded_keys)

    for path in source.iterdir():
        if path.name in excluded_files or path.name == "model.safetensors.index.json":
            continue
        if path.is_file():
            shutil.copy2(path, output / path.name)

    if index is not None:
        (output / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )

    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, dict) and config.get("model_type") == "qwen3_5_text":
        qcfg["block_name_to_quantize"] = ["model.layers"]
    config["qwen35_clean_export"] = {
        "source": str(source),
        "removed_overlay": "model_extra_tensors.safetensors",
        "removed_tensor_count": len(excluded_keys),
        "reason": "overlay duplicates nested source names after AutoRound text export",
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "source": str(source),
        "output": str(output),
        "removed_files": sorted(excluded_files),
        "removed_tensor_count": len(excluded_keys),
        "removed_tensor_names_sample": excluded_keys[:20],
        "deployable_text_prefix": "model.layers",
    }
    (output / "qwen35_clean_export.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
