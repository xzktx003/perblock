#!/usr/bin/env python3
"""Merge middle layers from one checkpoint with last block from another."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def merge_last_block(
    middle_dir: Path,
    last_dir: Path,
    out_dir: Path,
    last_block: str = "model.layers.35",
) -> None:
    prefix = f"{last_block}."
    copy_tree(middle_dir, out_dir)

    index_path = out_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]

    last_keys = {k: v for k, v in weight_map.items() if k.startswith(prefix)}
    if not last_keys:
        raise SystemExit(f"No keys found for {last_block}")

    by_shard: dict[str, dict] = {}
    for key, shard in last_keys.items():
        by_shard.setdefault(shard, {})

    for key, shard in last_keys.items():
        with safe_open(last_dir / shard, framework="pt") as f:
            by_shard[shard][key] = f.get_tensor(key)

    for shard, tensors in by_shard.items():
        out_shard = out_dir / shard
        existing = {}
        with safe_open(out_shard, framework="pt") as f:
            for k in f.keys():
                if not k.startswith(prefix):
                    existing[k] = f.get_tensor(k)
        existing.update(tensors)
        save_file(existing, out_shard)

    meta = {
        "middle": str(middle_dir),
        "last": str(last_dir),
        "last_block": last_block,
        "merged_keys": sorted(last_keys),
    }
    (out_dir / "merge_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"merged {len(last_keys)} tensors from {last_dir.name} -> {out_dir.name}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--middle", required=True, type=Path)
    p.add_argument("--last", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--last-block", default="model.layers.35")
    args = p.parse_args()
    merge_last_block(args.middle, args.last, args.out, args.last_block)


if __name__ == "__main__":
    main()
