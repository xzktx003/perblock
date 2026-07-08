#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


DEFAULT_SOURCES = {
    "wikitext2": "research/research-20260420/data/wikitext2_128x512.jsonl",
    "gsm8k_low": "research/research-20260420/data/gsm8k_low_128x512.jsonl",
    "gsm8k_mid": "research/research-20260420/data/gsm8k_mid_128x512.jsonl",
    "gsm8k_high": "research/research-20260420/data/gsm8k_high_128x512.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy the four comparison datasets into research-20260422/data.")
    parser.add_argument(
        "--out-dir",
        default="research/research-20260422/data",
        help="Destination directory for local dataset copies.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local dataset copies.",
    )
    return parser.parse_args()


def count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[3]
    out_dir = workspace_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "description": "Local copies of the four 128x512 datasets used in the 20260422 stable finetuning gradient study.",
        "datasets": {},
    }

    for dataset_name, relative_source in DEFAULT_SOURCES.items():
        source_path = workspace_root / relative_source
        if not source_path.exists():
            raise FileNotFoundError(f"Missing dataset source: {source_path}")

        dest_path = out_dir / source_path.name
        if args.overwrite or not dest_path.exists():
            shutil.copy2(source_path, dest_path)

        manifest["datasets"][dataset_name] = {
            "source": str(source_path),
            "local_path": str(dest_path),
            "num_rows": count_jsonl_rows(dest_path),
        }

    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "datasets": list(manifest["datasets"].keys())}, ensure_ascii=False))


if __name__ == "__main__":
    main()