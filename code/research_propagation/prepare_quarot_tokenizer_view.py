#!/usr/bin/env python3
"""Create an immutable HF model view with the source model's tokenizer files.

LightCompress exports transformed weights but may omit the legacy vocabulary
files required by Transformers' slow Qwen2Tokenizer class. This view symlinks
the transformed model/config and source tokenizer assets without mutating either
checkpoint. Token IDs are checked against the source tokenizer before use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)
PROMPTS = (
    "Quantization represents model weights with fewer bits.",
    "A small village stood beside a river, and every morning",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _symlink(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.symlink_to(source.resolve())


def prepare_view(source_model: Path, quarot_model: Path, output_dir: Path) -> dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer

    source_model = source_model.resolve()
    quarot_model = quarot_model.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    source_config = AutoConfig.from_pretrained(source_model, local_files_only=True)
    quarot_config = AutoConfig.from_pretrained(quarot_model, local_files_only=True)
    if source_config.model_type != quarot_config.model_type:
        raise ValueError("source and QuaRot model types differ")
    if source_config.vocab_size != quarot_config.vocab_size:
        raise ValueError("source and QuaRot vocabulary sizes differ")
    if bool(source_config.tie_word_embeddings) != bool(quarot_config.tie_word_embeddings):
        raise ValueError("source and QuaRot embedding/head tying metadata differ")
    if bool(source_config.tie_word_embeddings):
        raise ValueError("this view is frozen for untied Qwen3-8B only")

    output_dir.mkdir(parents=True)
    tokenizer_names = set(TOKENIZER_FILES)
    linked_model_files: dict[str, str] = {}
    for source in sorted(quarot_model.iterdir()):
        if not source.is_file() or source.name in tokenizer_names:
            continue
        destination = output_dir / source.name
        _symlink(source, destination)
        linked_model_files[source.name] = str(source.resolve())

    linked_tokenizer_files: dict[str, str] = {}
    for name in TOKENIZER_FILES:
        source = source_model / name
        if source.is_file():
            destination = output_dir / name
            _symlink(source, destination)
            linked_tokenizer_files[name] = str(source.resolve())

    source_tokenizer = AutoTokenizer.from_pretrained(
        source_model, local_files_only=True, use_fast=True
    )
    view_tokenizer = AutoTokenizer.from_pretrained(
        output_dir, local_files_only=True, use_fast=True
    )
    token_checks = []
    for prompt in PROMPTS:
        expected = source_tokenizer.encode(prompt, add_special_tokens=True)
        actual = view_tokenizer.encode(prompt, add_special_tokens=True)
        if expected != actual:
            raise RuntimeError("compatibility-view tokenizer produces different token IDs")
        token_checks.append(
            {
                "text_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "token_count": len(actual),
                "token_ids_sha256": hashlib.sha256(
                    json.dumps(actual, separators=(",", ":")).encode("ascii")
                ).hexdigest(),
            }
        )

    manifest = {
        "purpose": "read-only HF view; transformed weights/config plus exact source tokenizer assets",
        "source_model": str(source_model),
        "quarot_model": str(quarot_model),
        "output_dir": str(output_dir),
        "model_type": source_config.model_type,
        "vocab_size": int(source_config.vocab_size),
        "tie_word_embeddings": bool(source_config.tie_word_embeddings),
        "linked_model_files": linked_model_files,
        "linked_tokenizer_files": linked_tokenizer_files,
        "tokenizer_file_sha256": {
            name: sha256_file(source_model / name) for name in linked_tokenizer_files
        },
        "tokenizer_class": type(view_tokenizer).__name__,
        "token_checks": token_checks,
        "source_model_config_sha256": sha256_file(source_model / "config.json"),
        "quarot_model_config_sha256": sha256_file(quarot_model / "config.json"),
        "output_config_is_transformed_model_config": os.path.samefile(
            output_dir / "config.json", quarot_model / "config.json"
        ),
    }
    manifest_path = output_dir / "tokenizer_view_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--quarot-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_view(args.source_model, args.quarot_model, args.output_dir),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
