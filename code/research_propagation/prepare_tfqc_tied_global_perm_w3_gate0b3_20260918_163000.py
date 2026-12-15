#!/usr/bin/env python3
"""Export the frozen Gate-0B2 permutation as a tied BF16 HF checkpoint."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from evaluate_tfqc_tied_global_perm_gate0b2_20260918_161000 import (
    apply_global_hidden_permutation,
    compute_global_channel_order,
)


EXPECTED_ORDER_SHA256 = "17c61ec08454df5f059f471187fc66a0e72657b349501e0bddabed0b82d98e3f"
EXPECTED_AUTOROUND_COMMIT = "09a92c5e6476730163182744aff3da129b9e2773"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safetensor_inventory(model_dir: Path) -> dict[str, Any]:
    from safetensors import safe_open

    inventory: dict[str, Any] = {}
    table_keys: list[str] = []
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
        inventory[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "tensor_count": len(keys),
        }
        table_keys.extend(
            key for key in keys if key in {"model.embed_tokens.weight", "lm_head.weight"}
        )
    return {
        "files": inventory,
        "embedding_head_tensor_keys": sorted(table_keys),
        "embedding_head_tensor_key_count": len(table_keys),
    }


def export_permuted_checkpoint(
    model_path: Path,
    permutation_result: Path,
    output_model_dir: Path,
    manifest_path: Path,
    *,
    physical_gpu: str,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must expose exactly the requested physical GPU; "
            f"expected {physical_gpu!r}, got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("export requires exactly one visible CUDA device")
    if output_model_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_model_dir}")
    if not permutation_result.is_file():
        raise FileNotFoundError(permutation_result)
    gate0b2 = json.loads(permutation_result.read_text(encoding="utf-8"))
    if gate0b2.get("passed") is not True:
        raise RuntimeError("the frozen Gate-0B2 result did not pass")
    transform = gate0b2.get("transform")
    if not isinstance(transform, dict) or transform.get("order_sha256") != EXPECTED_ORDER_SHA256:
        raise RuntimeError("Gate-0B2 permutation checksum differs from the frozen order")
    saved_order = transform.get("order")
    if not isinstance(saved_order, list):
        raise ValueError("Gate-0B2 result is missing the serialized permutation")

    source_hashes = {
        file.name: {"bytes": file.stat().st_size, "sha256": _sha256_file(file)}
        for file in sorted(model_path.glob("*.safetensors"))
    }
    recorded_hashes = transform.get("source_model_files")
    if source_hashes != recorded_hashes:
        raise RuntimeError("source model safetensors differ from the model used in Gate-0B2")

    torch.cuda.init()
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    if not bool(getattr(model.config, "tie_word_embeddings", False)):
        raise RuntimeError("source model no longer declares tied word embeddings")
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError("source checkpoint no longer loads with shared embedding/head storage")

    recomputed_order, recomputed_metadata = compute_global_channel_order(model, group_size=128)
    if recomputed_order.detach().cpu().tolist() != saved_order:
        raise RuntimeError("recomputed deterministic order does not match Gate-0B2")
    if recomputed_metadata["order_sha256"] != EXPECTED_ORDER_SHA256:
        raise RuntimeError("recomputed deterministic order hash changed")
    permutation_metadata = apply_global_hidden_permutation(model, recomputed_order)
    if not permutation_metadata["embedding_head_remain_same_parameter"]:
        raise RuntimeError("embedding/head parameter alias was lost during permutation")

    output_model_dir.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    model.save_pretrained(
        output_model_dir,
        safe_serialization=True,
        max_shard_size="5GB",
    )
    tokenizer.save_pretrained(output_model_dir)
    config = json.loads((output_model_dir / "config.json").read_text(encoding="utf-8"))
    inventory = _safetensor_inventory(output_model_dir)
    if config.get("tie_word_embeddings") is not True:
        raise RuntimeError("serialized model config does not preserve tie_word_embeddings=true")
    if inventory["embedding_head_tensor_key_count"] != 1:
        raise RuntimeError(
            "serialized checkpoint must contain exactly one embedding/head table tensor key; "
            f"found {inventory['embedding_head_tensor_keys']}"
        )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = AutoModelForCausalLM.from_pretrained(
        output_model_dir,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    roundtrip_config_tied = bool(getattr(reloaded.config, "tie_word_embeddings", False))
    roundtrip_same_parameter = (
        reloaded.get_input_embeddings().weight is reloaded.get_output_embeddings().weight
    )
    roundtrip_same_storage = (
        reloaded.get_input_embeddings().weight.untyped_storage().data_ptr()
        == reloaded.get_output_embeddings().weight.untyped_storage().data_ptr()
    )
    if not (roundtrip_config_tied and roundtrip_same_parameter and roundtrip_same_storage):
        raise RuntimeError("round-trip reload did not preserve one tied embedding/head parameter")
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()

    commit = subprocess.run(
        ["git", "-C", "code/auto_round", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != EXPECTED_AUTOROUND_COMMIT:
        raise RuntimeError(
            f"AutoRound commit changed: expected {EXPECTED_AUTOROUND_COMMIT}, got {commit}"
        )
    packages = {}
    for package in ("torch", "transformers", "datasets", "accelerate", "safetensors"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "missing"

    manifest = {
        "gate": "TFQC-Gate-0B3-export-preflight",
        "source_model": str(model_path.resolve()),
        "source_model_files": source_hashes,
        "source_config_tie_word_embeddings": True,
        "permutation_source_result": str(permutation_result.resolve()),
        "permutation_order_sha256": EXPECTED_ORDER_SHA256,
        "permutation_group_size": 128,
        "permutation_metadata": permutation_metadata,
        "exported_model": str(output_model_dir.resolve()),
        "serialized_model_files": inventory["files"],
        "embedding_head_tensor_keys": inventory["embedding_head_tensor_keys"],
        "serialized_embedding_head_tensor_key_count": inventory[
            "embedding_head_tensor_key_count"
        ],
        "serialized_config_tie_word_embeddings": config.get("tie_word_embeddings"),
        "roundtrip_config_tied": roundtrip_config_tied,
        "roundtrip_same_parameter": roundtrip_same_parameter,
        "roundtrip_same_storage": roundtrip_same_storage,
        "auto_round_commit": commit,
        "packages": packages,
        "physical_gpu": physical_gpu,
        "visible_gpu_count": torch.cuda.device_count(),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--permutation-result", type=Path, required=True)
    parser.add_argument("--output-model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="1")
    args = parser.parse_args()
    result = export_permuted_checkpoint(
        args.model,
        args.permutation_result,
        args.output_model_dir,
        args.manifest,
        physical_gpu=args.physical_gpu,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
