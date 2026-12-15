#!/usr/bin/env python3
"""Export the global residual permutation for untied Qwen3-8B and audit BF16 logits."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from evaluate_tfqc_tied_global_perm_gate0b2_20260918_161000 import (
    apply_global_hidden_permutation,
    compute_global_channel_order,
)


LOGIT_ATOL = 0.25
LOGIT_RTOL = 0.01


def _model_files(model_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        records[path.name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    if not records:
        raise FileNotFoundError(f"no safetensors model shards found in {model_dir}")
    return records


def _logit_metrics(reference: Any, candidate: Any) -> dict[str, float | bool]:
    import torch

    absolute = (candidate.float() - reference.float()).abs()
    max_absolute = float(absolute.max())
    mean_absolute = float(absolute.mean())
    return {
        "max_absolute_error": max_absolute,
        "mean_absolute_error": mean_absolute,
        "allclose": bool(torch.allclose(candidate.float(), reference.float(), rtol=LOGIT_RTOL, atol=LOGIT_ATOL)),
    }


def export_untied_permuted_checkpoint(
    model_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    *,
    physical_gpu: str,
    group_size: int = 128,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be exactly {physical_gpu!r}, "
            f"got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("export requires exactly one visible CUDA device")
    if not model_dir.is_dir() or output_dir.exists() or manifest_path.exists():
        raise FileExistsError("source must exist and output checkpoint/manifest must not exist")

    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3" or config.get("tie_word_embeddings") is not False:
        raise ValueError("this cross-model gate expects an untied Qwen3 checkpoint")
    source_files = _model_files(model_dir)

    torch.cuda.init()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    embedding = model.get_input_embeddings().weight
    output_head = model.get_output_embeddings().weight
    if embedding is output_head or (
        embedding.untyped_storage().data_ptr() == output_head.untyped_storage().data_ptr()
    ):
        raise RuntimeError("source checkpoint unexpectedly shares its input embedding and output head")

    prompt_ids = tokenizer(
        "A residual-channel permutation must preserve the model's next-token distribution.",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[:, :64].to(device)
    with torch.inference_mode():
        reference_logits = model(input_ids=prompt_ids, use_cache=False).logits.float().cpu()

    order, score_metadata = compute_global_channel_order(
        model,
        group_size=group_size,
        allow_untied_head=True,
    )
    transform_metadata = apply_global_hidden_permutation(
        model,
        order,
        allow_untied_head=True,
    )
    if not transform_metadata["permutation_applied_to_all_residual_space_paths"]:
        raise RuntimeError("not every residual-space input/output projection was permuted")
    if not transform_metadata["permutation_applied_to_embedding_and_lm_head"]:
        raise RuntimeError("both independent token embedding and lm_head were not permuted")
    if transform_metadata["embedding_head_remain_same_parameter"]:
        raise RuntimeError("untied source embedding and lm_head must remain independent")

    with torch.inference_mode():
        candidate_logits = model(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    logit_metrics = _logit_metrics(reference_logits, candidate_logits)
    if not logit_metrics["allclose"]:
        raise RuntimeError(f"BF16 logits changed beyond tolerance: {logit_metrics}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False)
    model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(output_dir)
    serialized_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    if serialized_config.get("tie_word_embeddings") is not False:
        raise RuntimeError("serialized checkpoint changed the untied embedding/head configuration")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = AutoModelForCausalLM.from_pretrained(
        output_dir,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    reloaded.eval()
    reloaded_embedding = reloaded.get_input_embeddings().weight
    reloaded_head = reloaded.get_output_embeddings().weight
    roundtrip_untied = (
        reloaded_embedding is not reloaded_head
        and reloaded_embedding.untyped_storage().data_ptr()
        != reloaded_head.untyped_storage().data_ptr()
    )
    if not roundtrip_untied:
        raise RuntimeError("round-trip export unexpectedly tied input embedding and lm_head")
    with torch.inference_mode():
        roundtrip_logits = reloaded(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    roundtrip_metrics = _logit_metrics(candidate_logits, roundtrip_logits)
    if not roundtrip_metrics["allclose"]:
        raise RuntimeError(f"serialized BF16 logits changed beyond tolerance: {roundtrip_metrics}")
    del reloaded, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    manifest = {
        "gate": "TFQC-Gate-0C1-untied-Qwen3-8B-global-residual-permutation-export",
        "source_model": str(model_dir.resolve()),
        "source_model_files": source_files,
        "source_config": {
            "model_type": config.get("model_type"),
            "hidden_size": config.get("hidden_size"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "tie_word_embeddings": config.get("tie_word_embeddings"),
        },
        "permutation": {
            "group_size": group_size,
            "score_metadata": score_metadata,
            "transform_metadata": transform_metadata,
        },
        "bf16_prompt_logits": logit_metrics,
        "serialization_roundtrip_logits": roundtrip_metrics,
        "serialized_model_tie_word_embeddings": serialized_config.get("tie_word_embeddings"),
        "roundtrip_embedding_and_head_remain_untied": roundtrip_untied,
        "logit_atol": LOGIT_ATOL,
        "logit_rtol": LOGIT_RTOL,
        "exported_model": str(output_dir.resolve()),
        "physical_gpu": physical_gpu,
        "visible_gpu_count": torch.cuda.device_count(),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="1")
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()
    result = export_untied_permuted_checkpoint(
        args.model,
        args.output_model_dir,
        args.manifest,
        physical_gpu=args.physical_gpu,
        group_size=args.group_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
