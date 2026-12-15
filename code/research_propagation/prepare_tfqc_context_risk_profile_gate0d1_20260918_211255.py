#!/usr/bin/env python3
"""Build the frozen CRPG candidate after collecting BF16 and W3-state profiles."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from research_propagation.context_risk_profile_grouping_v1_20260918 import (
    balanced_profile_order,
    build_context_risk_profiles,
)
from research_propagation.evaluate_tfqc_tied_global_perm_gate0b2_20260918_161000 import (
    INPUT_LINEAR_NAMES,
    _architecture_parts,
    _get_module,
    apply_global_hidden_permutation,
    compute_global_channel_order,
)
from research_propagation.prepare_tfqc_global_perm_qwen3_8b_gate0c2_20260918_184451 import (
    _evaluate_validation_ppl,
    _logit_metrics,
    evaluate_bf16_screen,
)


EXPECTED_MODEL_ID = "Qwen3-8B"
EXPECTED_DATASET = "wikitext-2-raw-v1:train"
EXPECTED_VALIDATION_DATASET = "wikitext-2-raw-v1:validation"
EXPECTED_CONTEXTS = ("bf16_source", "w3_anchor")
METHOD_ID = "context-risk-profile-grouping-v1"
PROMPT = "A residual-channel permutation must preserve the model's next-token distribution."


def _sha256_tensor(tensor: Any) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _compact_list_sha256(values: list[int]) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode("utf-8")).hexdigest()


def _partition_from_order(order: np.ndarray, group_size: int) -> set[tuple[int, ...]]:
    return {
        tuple(sorted(int(value) for value in order[start : start + group_size]))
        for start in range(0, order.size, group_size)
    }


def _partition_from_labels(labels: np.ndarray, group_count: int) -> set[tuple[int, ...]]:
    return {tuple(int(value) for value in np.flatnonzero(labels == group)) for group in range(group_count)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _require_cuda_headroom(torch: Any, device: Any, *, stage: str, minimum_free_gib: float = 2.0) -> None:
    free_bytes, _ = torch.cuda.mem_get_info(device)
    minimum_free_bytes = int(minimum_free_gib * 1024**3)
    if free_bytes < minimum_free_bytes:
        free_gib = free_bytes / 1024**3
        raise RuntimeError(
            f"Insufficient GPU memory before {stage}: {free_gib:.2f} GiB free, "
            f"need at least {minimum_free_gib:.2f} GiB; another GPU workload may have started"
        )


def _projection_map(model: Any) -> dict[str, Any]:
    _, layers, _, _ = _architecture_parts(model)
    modules: dict[str, Any] = {}
    for layer_index, layer in enumerate(layers):
        for name in INPUT_LINEAR_NAMES[:3]:
            module = _get_module(layer.self_attn, name)
            modules[f"layers.{layer_index}.self_attn.{name}"] = module
        for name in INPUT_LINEAR_NAMES[3:]:
            module = _get_module(layer.mlp, name)
            modules[f"layers.{layer_index}.mlp.{name}"] = module
    return modules


def _capture_activation_rms(
    model: Any,
    encoded: Any,
    *,
    segments: int,
    seqlen: int,
    device: Any,
) -> tuple[dict[str, np.ndarray], list[str]]:
    import torch

    modules = _projection_map(model)
    hidden_size = int(model.config.hidden_size)
    sums = {name: torch.zeros(hidden_size, dtype=torch.float64, device="cpu") for name in modules}
    counts = {name: 0 for name in modules}
    handles = []

    def make_hook(name: str):
        @torch.inference_mode()
        def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                raise RuntimeError(f"projection {name} received no positional input")
            activation = inputs[0]
            if isinstance(activation, (tuple, list)):
                activation = activation[0]
            if not isinstance(activation, torch.Tensor) or activation.shape[-1] != hidden_size:
                raise RuntimeError(f"projection {name} input has an unexpected shape")
            flattened = activation.detach().reshape(-1, hidden_size).float()
            sums[name].add_(flattened.square().sum(dim=0).double().cpu())
            counts[name] += int(flattened.shape[0])

        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    hashes: list[str] = []
    try:
        model.eval()
        with torch.inference_mode():
            for segment in range(segments):
                _require_cuda_headroom(torch, device, stage=f"activation profile segment {segment + 1}/{segments}")
                begin = segment * seqlen
                input_ids = encoded[:, begin : begin + seqlen]
                if input_ids.shape[1] != seqlen:
                    raise RuntimeError("calibration token stream has an incomplete segment")
                hashes.append(_sha256_tensor(input_ids))
                model(input_ids=input_ids.to(device), use_cache=False)
                del input_ids
    finally:
        for handle in handles:
            handle.remove()

    expected_tokens = segments * seqlen
    activation_rms: dict[str, np.ndarray] = {}
    for name in modules:
        if counts[name] != expected_tokens:
            raise RuntimeError(f"projection {name} saw {counts[name]} tokens; expected {expected_tokens}")
        activation_rms[name] = torch.sqrt(sums[name] / counts[name]).numpy()
    return activation_rms, hashes


def _collect_weight_column_max(model: Any) -> dict[str, np.ndarray]:
    modules = _projection_map(model)
    hidden_size = int(model.config.hidden_size)
    result: dict[str, np.ndarray] = {}
    for name, module in modules.items():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, __import__("torch").Tensor):
            raise RuntimeError(f"projection {name} does not expose a dense source weight")
        if weight.ndim != 2 or weight.shape[1] != hidden_size:
            raise RuntimeError(f"projection {name} is not a residual-input matrix")
        result[name] = weight.detach().float().abs().amax(dim=0).cpu().numpy()
    return result


def _load_encoded(
    tokenizer: Any,
    *,
    split: str,
    segments: int,
    seqlen: int,
) -> Any:
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    required = segments * seqlen
    if encoded.shape[1] < required:
        raise RuntimeError(f"WikiText-2 {split} has fewer than {required} tokens")
    return encoded[:, :required].contiguous()


def _load_model(model_dir: Path, device: Any) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model


def _clear_cuda(model: Any | None = None) -> None:
    import torch

    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_valid_paths(
    model_dir: Path,
    w3_anchor_dir: Path,
    output_model_dir: Path,
    profile_stats_path: Path,
    screen_path: Path,
    manifest_path: Path,
) -> None:
    for path in (model_dir, w3_anchor_dir):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (output_model_dir, profile_stats_path, screen_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")


def prepare_candidate(
    *,
    model_dir: Path,
    w3_anchor_dir: Path,
    output_model_dir: Path,
    profile_stats_path: Path,
    screen_path: Path,
    manifest_path: Path,
    physical_gpu: str,
    group_size: int,
    calibration_segments: int,
    seqlen: int,
) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be {physical_gpu!r}, got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("preparation requires exactly one visible GPU")
    if not physical_gpu.isdecimal():
        raise ValueError("physical_gpu must be a numeric physical device index")
    if group_size != 128 or seqlen != 2048 or calibration_segments != 8:
        raise ValueError("Gate-0D1 requires group_size=128, seqlen=2048, and 8 calibration segments")
    _resolve_valid_paths(
        model_dir,
        w3_anchor_dir,
        output_model_dir,
        profile_stats_path,
        screen_path,
        manifest_path,
    )

    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    train_tokens = _load_encoded(
        tokenizer,
        split="train",
        segments=calibration_segments,
        seqlen=seqlen,
    )
    validation_tokens = _load_encoded(tokenizer, split="validation", segments=8, seqlen=2048)

    source_started = time.time()
    _require_cuda_headroom(torch, device, stage="BF16 source model load")
    source = _load_model(model_dir, device)
    if source.config.model_type != "qwen3" or source.config.tie_word_embeddings is not False:
        raise ValueError("Gate-0D1 expects an untied Qwen3 model")
    weight_max = _collect_weight_column_max(source)
    bf16_rms, bf16_hashes = _capture_activation_rms(
        source,
        train_tokens,
        segments=calibration_segments,
        seqlen=seqlen,
        device=device,
    )
    _, old_order_metadata = compute_global_channel_order(
        source,
        group_size=group_size,
        allow_untied_head=True,
    )
    old_order = np.asarray(old_order_metadata["order"], dtype=np.int64)
    hidden_size = int(source.config.hidden_size)
    source_elapsed = time.time() - source_started
    _clear_cuda(source)
    del source

    anchor_started = time.time()
    _require_cuda_headroom(torch, device, stage="W3 anchor model load")
    anchor = _load_model(w3_anchor_dir, device)
    if anchor.config.model_type != "qwen3" or int(anchor.config.hidden_size) != hidden_size:
        raise ValueError("W3 anchor architecture does not match the BF16 source")
    w3_rms, w3_hashes = _capture_activation_rms(
        anchor,
        train_tokens,
        segments=calibration_segments,
        seqlen=seqlen,
        device=device,
    )
    anchor_elapsed = time.time() - anchor_started
    _clear_cuda(anchor)
    del anchor

    if bf16_hashes != w3_hashes:
        raise RuntimeError("BF16 and W3-state profiles were not collected on identical inputs")
    if len(weight_max) != 180 or len(bf16_rms) != 180 or len(w3_rms) != 180:
        raise RuntimeError("Qwen3-8B must produce exactly 180 residual input projection views")

    profiles, view_names = build_context_risk_profiles(
        weight_max,
        {
            "bf16_source": bf16_rms,
            "w3_anchor": w3_rms,
        },
    )
    profile_started = time.time()
    order, group_labels, grouping_metadata = balanced_profile_order(
        profiles,
        group_size=group_size,
    )
    profile_elapsed = time.time() - profile_started
    scalar_partition = _partition_from_order(old_order, group_size)
    candidate_partition = _partition_from_labels(
        group_labels,
        hidden_size // group_size,
    )
    changed_group_count = len(scalar_partition - candidate_partition)

    profile_stats_path.parent.mkdir(parents=True, exist_ok=True)
    projection_names = list(weight_max)
    np.savez_compressed(
        profile_stats_path,
        projection_names=np.asarray(projection_names, dtype=np.str_),
        view_names=np.asarray(view_names, dtype=np.str_),
        weight_column_max_abs=np.stack([weight_max[name] for name in projection_names]).astype(np.float32),
        bf16_activation_rms=np.stack([bf16_rms[name] for name in projection_names]).astype(np.float32),
        w3_activation_rms=np.stack([w3_rms[name] for name in projection_names]).astype(np.float32),
        profiles=profiles.astype(np.float32),
        group_labels=group_labels.astype(np.int32),
        order=order.astype(np.int32),
    )
    profile_stats_sha256 = _sha256_file(profile_stats_path)

    if changed_group_count == 0:
        preflight = {
            "method_id": METHOD_ID,
            "model": EXPECTED_MODEL_ID,
            "passed": False,
            "reason": "CRPG and scalar baseline induce identical 128-channel group partitions",
            "changed_group_count_vs_scalar_order": 0,
            "scalar_group_partition_sha256": hashlib.sha256(
                json.dumps(sorted(scalar_partition), separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "candidate_group_partition_sha256": hashlib.sha256(
                json.dumps(sorted(candidate_partition), separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "profile_stats_path": str(profile_stats_path),
            "profile_stats_sha256": profile_stats_sha256,
            "grouping": grouping_metadata,
        }
        _save_json(manifest_path, preflight)
        raise RuntimeError(
            "CRPG produced the same 128-channel groups as the scalar baseline; "
            "refusing to spend candidate-quantization cost on an unchanged partition"
        )

    _require_cuda_headroom(torch, device, stage="BF16 screen model reload")
    source = _load_model(model_dir, device)
    if int(source.config.hidden_size) != hidden_size:
        raise RuntimeError("source hidden size changed between profile and export passes")

    prompt_ids = (
        tokenizer(
            PROMPT,
            return_tensors="pt",
            add_special_tokens=False,
        )
        .input_ids[:, :64]
        .to(device)
    )
    with torch.inference_mode():
        reference_logits = source(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    _require_cuda_headroom(torch, device, stage="BF16 source validation")
    source_validation = _evaluate_validation_ppl(source, validation_tokens, device)

    transform_metadata = apply_global_hidden_permutation(
        source,
        torch.as_tensor(order, device=device, dtype=torch.long),
        allow_untied_head=True,
    )
    with torch.inference_mode():
        candidate_logits = source(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    _require_cuda_headroom(torch, device, stage="BF16 permuted validation")
    candidate_validation = _evaluate_validation_ppl(source, validation_tokens, device)
    prompt_metrics = _logit_metrics(reference_logits, candidate_logits)
    screen = evaluate_bf16_screen(
        source_validation,
        candidate_validation,
        prompt_metrics,
        expected_physical_gpu=physical_gpu,
    )
    _save_json(screen_path, screen)

    token_hashes = list(bf16_hashes)
    manifest: dict[str, Any] = {
        "method_id": METHOD_ID,
        "model": EXPECTED_MODEL_ID,
        "source_model": str(model_dir),
        "w3_anchor_model": str(w3_anchor_dir),
        "candidate_model": str(output_model_dir),
        "physical_gpu": physical_gpu,
        "context_states": list(EXPECTED_CONTEXTS),
        "projection_count": len(weight_max),
        "profile_view_count": len(view_names),
        "profile_view_names": view_names,
        "risk_definition": "robust_z(log(column_max_abs_weight) + 0.5 * log(activation_rms))",
        "profile_stats_path": str(profile_stats_path),
        "profile_stats_sha256": profile_stats_sha256,
        "calibration_dataset": EXPECTED_DATASET,
        "calibration_segments": calibration_segments,
        "seqlen": seqlen,
        "input_tokens": calibration_segments * seqlen,
        "context_sample_sha256s": {
            "bf16_source": token_hashes,
            "w3_anchor": list(w3_hashes),
        },
        "hidden_size": hidden_size,
        "group_size": group_size,
        "group_count": int(source.config.hidden_size) // group_size,
        "group_labels": group_labels.astype(int).tolist(),
        "group_labels_sha256": _compact_list_sha256(group_labels.astype(int).tolist()),
        "order": order.astype(int).tolist(),
        "order_sha256": _compact_list_sha256(order.astype(int).tolist()),
        "scalar_order_sha256": _compact_list_sha256(old_order.astype(int).tolist()),
        "scalar_group_partition_sha256": hashlib.sha256(
            json.dumps(sorted(scalar_partition), separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "candidate_group_partition_sha256": hashlib.sha256(
            json.dumps(sorted(candidate_partition), separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "changed_group_count_vs_scalar_order": changed_group_count,
        "changed_group_fraction_vs_scalar_order": changed_group_count / (hidden_size // group_size),
        "grouping": grouping_metadata,
        "bf16_screen": screen,
        "transform": transform_metadata,
        "permutation_applied_to_all_residual_space_paths": (
            transform_metadata.get("permutation_applied_to_all_residual_space_paths") is True
        ),
        "permutation_applied_to_embedding_and_lm_head": (
            transform_metadata.get("permutation_applied_to_embedding_and_lm_head") is True
        ),
        "embedding_head_remain_same_parameter": (
            transform_metadata.get("embedding_head_remain_same_parameter") is True
        ),
        "deterministic": True,
        "seed_ablation": False,
        "timings_seconds": {
            "source_weight_and_bf16_profile": source_elapsed,
            "w3_anchor_profile": anchor_elapsed,
            "profile_construction_and_grouping": profile_elapsed,
            "total_before_export": time.time() - started,
        },
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    _save_json(manifest_path, manifest)

    if not screen.get("passed"):
        raise RuntimeError(f"BF16 function-preservation screen failed; no checkpoint exported: {screen}")

    export_started = time.time()
    output_model_dir.mkdir(parents=True, exist_ok=False)
    source.save_pretrained(output_model_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_model_dir)
    manifest["timings_seconds"]["export"] = time.time() - export_started
    manifest["timings_seconds"]["total"] = time.time() - started
    manifest["candidate_exported"] = True
    _save_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    _clear_cuda(source)
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--w3-anchor", type=Path, required=True)
    parser.add_argument("--output-model-dir", type=Path, required=True)
    parser.add_argument("--profile-stats", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="1")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--calibration-segments", type=int, default=8)
    parser.add_argument("--seqlen", type=int, default=2048)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        prepare_candidate(
            model_dir=args.model,
            w3_anchor_dir=args.w3_anchor,
            output_model_dir=args.output_model_dir,
            profile_stats_path=args.profile_stats,
            screen_path=args.screen,
            manifest_path=args.manifest,
            physical_gpu=args.physical_gpu,
            group_size=args.group_size,
            calibration_segments=args.calibration_segments,
            seqlen=args.seqlen,
        )
    except Exception as exc:
        run_label = os.environ.get("TFQC_CONTEXT_RISK_RUN_LABEL", "Gate-0D1")
        print(f"{run_label} preparation failed: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
