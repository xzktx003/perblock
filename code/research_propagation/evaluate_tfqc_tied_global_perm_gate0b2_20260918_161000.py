#!/usr/bin/env python3
"""Test a deterministic, tied-embedding-preserving hidden-channel permutation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping


EXPECTED_DATASET = "wikitext-2-raw-v1:validation"
EXPECTED_SEQLEN = 2048
EXPECTED_SEGMENTS = 8
EXPECTED_TOKENS = EXPECTED_SEGMENTS * (EXPECTED_SEQLEN - 1)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
INPUT_LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
OUTPUT_LINEAR_NAMES = ("o_proj", "down_proj")


def _architecture_parts(model: Any) -> tuple[Any, list[Any], Any, Any]:
    core = getattr(model, "model", None)
    layers = getattr(core, "layers", None)
    embedding = model.get_input_embeddings()
    output_head = model.get_output_embeddings()
    if core is None or layers is None:
        raise ValueError("expected a Qwen3-style model.model.layers architecture")
    if embedding is None or output_head is None:
        raise ValueError("model must expose tied input embeddings and output head")
    return core, list(layers), embedding, output_head


def _get_module(parent: Any, name: str) -> Any:
    if hasattr(parent, name):
        return getattr(parent, name)
    try:
        return parent[name]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"expected module {name!r} under {type(parent).__name__}") from exc


def compute_global_channel_order(
    model: Any,
    *,
    group_size: int = 128,
    allow_untied_head: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Sort residual channels by a robust cross-layer input-column range score."""
    import torch

    core, layers, embedding, output_head = _architecture_parts(model)
    hidden_size = int(model.config.hidden_size)
    if hidden_size % group_size:
        raise ValueError(f"hidden_size={hidden_size} must be divisible by group_size={group_size}")
    tied = embedding.weight is output_head.weight
    if not tied and not allow_untied_head:
        raise ValueError("source model must already tie its input embedding and lm_head")
    if output_head.weight.ndim != 2 or output_head.weight.shape[1] != hidden_size:
        raise ValueError("output head must use the residual hidden dimension as its input")

    score = torch.zeros(hidden_size, dtype=torch.float32, device=embedding.weight.device)
    module_count = 0
    for layer in layers:
        modules = [
            _get_module(layer.self_attn, name) for name in INPUT_LINEAR_NAMES[:3]
        ] + [_get_module(layer.mlp, name) for name in INPUT_LINEAR_NAMES[3:]]
        for module in modules:
            if module.weight.ndim != 2 or module.weight.shape[1] != hidden_size:
                raise ValueError(
                    f"{module} is not a residual-space input linear with {hidden_size} columns"
                )
            column_max = module.weight.detach().float().abs().amax(dim=0)
            log_range = torch.log(column_max.clamp_min(1e-12))
            centered = log_range - log_range.median()
            robust_scale = centered.abs().median().clamp_min(1e-6)
            score.add_(centered / robust_scale)
            module_count += 1

    if module_count == 0:
        raise ValueError("no residual-space input linears were found")
    score.div_(module_count)
    order = torch.argsort(score, stable=True)
    ordered_scores = score.index_select(0, order)
    groups = ordered_scores.view(-1, group_size)
    group_ranges = groups.max(dim=1).values - groups.min(dim=1).values
    order_bytes = order.detach().cpu().to(torch.int64).numpy().tobytes()
    metadata = {
        "hidden_size": hidden_size,
        "group_size": group_size,
        "group_count": hidden_size // group_size,
        "input_linear_count": module_count,
        "embedding_head_tied": tied,
        "score_definition": (
            "mean across q/k/v/gate/up input projections of centered log per-column max-abs weight, "
            "robust-scaled by the median absolute deviation within each projection"
        ),
        "score_min": float(score.min()),
        "score_max": float(score.max()),
        "score_mean": float(score.mean()),
        "mean_within_group_score_range": float(group_ranges.mean()),
        "order_sha256": hashlib.sha256(order_bytes).hexdigest(),
        "order": order.detach().cpu().tolist(),
    }
    return order, metadata


def _permute_tensor_dimension_(tensor: Any, dimension: int, order: Any) -> None:
    if tensor.shape[dimension] != order.numel():
        raise ValueError(
            f"cannot permute dimension {dimension} of shape {tuple(tensor.shape)} "
            f"with order length {order.numel()}"
        )
    tensor.copy_(tensor.index_select(dimension, order))


def _permute_module_input_(module: Any, order: Any) -> None:
    _permute_tensor_dimension_(module.weight, 1, order)


def _permute_module_output_(module: Any, order: Any) -> None:
    _permute_tensor_dimension_(module.weight, 0, order)
    if getattr(module, "bias", None) is not None:
        _permute_tensor_dimension_(module.bias, 0, order)


def _permute_norm_(module: Any, order: Any) -> None:
    if getattr(module, "weight", None) is not None:
        _permute_tensor_dimension_(module.weight, 0, order)
    if getattr(module, "bias", None) is not None:
        _permute_tensor_dimension_(module.bias, 0, order)


def apply_global_hidden_permutation(
    model: Any,
    order: Any,
    *,
    allow_untied_head: bool = False,
) -> dict[str, Any]:
    """Permute residual paths and both embedding/head input dimensions."""
    import torch

    core, layers, embedding, output_head = _architecture_parts(model)
    hidden_size = int(model.config.hidden_size)
    order = order.to(device=embedding.weight.device, dtype=torch.long)
    if order.ndim != 1 or order.numel() != hidden_size:
        raise ValueError("permutation must be a one-dimensional hidden_size-long index tensor")
    if not torch.equal(torch.sort(order).values, torch.arange(hidden_size, device=order.device)):
        raise ValueError("order must contain every hidden channel exactly once")
    was_tied = embedding.weight is output_head.weight
    if not was_tied and not allow_untied_head:
        raise ValueError("refusing to transform a model whose embedding/head are not tied")
    if output_head.weight.ndim != 2 or output_head.weight.shape[1] != hidden_size:
        raise ValueError("output head must use the residual hidden dimension as its input")
    same_storage_before = (
        embedding.weight.untyped_storage().data_ptr()
        == output_head.weight.untyped_storage().data_ptr()
    )

    input_linear_count = 0
    output_linear_count = 0
    with torch.no_grad():
        # The same table serves token lookup and output projection; permuting its
        # hidden columns once keeps both uses tied by construction.
        _permute_tensor_dimension_(embedding.weight, 1, order)
        if not same_storage_before:
            _permute_tensor_dimension_(output_head.weight, 1, order)
        for layer in layers:
            for name in INPUT_LINEAR_NAMES[:3]:
                _permute_module_input_(_get_module(layer.self_attn, name), order)
                input_linear_count += 1
            for name in INPUT_LINEAR_NAMES[3:]:
                _permute_module_input_(_get_module(layer.mlp, name), order)
                input_linear_count += 1

            for name in OUTPUT_LINEAR_NAMES:
                parent = layer.self_attn if name == "o_proj" else layer.mlp
                _permute_module_output_(_get_module(parent, name), order)
                output_linear_count += 1
            _permute_norm_(layer.input_layernorm, order)
            _permute_norm_(layer.post_attention_layernorm, order)

        _permute_norm_(core.norm, order)

    still_tied = embedding.weight is output_head.weight
    same_storage = (
        embedding.weight.untyped_storage().data_ptr()
        == output_head.weight.untyped_storage().data_ptr()
    )
    return {
        "embedding_head_were_tied": was_tied,
        "embedding_head_remain_same_parameter": still_tied,
        "embedding_head_remain_same_storage": same_storage,
        "input_linear_count": input_linear_count,
        "output_linear_count": output_linear_count,
        "norm_count": 2 * len(layers) + 1,
        "permutation_applied_to_embedding_and_lm_head": True,
        "tied_alias_preserved_if_present": (not was_tied) or (still_tied and same_storage),
        "permutation_applied_to_all_residual_space_paths": (
            input_linear_count == 5 * len(layers)
            and output_linear_count == 2 * len(layers)
        ),
    }


def _finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_result(result: Mapping[str, Any], expected_gpu: str) -> dict[str, bool]:
    checks = {
        "dataset": result.get("dataset") == EXPECTED_DATASET,
        "seqlen": result.get("seqlen") == EXPECTED_SEQLEN,
        "segments": result.get("segments") == EXPECTED_SEGMENTS,
        "tokens": result.get("tokens") == EXPECTED_TOKENS,
        "dtype": result.get("dtype") == "bfloat16",
        "loader": result.get("loader") == "transformers",
        "physical_gpu": str(result.get("physical_gpu")) == expected_gpu,
        "visible_gpu_count": result.get("visible_gpu_count") == 1,
    }
    rows = result.get("segment_results")
    structure_ok = isinstance(rows, list) and len(rows) == EXPECTED_SEGMENTS
    if structure_ok:
        structure_ok = all(
            isinstance(row, Mapping)
            and row.get("segment") == index
            and row.get("tokens") == EXPECTED_SEQLEN - 1
            and isinstance(row.get("input_sha256"), str)
            and SHA256_PATTERN.fullmatch(row["input_sha256"]) is not None
            and _finite_positive(row.get("nll_sum"))
            for index, row in enumerate(rows)
        )
    checks["segment_structure"] = structure_ok
    mean_nll = result.get("mean_nll")
    ppl = result.get("perplexity")
    metrics_ok = _finite_positive(mean_nll) and _finite_positive(ppl)
    checks["finite_metrics"] = metrics_ok
    checks["ppl_matches_mean_nll"] = (
        metrics_ok and math.isclose(math.exp(mean_nll), ppl, rel_tol=1e-6, abs_tol=1e-9)
    )
    return checks


def evaluate_gate(
    baseline: Mapping[str, Any],
    permuted: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
    *,
    max_ppl_increase_percent: float = 0.1,
) -> dict[str, Any]:
    baseline_checks = _validate_result(baseline, expected_gpu="1")
    permuted_checks = _validate_result(permuted, expected_gpu="1")
    baseline_rows = baseline.get("segment_results", [])
    permuted_rows = permuted.get("segment_results", [])
    same_windows = (
        isinstance(baseline_rows, list)
        and isinstance(permuted_rows, list)
        and len(baseline_rows) == len(permuted_rows) == EXPECTED_SEGMENTS
        and all(
            isinstance(ref, Mapping)
            and isinstance(cur, Mapping)
            and ref.get("input_sha256") == cur.get("input_sha256")
            for ref, cur in zip(baseline_rows, permuted_rows, strict=True)
        )
    )
    rel_change = None
    if _finite_positive(baseline.get("perplexity")) and _finite_positive(
        permuted.get("perplexity")
    ):
        rel_change = (permuted["perplexity"] / baseline["perplexity"] - 1.0) * 100.0

    checks = {
        "baseline_protocol": all(baseline_checks.values()),
        "permuted_protocol": all(permuted_checks.values()),
        "same_token_windows": same_windows,
        "source_embedding_and_head_tied": (
            transform_metadata.get("embedding_head_were_tied") is True
        ),
        "embedding_and_head_remain_tied": (
            transform_metadata.get("embedding_head_remain_same_parameter") is True
            and transform_metadata.get("embedding_head_remain_same_storage") is True
        ),
        "complete_residual_permutation": (
            transform_metadata.get("permutation_applied_to_all_residual_space_paths") is True
            and transform_metadata.get("permutation_applied_to_embedding_and_lm_head") is True
        ),
        "within_ppl_limit": (
            rel_change is not None and rel_change <= max_ppl_increase_percent
        ),
    }
    return {
        "gate": "TFQC-Gate-0B2-tied-global-channel-permutation-BF16-equivalence-screen",
        "passed": all(checks.values()),
        "thresholds": {
            "max_relative_ppl_increase_percent": max_ppl_increase_percent,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "tokens": EXPECTED_TOKENS,
            "dtype": "bfloat16",
            "physical_gpu": "1",
        },
        "checks": checks,
        "baseline_checks": baseline_checks,
        "permuted_checks": permuted_checks,
        "metrics": {
            "baseline_ppl": baseline.get("perplexity"),
            "permuted_ppl": permuted.get("perplexity"),
            "relative_ppl_change_percent": rel_change,
        },
        "transform": dict(transform_metadata),
        "scope_limit": (
            "This only verifies BF16 function preservation and tied-storage behavior for one deterministic "
            "global permutation. It does not demonstrate lower W3 loss, an effective-bpw match, faster "
            "candidate construction, TFQC training gains, or methodological novelty."
        ),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate_ppl(model: Any, encoded: Any, device: Any, *, label: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    total_nll = 0.0
    total_tokens = 0
    rows: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    with torch.inference_mode():
        for index in range(EXPECTED_SEGMENTS):
            begin = index * EXPECTED_SEQLEN
            cpu_ids = encoded[:, begin : begin + EXPECTED_SEQLEN]
            input_ids = cpu_ids.to(device)
            logits = model(input_ids=input_ids, use_cache=False).logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                reduction="sum",
            )
            nll_value = float(nll)
            total_nll += nll_value
            total_tokens += shift_labels.numel()
            rows.append(
                {
                    "segment": index,
                    "tokens": shift_labels.numel(),
                    "nll_sum": nll_value,
                    "input_sha256": hashlib.sha256(cpu_ids.numpy().tobytes()).hexdigest(),
                }
            )
    torch.cuda.synchronize(device)
    mean_nll = total_nll / total_tokens
    return {
        "label": label,
        "dataset": EXPECTED_DATASET,
        "seqlen": EXPECTED_SEQLEN,
        "segments": EXPECTED_SEGMENTS,
        "tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "visible_gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(device),
        "elapsed_seconds": time.time() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "segment_results": rows,
    }


def run_gate(model_path: Path, output_dir: Path, physical_gpu: str, group_size: int) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must expose exactly the requested physical GPU; "
            f"expected {physical_gpu!r}, got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the evaluator requires exactly one visible CUDA device")
    if not model_path.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_path}")
    output_paths = (
        output_dir / "baseline_wikitext2_validation.json",
        output_dir / "permuted_wikitext2_validation.json",
        output_dir / "tfqc_tied_global_perm_gate0b2_20260918-161000.json",
    )
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(f"refusing to overwrite result files: {existing_outputs}")
    output_dir.mkdir(parents=True, exist_ok=True)

    tensor_files = sorted(model_path.glob("*.safetensors"))
    if not tensor_files:
        raise FileNotFoundError(f"no safetensors model shards found in {model_path}")
    source_files = {
        file.name: {"bytes": file.stat().st_size, "sha256": _sha256_file(file)}
        for file in tensor_files
    }
    config_path = model_path / "config.json"
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device("cuda:0")
    torch.cuda.init()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.config.use_cache = False

    source_config_tied = bool(source_config.get("tie_word_embeddings", False))
    loaded_tied = bool(getattr(model.config, "tie_word_embeddings", False))
    before_alias = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    if not source_config_tied or not loaded_tied or not before_alias:
        raise RuntimeError(
            "the source model must load with tie_word_embeddings=true and an actually shared parameter"
        )

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if encoded.shape[1] // EXPECTED_SEQLEN < EXPECTED_SEGMENTS:
        raise RuntimeError("WikiText-2 validation has fewer than eight full 2048-token windows")

    baseline = _evaluate_ppl(model, encoded, device, label="unpermuted-tied-reference")
    order, order_metadata = compute_global_channel_order(model, group_size=group_size)
    transform_metadata = apply_global_hidden_permutation(model, order)
    transform_metadata.update(order_metadata)
    transform_metadata.update(
        {
            "source_config_tie_word_embeddings": source_config_tied,
            "loaded_config_tie_word_embeddings": loaded_tied,
            "source_model_files": source_files,
            "source_config_sha256": _sha256_file(config_path),
        }
    )
    permuted = _evaluate_ppl(model, encoded, device, label="globally-permuted-tied-candidate")
    transform_metadata["loaded_config_tie_word_embeddings_after"] = bool(
        getattr(model.config, "tie_word_embeddings", False)
    )

    baseline["model"] = str(model_path)
    permuted["model"] = str(model_path)
    baseline_path = output_dir / "baseline_wikitext2_validation.json"
    permuted_path = output_dir / "permuted_wikitext2_validation.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    permuted_path.write_text(json.dumps(permuted, indent=2) + "\n", encoding="utf-8")

    gate = evaluate_gate(baseline, permuted, transform_metadata)
    gate_path = output_dir / "tfqc_tied_global_perm_gate0b2_20260918-161000.json"
    gate_path.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="1")
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()
    result = run_gate(args.model, args.output_dir, args.physical_gpu, args.group_size)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
