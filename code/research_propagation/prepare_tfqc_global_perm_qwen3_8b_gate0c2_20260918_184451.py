#!/usr/bin/env python3
"""Export an untied Qwen3-8B permutation only after BF16 validation equivalence passes."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from evaluate_tfqc_tied_global_perm_gate0b2_20260918_161000 import (
    apply_global_hidden_permutation,
    compute_global_channel_order,
)


EXPECTED_DATASET = "wikitext-2-raw-v1:validation"
EXPECTED_SEQLEN = 2048
EXPECTED_SEGMENTS = 8
EXPECTED_TOKENS = EXPECTED_SEGMENTS * (EXPECTED_SEQLEN - 1)
MAX_PPL_INCREASE_PERCENT = 0.1
MAX_PROMPT_LOGIT_ABS = 1.0
MAX_PROMPT_LOGIT_MEAN_ABS = 0.1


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


def _logit_metrics(reference: Any, candidate: Any) -> dict[str, float]:
    absolute = (candidate.float() - reference.float()).abs()
    return {
        "max_absolute_error": float(absolute.max()),
        "mean_absolute_error": float(absolute.mean()),
    }


def _valid_ppl_result(result: dict[str, Any], *, expected_physical_gpu: str = "1") -> bool:
    if (
        result.get("dataset") != EXPECTED_DATASET
        or result.get("seqlen") != EXPECTED_SEQLEN
        or result.get("segments") != EXPECTED_SEGMENTS
        or result.get("tokens") != EXPECTED_TOKENS
        or result.get("dtype") != "bfloat16"
        or result.get("loader") != "transformers"
        or result.get("physical_gpu") != expected_physical_gpu
        or not isinstance(result.get("perplexity"), (int, float))
        or not math.isfinite(float(result["perplexity"]))
        or float(result["perplexity"]) <= 0
    ):
        return False
    rows = result.get("segment_results")
    if not isinstance(rows, list) or len(rows) != EXPECTED_SEGMENTS:
        return False
    return all(
        isinstance(row, dict)
        and row.get("segment") == index
        and row.get("tokens") == EXPECTED_SEQLEN - 1
        and isinstance(row.get("input_sha256"), str)
        and len(row["input_sha256"]) == 64
        for index, row in enumerate(rows)
    )


def evaluate_bf16_screen(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    prompt_logits: dict[str, float],
    *,
    expected_physical_gpu: str = "1",
) -> dict[str, Any]:
    baseline_ppl = float(baseline.get("perplexity", math.nan))
    candidate_ppl = float(candidate.get("perplexity", math.nan))
    relative_change = (
        100.0 * (candidate_ppl / baseline_ppl - 1.0)
        if math.isfinite(baseline_ppl) and baseline_ppl > 0 and math.isfinite(candidate_ppl)
        else math.nan
    )
    base_rows = baseline.get("segment_results", [])
    candidate_rows = candidate.get("segment_results", [])
    same_tokens = (
        isinstance(base_rows, list)
        and isinstance(candidate_rows, list)
        and len(base_rows) == len(candidate_rows) == EXPECTED_SEGMENTS
        and all(
            isinstance(left, dict)
            and isinstance(right, dict)
            and
            left.get("input_sha256") == right.get("input_sha256")
            and left.get("segment") == right.get("segment")
            and left.get("tokens") == right.get("tokens")
            for left, right in zip(base_rows, candidate_rows, strict=True)
        )
    )
    checks = {
        "baseline_wikitext_validation_protocol": _valid_ppl_result(
            baseline, expected_physical_gpu=expected_physical_gpu
        ),
        "candidate_wikitext_validation_protocol": _valid_ppl_result(
            candidate, expected_physical_gpu=expected_physical_gpu
        ),
        "same_validation_tokens": same_tokens,
        "prompt_logit_max_error_within_limit": (
            prompt_logits.get("max_absolute_error", math.inf) <= MAX_PROMPT_LOGIT_ABS
        ),
        "prompt_logit_mean_error_within_limit": (
            prompt_logits.get("mean_absolute_error", math.inf) <= MAX_PROMPT_LOGIT_MEAN_ABS
        ),
        "candidate_bf16_ppl_within_limit": (
            math.isfinite(relative_change) and relative_change <= MAX_PPL_INCREASE_PERCENT
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "max_bf16_validation_ppl_increase_percent": MAX_PPL_INCREASE_PERCENT,
            "max_prompt_logit_absolute_error": MAX_PROMPT_LOGIT_ABS,
            "max_prompt_logit_mean_absolute_error": MAX_PROMPT_LOGIT_MEAN_ABS,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "tokens": EXPECTED_TOKENS,
            "expected_physical_gpu": expected_physical_gpu,
        },
        "metrics": {
            "baseline_bf16_ppl": baseline_ppl if math.isfinite(baseline_ppl) else None,
            "candidate_bf16_ppl": candidate_ppl if math.isfinite(candidate_ppl) else None,
            "candidate_ppl_change_percent": (
                relative_change if math.isfinite(relative_change) else None
            ),
            "prompt_logit_max_absolute_error": prompt_logits.get("max_absolute_error"),
            "prompt_logit_mean_absolute_error": prompt_logits.get("mean_absolute_error"),
            "validation_tokens": EXPECTED_TOKENS,
        },
    }


def _evaluate_validation_ppl(model: Any, encoded: Any, device: Any) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    segment_results: list[dict[str, Any]] = []
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for index in range(EXPECTED_SEGMENTS):
            begin = index * EXPECTED_SEQLEN
            input_ids = encoded[:, begin : begin + EXPECTED_SEQLEN].to(device)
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
            total_tokens += int(shift_labels.numel())
            segment_results.append(
                {
                    "segment": index,
                    "tokens": int(shift_labels.numel()),
                    "nll_sum": nll_value,
                    "input_sha256": hashlib.sha256(
                        input_ids.cpu().numpy().tobytes()
                    ).hexdigest(),
                }
            )
            del input_ids, logits, shift_logits, shift_labels, nll

    mean_nll = total_nll / total_tokens
    return {
        "dataset": EXPECTED_DATASET,
        "seqlen": EXPECTED_SEQLEN,
        "segments": EXPECTED_SEGMENTS,
        "tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "segment_results": segment_results,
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
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be exactly {physical_gpu!r}, "
            f"got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("export requires exactly one visible CUDA device")
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    if output_dir.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite an existing checkpoint or manifest")

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3" or config.get("tie_word_embeddings") is not False:
        raise ValueError("this gate expects an untied Qwen3 checkpoint")
    source_files = _model_files(model_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if encoded.shape[1] < EXPECTED_SEGMENTS * EXPECTED_SEQLEN:
        raise RuntimeError("WikiText-2 validation has fewer than eight complete windows")

    torch.cuda.init()
    device = torch.device("cuda:0")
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
        raise RuntimeError("source checkpoint unexpectedly shares embedding and lm_head storage")

    prompt_ids = tokenizer(
        "A residual-channel permutation must preserve the model's next-token distribution.",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[:, :64].to(device)
    with torch.inference_mode():
        reference_logits = model(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    baseline_validation = _evaluate_validation_ppl(model, encoded, device)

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
        raise RuntimeError("both independent embedding and lm_head were not permuted")
    if transform_metadata["embedding_head_remain_same_parameter"]:
        raise RuntimeError("untied source embedding and lm_head must remain independent")

    with torch.inference_mode():
        candidate_logits = model(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    prompt_metrics = _logit_metrics(reference_logits, candidate_logits)
    candidate_validation = _evaluate_validation_ppl(model, encoded, device)
    screen = evaluate_bf16_screen(baseline_validation, candidate_validation, prompt_metrics)
    if not screen["passed"]:
        raise RuntimeError(f"BF16 validation-equivalence gate failed: {screen}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False)
    model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(output_dir)
    exported_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    if exported_config.get("tie_word_embeddings") is not False:
        raise RuntimeError("serialization changed the untied embedding/head configuration")

    del model, embedding, output_head, order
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
        raise RuntimeError("round-trip export unexpectedly tied embedding and lm_head")
    with torch.inference_mode():
        roundtrip_logits = reloaded(input_ids=prompt_ids, use_cache=False).logits.float().cpu()
    roundtrip_prompt_metrics = _logit_metrics(candidate_logits, roundtrip_logits)
    roundtrip_validation = _evaluate_validation_ppl(reloaded, encoded, device)
    roundtrip_ppl_change = 100.0 * (
        roundtrip_validation["perplexity"] / candidate_validation["perplexity"] - 1.0
    )
    if (
        roundtrip_prompt_metrics["max_absolute_error"] > MAX_PROMPT_LOGIT_ABS
        or roundtrip_prompt_metrics["mean_absolute_error"] > MAX_PROMPT_LOGIT_MEAN_ABS
        or abs(roundtrip_ppl_change) > 0.01
        or [
            (row["segment"], row["tokens"], row["input_sha256"])
            for row in roundtrip_validation["segment_results"]
        ]
        != [
            (row["segment"], row["tokens"], row["input_sha256"])
            for row in candidate_validation["segment_results"]
        ]
    ):
        raise RuntimeError("BF16 serialization round-trip changed prompt logits or validation PPL")

    del reloaded, tokenizer, reloaded_embedding, reloaded_head
    gc.collect()
    torch.cuda.empty_cache()
    manifest = {
        "gate": "TFQC-Gate-0C2-untied-Qwen3-8B-global-residual-permutation-export",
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
        "bf16_validation_screen": screen,
        "serialization_roundtrip": {
            "embedding_head_remain_untied": roundtrip_untied,
            "prompt_logits": roundtrip_prompt_metrics,
            "validation_ppl": roundtrip_validation["perplexity"],
            "validation_ppl_change_percent": roundtrip_ppl_change,
        },
        "serialized_model_tie_word_embeddings": exported_config.get("tie_word_embeddings"),
        "exported_model": str(output_dir.resolve()),
        "physical_gpu": physical_gpu,
        "visible_gpu_count": 1,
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
