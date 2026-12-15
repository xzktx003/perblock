#!/usr/bin/env python3
"""Screen an in-memory tied QuaRot output head on the fixed WikiText-2 prefix."""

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


def tie_output_to_input_embedding(model: Any) -> dict[str, Any]:
    """Alias the LM head parameter to the input embedding parameter in memory."""
    input_embedding = model.get_input_embeddings()
    output_embedding = model.get_output_embeddings()
    if input_embedding is None or output_embedding is None:
        raise ValueError("model must expose both input embeddings and an output head")

    input_weight = input_embedding.weight
    output_weight = output_embedding.weight
    if tuple(input_weight.shape) != tuple(output_weight.shape):
        raise ValueError(
            "input embedding and output head must have the same shape before tying: "
            f"{tuple(input_weight.shape)} != {tuple(output_weight.shape)}"
        )
    if input_weight.dtype != output_weight.dtype:
        raise ValueError(
            "input embedding and output head must have the same dtype before tying: "
            f"{input_weight.dtype} != {output_weight.dtype}"
        )

    was_same_parameter = output_weight is input_weight
    output_embedding.weight = input_weight
    if hasattr(model, "config"):
        model.config.tie_word_embeddings = True

    same_parameter = output_embedding.weight is input_embedding.weight
    same_storage = (
        output_embedding.weight.untyped_storage().data_ptr()
        == input_embedding.weight.untyped_storage().data_ptr()
        if hasattr(output_embedding.weight, "untyped_storage")
        else same_parameter
    )
    return {
        "head_was_distinct_from_embedding": not was_same_parameter,
        "head_is_embedding_parameter": same_parameter,
        "head_shares_embedding_storage": same_storage,
        "embedding_shape": list(input_weight.shape),
        "head_shape": list(output_embedding.weight.shape),
        "dtype": str(input_weight.dtype),
    }


def _finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_ppl_result(
    result: Mapping[str, Any], *, expected_physical_gpu: str | None
) -> dict[str, bool]:
    checks = {
        "dataset": result.get("dataset") == EXPECTED_DATASET,
        "seqlen": result.get("seqlen") == EXPECTED_SEQLEN,
        "segments": result.get("segments") == EXPECTED_SEGMENTS,
        "tokens": result.get("tokens") == EXPECTED_TOKENS,
        "dtype": result.get("dtype") == "bfloat16",
        "loader": result.get("loader") == "transformers",
        "physical_gpu": (
            str(result.get("physical_gpu")) == expected_physical_gpu
            if expected_physical_gpu is not None
            else bool(result.get("physical_gpu"))
        ),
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
    perplexity = result.get("perplexity")
    metrics_ok = _finite_positive(mean_nll) and _finite_positive(perplexity)
    checks["finite_metrics"] = metrics_ok
    checks["ppl_matches_mean_nll"] = (
        metrics_ok and math.isclose(math.exp(mean_nll), perplexity, rel_tol=1e-6, abs_tol=1e-9)
    )
    return checks


def evaluate_pair_results(
    reference: Mapping[str, Any],
    untied_quarot: Mapping[str, Any],
    tied_quarot: Mapping[str, Any],
    *,
    max_ppl_increase_percent: float = 1.0,
) -> dict[str, Any]:
    """Apply the frozen tied-head quality gate against both existing controls."""
    reference_checks = _validate_ppl_result(reference, expected_physical_gpu="0")
    untied_checks = _validate_ppl_result(untied_quarot, expected_physical_gpu="0")
    tied_checks = _validate_ppl_result(tied_quarot, expected_physical_gpu="1")

    reference_rows = reference.get("segment_results", [])
    untied_rows = untied_quarot.get("segment_results", [])
    tied_rows = tied_quarot.get("segment_results", [])
    same_windows = (
        isinstance(reference_rows, list)
        and isinstance(untied_rows, list)
        and isinstance(tied_rows, list)
        and len(reference_rows) == len(untied_rows) == len(tied_rows) == EXPECTED_SEGMENTS
        and all(
            isinstance(ref, Mapping)
            and isinstance(untied, Mapping)
            and isinstance(tied, Mapping)
            and ref.get("input_sha256") == untied.get("input_sha256") == tied.get("input_sha256")
            for ref, untied, tied in zip(reference_rows, untied_rows, tied_rows, strict=True)
        )
    )

    tie_metadata = tied_quarot.get("tie_metadata")
    tie_verified = (
        isinstance(tie_metadata, Mapping)
        and tie_metadata.get("head_was_distinct_from_embedding") is True
        and tie_metadata.get("head_is_embedding_parameter") is True
        and tie_metadata.get("head_shares_embedding_storage") is True
        and tie_metadata.get("config_tie_word_embeddings_before") is False
        and tie_metadata.get("config_tie_word_embeddings_after") is True
    )

    def relative_change(candidate: Mapping[str, Any], control: Mapping[str, Any]) -> float | None:
        candidate_ppl = candidate.get("perplexity")
        control_ppl = control.get("perplexity")
        if not _finite_positive(candidate_ppl) or not _finite_positive(control_ppl):
            return None
        return (candidate_ppl / control_ppl - 1.0) * 100.0

    vs_reference = relative_change(tied_quarot, reference)
    vs_untied = relative_change(tied_quarot, untied_quarot)
    checks = {
        "reference_protocol": all(reference_checks.values()),
        "untied_quarot_protocol": all(untied_checks.values()),
        "tied_quarot_protocol": all(tied_checks.values()),
        "same_token_windows": same_windows,
        "head_embedding_alias_verified": tie_verified,
        "within_limit_vs_original": (
            vs_reference is not None and vs_reference <= max_ppl_increase_percent
        ),
        "within_limit_vs_untied_quarot": (
            vs_untied is not None and vs_untied <= max_ppl_increase_percent
        ),
    }
    return {
        "gate": "TFQC-Gate-0B1-QuaRot-in-memory-tied-head-short-WikiText2-validation-PPL",
        "passed": all(checks.values()),
        "thresholds": {
            "max_relative_ppl_increase_percent_vs_each_control": max_ppl_increase_percent,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "tokens": EXPECTED_TOKENS,
            "dtype": "bfloat16",
            "reference_and_untied_physical_gpu": "0",
            "tied_candidate_physical_gpu": "1",
        },
        "checks": checks,
        "reference_checks": reference_checks,
        "untied_quarot_checks": untied_checks,
        "tied_quarot_checks": tied_checks,
        "metrics": {
            "reference_ppl": reference.get("perplexity"),
            "untied_quarot_ppl": untied_quarot.get("perplexity"),
            "tied_quarot_ppl": tied_quarot.get("perplexity"),
            "tied_relative_to_reference_percent": vs_reference,
            "tied_relative_to_untied_quarot_percent": vs_untied,
        },
        "scope_limit": (
            "This is only an in-memory BF16 quality screen for directly tying the QuaRot output head "
            "to the input embedding. A pass permits a separately gated W3 test; it does not validate "
            "W3 quality, TFQC training, deployment serialization, or method novelty."
        ),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_tied_head_ppl(model_path: Path, output_path: Path, physical_gpu: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must expose exactly the requested physical GPU; "
            f"expected {physical_gpu!r}, got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the tied-head evaluator requires exactly one visible CUDA device")
    if not model_path.is_dir():
        raise FileNotFoundError(f"QuaRot model directory not found: {model_path}")

    tensor_files = sorted(model_path.glob("*.safetensors"))
    if not tensor_files:
        raise FileNotFoundError(f"no safetensors model shards found in {model_path}")
    source_hashes = {
        file.name: {"bytes": file.stat().st_size, "sha256": _sha256_file(file)}
        for file in tensor_files
    }
    config_path = model_path / "config.json"
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    source_config_sha256 = _sha256_file(config_path)

    device = torch.device("cuda:0")
    # Availability/device-count checks do not necessarily initialize CUDA's context.
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    config_tied_before = bool(getattr(model.config, "tie_word_embeddings", False))
    tie_metadata = tie_output_to_input_embedding(model)
    tie_metadata["config_tie_word_embeddings_before"] = config_tied_before
    tie_metadata["config_tie_word_embeddings_after"] = bool(
        getattr(model.config, "tie_word_embeddings", False)
    )
    if not tie_metadata["head_is_embedding_parameter"] or not tie_metadata[
        "head_shares_embedding_storage"
    ]:
        raise RuntimeError("LM head and token embedding did not become a verified shared parameter")
    torch.cuda.empty_cache()
    model.config.use_cache = False

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    total_segments = encoded.shape[1] // EXPECTED_SEQLEN
    if total_segments < EXPECTED_SEGMENTS:
        raise RuntimeError(
            f"WikiText-2 validation produced only {total_segments} complete segments; "
            f"expected at least {EXPECTED_SEGMENTS}"
        )

    total_nll = 0.0
    total_tokens = 0
    segment_results: list[dict[str, Any]] = []
    started = time.time()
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
            total_tokens += shift_labels.numel()
            segment_results.append(
                {
                    "segment": index,
                    "tokens": shift_labels.numel(),
                    "nll_sum": nll_value,
                    "input_sha256": hashlib.sha256(
                        input_ids.cpu().numpy().tobytes()
                    ).hexdigest(),
                }
            )

    torch.cuda.synchronize(device)
    mean_nll = total_nll / total_tokens
    result = {
        "model": str(model_path),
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
        "source_config_tie_word_embeddings": source_config.get("tie_word_embeddings"),
        "source_config_sha256": source_config_sha256,
        "source_tensor_files": source_hashes,
        "tie_metadata": tie_metadata,
        "segment_results": segment_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="evaluate the in-memory tied-head model")
    run_parser.add_argument("--model", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--physical-gpu", default="1")

    compare_parser = subparsers.add_parser("compare", help="apply the frozen Gate-0B1 contract")
    compare_parser.add_argument("--reference-result", type=Path, required=True)
    compare_parser.add_argument("--untied-result", type=Path, required=True)
    compare_parser.add_argument("--tied-result", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path, required=True)
    compare_parser.add_argument("--max-ppl-increase-percent", type=float, default=1.0)

    args = parser.parse_args()
    if args.command == "run":
        result = run_tied_head_ppl(args.model, args.output, args.physical_gpu)
        print(json.dumps(result, indent=2))
        return

    result = evaluate_pair_results(
        _read_json(args.reference_result),
        _read_json(args.untied_result),
        _read_json(args.tied_result),
        max_ppl_increase_percent=args.max_ppl_increase_percent,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
