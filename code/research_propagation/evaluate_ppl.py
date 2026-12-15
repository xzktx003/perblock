#!/usr/bin/env python3
"""Evaluate fixed-length WikiText-2 perplexity for FP or quantized checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from datasets import load_dataset
import torch
import torch.nn.functional as F
from qwen35_loader import load_transformers_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument(
        "--dataset",
        choices=("wikitext2", "c4"),
        default="wikitext2",
        help="Evaluation corpus. C4 requires --c4-arrow and an explicit --max-samples.",
    )
    parser.add_argument(
        "--c4-arrow",
        type=Path,
        help="Local Arrow file for the standard C4 validation split.",
    )
    parser.add_argument(
        "--wikitext-arrow",
        type=Path,
        help="Optional local Arrow file for the pinned WikiText-2 split.",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
        help="Use validation for model selection and test only for frozen final reporting.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-map", default=None, help="Transformers device map, e.g. auto for multi-GPU evaluation")
    parser.add_argument("--max-memory-per-gpu", default=None, help="Per-GPU Transformers placement limit, e.g. 24GiB")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--loader",
        choices=("transformers", "gptqmodel"),
        default="transformers",
        help="Checkpoint loader. Use gptqmodel for native GPTQModel deployment checkpoints.",
    )
    parser.add_argument(
        "--gptq-backend",
        default="torch",
        help="GPTQModel inference backend when --loader gptqmodel is selected.",
    )
    parser.add_argument(
        "--gptq-qwen35-compat",
        action="store_true",
        help="Use an explicit Qwen3.5 module map with GPTQModel 5.4.x.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seqlen != 2048:
        raise ValueError("repository experiment protocol requires --seqlen 2048")
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.max_memory_per_gpu and args.device_map is None:
        raise ValueError("--max-memory-per-gpu requires --device-map")
    max_memory = (
        {index: args.max_memory_per_gpu for index in range(torch.cuda.device_count())}
        | {"cpu": "128GiB"}
        if args.max_memory_per_gpu
        else None
    )

    gptq_wrapper = None
    if args.loader == "gptqmodel":
        if args.gptq_qwen35_compat:
            from gptqmodel import BACKEND
            from gptqmodel.models.definitions.qwen3_next import Qwen3NextGPTQ
            from research_propagation.quantize_gptqmodel_v7_baseline import QWEN35_MODULE_TREE

            backend = {item.value: item for item in BACKEND}[args.gptq_backend]
            Qwen3NextGPTQ.layer_modules_strict = False
            Qwen3NextGPTQ.module_tree = QWEN35_MODULE_TREE
            # Qwen3.5-9B is dense; GPTQModel's Qwen3-Next definition assumes
            # every config has num_experts, which Qwen3_5TextConfig omits.
            # The custom module tree below has no expert placeholders, so skip
            # the dynamic-MoE expansion for this compatibility path.
            Qwen3NextGPTQ.dynamic_expert_index = None
            gptq_wrapper = Qwen3NextGPTQ.from_quantized(
                args.model,
                device=str(device),
                backend=backend,
                trust_remote_code=args.trust_remote_code,
            )
        else:
            from gptqmodel import GPTQModel

            gptq_wrapper = GPTQModel.load(
                args.model,
                device=str(device),
                backend=args.gptq_backend,
                trust_remote_code=args.trust_remote_code,
            )
        tokenizer = gptq_wrapper.tokenizer
        model = gptq_wrapper.model
    else:
        tokenizer, model = load_transformers_model(
            args.model,
            dtype=dtype,
            device=device,
            trust_remote_code=args.trust_remote_code,
            device_map=args.device_map,
            max_memory=max_memory,
        )
    model.eval()
    if args.dataset == "wikitext2":
        arrow_path = args.wikitext_arrow
        if arrow_path is not None:
            if not arrow_path.is_file():
                raise FileNotFoundError(f"WikiText Arrow file does not exist: {arrow_path}")
            from datasets import Dataset

            dataset = Dataset.from_file(str(arrow_path))
        else:
            try:
                dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=args.split)
            except Exception as error:
                # datasets 2.x can route the cached `wikitext` repository
                # revision through hf:// URIs that newer huggingface_hub
                # versions reject. Fall back only for that URI parser failure,
                # and only to the exact revision already present in the local
                # cache. This preserves the canonical corpus and split.
                if error.__class__.__name__ != "HfUriError":
                    raise
                cache_root = Path(os.environ.get(
                    "HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets"
                ))
                arrow_name = f"wikitext-{args.split}.arrow"
                revision = "b08601e04326c79dfdd32d625aee71d232d685c3"
                candidates = [
                    cache_root / dataset_name / "wikitext-2-raw-v1" / "0.0.0" / revision / arrow_name
                    for dataset_name in ("wikitext", "Salesforce___wikitext")
                ]
                local_arrow = next((path for path in candidates if path.is_file()), None)
                if local_arrow is None:
                    raise
                from datasets import Dataset

                arrow_path = local_arrow
                dataset = Dataset.from_file(str(arrow_path))
        text = "\n\n".join(dataset["text"])
        dataset_label = f"wikitext-2-raw-v1:{args.split}"
    else:
        if args.split != "validation":
            raise ValueError("C4 selection protocol only supports --split validation")
        if args.c4_arrow is None or not args.c4_arrow.is_file():
            raise ValueError("C4 evaluation requires an existing --c4-arrow file")
        if args.max_samples is None:
            raise ValueError("C4 evaluation requires an explicit --max-samples budget")
        from datasets import Dataset

        dataset = Dataset.from_file(str(args.c4_arrow))
        target_tokens = args.max_samples * args.seqlen
        # English C4 averages far fewer than 12 characters per token.  Gather a
        # bounded prefix before tokenization so selection never materializes the
        # complete 45k-document corpus or silently changes its document order.
        target_characters = target_tokens * 12
        documents: list[str] = []
        character_count = 0
        for item in dataset:
            document = str(item["text"])
            documents.append(document)
            character_count += len(document) + 2
            if character_count >= target_characters:
                break
        text = "\n\n".join(documents)
        dataset_label = "allenai/c4:validation"
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    total_segments = encoded.shape[1] // args.seqlen
    if args.max_samples is not None:
        total_segments = min(total_segments, args.max_samples)
    if total_segments <= 0:
        raise RuntimeError(
            f"WikiText-2 {args.split} split did not contain a complete evaluation segment"
        )

    total_nll = 0.0
    total_tokens = 0
    segment_results = []
    started = time.time()
    with torch.inference_mode():
        for index in range(total_segments):
            begin = index * args.seqlen
            input_ids = encoded[:, begin : begin + args.seqlen].to(device)
            logits = model(input_ids=input_ids, use_cache=False).logits.float()
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(
                    f"model produced non-finite logits on {dataset_label} segment {index}"
                )
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous().to(logits.device)
            nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                reduction="sum",
            )
            if not torch.isfinite(nll).item():
                raise RuntimeError(
                    f"non-finite NLL on {dataset_label} segment {index}"
                )
            total_nll += float(nll)
            total_tokens += shift_labels.numel()
            segment_results.append({
                "segment": index, "tokens": shift_labels.numel(), "nll_sum": float(nll),
                "input_sha256": hashlib.sha256(input_ids.cpu().numpy().tobytes()).hexdigest(),
            })

    mean_nll = total_nll / total_tokens
    result = {
        "model": args.model,
        "dataset": dataset_label,
        "dataset_source_file": str(arrow_path.resolve()) if args.dataset == "wikitext2" and arrow_path else None,
        "seqlen": args.seqlen,
        "segments": total_segments,
        "tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "dtype": args.dtype,
        "loader": args.loader,
        "gptq_backend": args.gptq_backend if args.loader == "gptqmodel" else None,
        "elapsed_seconds": time.time() - started,
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_map": args.device_map,
        "max_memory_per_gpu": args.max_memory_per_gpu,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
        ),
        "peak_cuda_reserved_bytes": (
            torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
        ),
        "segment_results": segment_results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
