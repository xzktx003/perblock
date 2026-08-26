#!/usr/bin/env python3
"""Evaluate fixed-length WikiText-2 perplexity for FP or quantized checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from datasets import load_dataset
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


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
        "--split",
        choices=("validation", "test"),
        default="test",
        help="Use validation for model selection and test only for frozen final reporting.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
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

    gptq_wrapper = None
    if args.loader == "gptqmodel":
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
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=True,
        ).to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if args.dataset == "wikitext2":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=args.split)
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
    started = time.time()
    with torch.inference_mode():
        for index in range(total_segments):
            begin = index * args.seqlen
            input_ids = encoded[:, begin : begin + args.seqlen].to(device)
            logits = model(input_ids=input_ids, use_cache=False).logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                reduction="sum",
            )
            total_nll += float(nll)
            total_tokens += shift_labels.numel()

    mean_nll = total_nll / total_tokens
    result = {
        "model": args.model,
        "dataset": dataset_label,
        "seqlen": args.seqlen,
        "segments": total_segments,
        "tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "dtype": args.dtype,
        "loader": args.loader,
        "gptq_backend": args.gptq_backend if args.loader == "gptqmodel" else None,
        "elapsed_seconds": time.time() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
