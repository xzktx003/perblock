#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cross-domain CE/PPL for FP and quantized models.")
    parser.add_argument("--fp-model", required=True, help="Floating-point base model path.")
    parser.add_argument(
        "--quant-model",
        action="append",
        required=True,
        help="Quant model spec in the form name=path.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Dataset spec in the form name=path_or_alias. Aliases: wikitext2_train, wikitext2_test.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--max-samples", type=int, default=128, help="Max samples per dataset.")
    parser.add_argument("--max-length", type=int, default=512, help="Max token length per sample.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def parse_name_map(specs: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid spec: {spec}")
        name, value = spec.split("=", 1)
        parsed[name.strip()] = value.strip()
    return parsed


def load_wikitext_split(split: str) -> list[str]:
    dataset = None
    cache_roots = [
        Path.home() / ".cache" / "huggingface" / "datasets",
        Path("/data01/home/chenzx/.cache/huggingface/datasets"),
    ]
    for cache_root in cache_roots:
        local_arrow_pattern = cache_root / "wikitext" / "wikitext-2-raw-v1" / "0.0.0"
        if local_arrow_pattern.exists():
            arrow_files = sorted(local_arrow_pattern.glob(f"*/wikitext-{split}.arrow"))
            if arrow_files:
                dataset = Dataset.from_file(str(arrow_files[-1]))
                break
    if dataset is None:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split, keep_in_memory=True)
    return [text for text in dataset["text"] if text and text.strip()]


def load_texts(dataset_spec: str) -> list[str]:
    if dataset_spec == "wikitext2_train":
        return load_wikitext_split("train")
    if dataset_spec == "wikitext2_test":
        return load_wikitext_split("test")
    path = Path(dataset_spec)
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
    return texts


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def load_model(model_path: str, device: str, dtype: torch.dtype, trust_remote_code: bool):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        device_map=device,
    )
    model.eval()
    return model


@torch.inference_mode()
def evaluate_dataset(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    device: str,
    max_samples: int,
    max_length: int,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    sample_metrics: list[dict[str, Any]] = []
    for sample_idx, text in enumerate(texts[:max_samples]):
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        if input_ids.shape[-1] < 2:
            continue

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits[:, :-1, :].contiguous()
        labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), reduction="sum")
        n_tokens = int(labels.numel())
        total_nll += float(loss.detach().float().item())
        total_tokens += n_tokens
        sample_metrics.append(
            {
                "sample_index": sample_idx,
                "num_tokens": int(input_ids.shape[-1]),
                "nll_sum": float(loss.detach().float().item()),
                "avg_ce": float(loss.detach().float().item() / max(n_tokens, 1)),
            }
        )

    avg_ce = total_nll / max(total_tokens, 1)
    ppl = math.exp(avg_ce)
    return {
        "num_samples": len(sample_metrics),
        "num_eval_tokens": total_tokens,
        "avg_ce": avg_ce,
        "ppl": ppl,
        "sample_metrics": sample_metrics,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    quant_models = parse_name_map(args.quant_model)
    datasets = parse_name_map(args.dataset)
    dtype = get_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.fp_model, trust_remote_code=args.trust_remote_code)

    results: dict[str, Any] = {
        "fp_model": args.fp_model,
        "quant_models": quant_models,
        "datasets": datasets,
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "results": {},
    }

    fp_model = load_model(args.fp_model, args.device, dtype, args.trust_remote_code)
    fp_metrics: dict[str, dict[str, Any]] = {}
    for dataset_name, dataset_spec in datasets.items():
        texts = load_texts(dataset_spec)
        fp_metrics[dataset_name] = evaluate_dataset(
            fp_model,
            tokenizer,
            texts,
            args.device,
            args.max_samples,
            args.max_length,
        )
    del fp_model
    torch.cuda.empty_cache()

    results["results"]["fp"] = fp_metrics

    for model_name, model_path in quant_models.items():
        quant_model = load_model(model_path, args.device, dtype, args.trust_remote_code)
        model_metrics: dict[str, dict[str, Any]] = {}
        for dataset_name, dataset_spec in datasets.items():
            texts = load_texts(dataset_spec)
            eval_result = evaluate_dataset(
                quant_model,
                tokenizer,
                texts,
                args.device,
                args.max_samples,
                args.max_length,
            )
            fp_result = fp_metrics[dataset_name]
            eval_result["ce_gap_vs_fp"] = eval_result["avg_ce"] - fp_result["avg_ce"]
            eval_result["ppl_ratio_vs_fp"] = eval_result["ppl"] / max(fp_result["ppl"], 1e-12)
            model_metrics[dataset_name] = eval_result

        mean_ce_gap = float(np.mean([model_metrics[name]["ce_gap_vs_fp"] for name in datasets.keys()]))
        mean_ppl_ratio = float(np.mean([model_metrics[name]["ppl_ratio_vs_fp"] for name in datasets.keys()]))
        results["results"][model_name] = {
            "per_dataset": model_metrics,
            "mean_ce_gap_vs_fp": mean_ce_gap,
            "mean_ppl_ratio_vs_fp": mean_ppl_ratio,
        }
        del quant_model
        torch.cuda.empty_cache()

    with (out_dir / "cross_domain_eval.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import numpy as np

    main()