#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, load_dataset

from model_utils import load_tokenizer_and_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute input-gradient responses for every decoder block.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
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
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used when the installed version lacks model support.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def parse_dataset_specs(specs: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid dataset spec: {spec}")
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
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_spec}")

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


def locate_decoder_layers(model: torch.nn.Module) -> tuple[str, list[torch.nn.Module]]:
    candidates: list[tuple[str, Any]] = [
        (
            "model.language_model.layers",
            getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        ),
        ("language_model.layers", getattr(getattr(model, "language_model", None), "layers", None)),
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("transformer.h", getattr(getattr(model, "transformer", None), "h", None)),
        ("gpt_neox.layers", getattr(getattr(model, "gpt_neox", None), "layers", None)),
    ]
    for prefix, layers in candidates:
        if layers is not None and len(layers) > 0:
            return prefix, list(layers)
    raise RuntimeError("Unable to locate decoder layers.")


def normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    total = float(probs.sum())
    if total <= eps:
        return 0.0
    normalized = np.clip(probs / total, eps, None)
    entropy = -float(np.sum(normalized * np.log(normalized)))
    return float(entropy / math.log(len(normalized)))


def effective_support(probs: np.ndarray, eps: float = 1e-12) -> float:
    total = float(probs.sum())
    if total <= eps:
        return 0.0
    normalized = np.clip(probs / total, eps, None)
    entropy = -float(np.sum(normalized * np.log(normalized)))
    return float(math.exp(entropy))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = parse_dataset_specs(args.dataset)
    dtype = get_dtype(args.dtype)

    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    layer_prefix, blocks = locate_decoder_layers(model)
    block_names = [f"root.{layer_prefix}.{index}" for index in range(len(blocks))]
    hook_state: dict[int, torch.Tensor | None] = {index: None for index in range(len(blocks))}
    hooks: list[Any] = []

    def make_hook(block_index: int):
        def capture_block_input(_module, input_args, input_kwargs, _output):
            hidden = input_kwargs.get("hidden_states")
            if hidden is None and input_args:
                hidden = input_args[0]
            if isinstance(hidden, torch.Tensor):
                hidden.retain_grad()
                hook_state[block_index] = hidden

        return capture_block_input

    for block_index, block in enumerate(blocks):
        hooks.append(block.register_forward_hook(make_hook(block_index), with_kwargs=True))

    global_summary: dict[str, Any] = {
        "model": args.model,
        "decoder_layer_prefix": layer_prefix,
        "num_blocks": len(blocks),
        "block_names": block_names,
        "datasets": {},
    }

    try:
        for dataset_name, dataset_spec in dataset_specs.items():
            dataset_dir = out_dir / dataset_name
            dataset_dir.mkdir(parents=True, exist_ok=True)

            texts = load_texts(dataset_spec)
            response_rows: list[np.ndarray] = []
            log_response_rows: list[np.ndarray] = []
            normalized_rows: list[np.ndarray] = []
            sample_records: list[dict[str, Any]] = []

            for sample_idx, text in enumerate(texts[: args.max_samples]):
                encoded = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                )
                input_ids = encoded["input_ids"].to(args.device)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(args.device)
                if input_ids.shape[-1] < 2:
                    continue

                model.zero_grad(set_to_none=True)
                for block_index in range(len(blocks)):
                    hook_state[block_index] = None

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                    use_cache=False,
                )
                loss = outputs.loss
                loss.backward()

                block_strengths_sq: list[float] = []
                block_strengths_l2: list[float] = []
                block_abs_mean: list[float] = []
                for block_index in range(len(blocks)):
                    hidden_states = hook_state[block_index]
                    if hidden_states is None or hidden_states.grad is None:
                        raise RuntimeError(
                            f"Failed to capture block input gradient for dataset={dataset_name}, block={block_index}"
                        )
                    hidden_grad = hidden_states.grad.detach()[0].float().cpu()
                    block_strengths_sq.append(float(hidden_grad.pow(2).sum().item()))
                    block_strengths_l2.append(float(hidden_grad.norm().item()))
                    block_abs_mean.append(float(hidden_grad.abs().mean().item()))

                response = np.asarray(block_strengths_sq, dtype=np.float64)
                total_strength = float(response.sum())
                normalized_response = response / max(total_strength, 1e-12)
                log_response = np.log(np.clip(response, 1e-12, None))
                first_diff = np.diff(log_response)
                second_diff = np.diff(log_response, n=2)
                entropy_ratio = normalized_entropy(normalized_response)
                effective_blocks = effective_support(normalized_response)

                response_rows.append(response)
                log_response_rows.append(log_response)
                normalized_rows.append(normalized_response)
                sample_records.append(
                    {
                        "sample_index": len(sample_records),
                        "raw_index": sample_idx,
                        "num_tokens": int(input_ids.shape[-1]),
                        "loss": float(loss.detach().float().item()),
                        "block_input_grad_l2_sq": block_strengths_sq,
                        "block_input_grad_l2": block_strengths_l2,
                        "block_input_grad_abs_mean": block_abs_mean,
                        "total_input_grad_l2_sq": total_strength,
                        "response_entropy_ratio": entropy_ratio,
                        "effective_blocks": effective_blocks,
                        "effective_blocks_ratio": float(effective_blocks / len(blocks)),
                        "mean_abs_log_first_diff": float(np.mean(np.abs(first_diff))) if first_diff.size else 0.0,
                        "mean_abs_log_second_diff": float(np.mean(np.abs(second_diff))) if second_diff.size else 0.0,
                    }
                )

            if not sample_records:
                raise RuntimeError(f"No valid samples found for dataset {dataset_name}")

            response_matrix = np.stack(response_rows, axis=0)
            log_response_matrix = np.stack(log_response_rows, axis=0)
            normalized_matrix = np.stack(normalized_rows, axis=0)
            mean_response = response_matrix.mean(axis=0)
            std_response = response_matrix.std(axis=0)
            response_cv = std_response / np.clip(mean_response, 1e-12, None)
            mean_log_response = log_response_matrix.mean(axis=0)
            std_log_response = log_response_matrix.std(axis=0)
            mean_normalized_response = normalized_matrix.mean(axis=0)
            mean_normalized_response = mean_normalized_response / max(mean_normalized_response.sum(), 1e-12)
            mean_first_diff = np.diff(mean_log_response)
            mean_second_diff = np.diff(mean_log_response, n=2)

            np.savez_compressed(
                dataset_dir / f"{dataset_name}_all_block_input_gradients.npz",
                response_matrix=response_matrix,
                log_response_matrix=log_response_matrix,
                normalized_response_matrix=normalized_matrix,
                mean_response=mean_response,
                std_response=std_response,
                response_cv=response_cv,
                mean_log_response=mean_log_response,
                std_log_response=std_log_response,
                mean_normalized_response=mean_normalized_response,
            )

            summary = {
                "dataset_name": dataset_name,
                "dataset_spec": dataset_spec,
                "num_samples": len(sample_records),
                "num_blocks": len(blocks),
                "block_names": block_names,
                "mean_total_input_grad_l2_sq": float(np.mean(response_matrix.sum(axis=1))),
                "std_total_input_grad_l2_sq": float(np.std(response_matrix.sum(axis=1))),
                "mean_response_entropy_ratio": float(np.mean([row["response_entropy_ratio"] for row in sample_records])),
                "mean_effective_blocks": float(np.mean([row["effective_blocks"] for row in sample_records])),
                "mean_effective_blocks_ratio": float(
                    np.mean([row["effective_blocks_ratio"] for row in sample_records])
                ),
                "mean_abs_log_first_diff": float(
                    np.mean([row["mean_abs_log_first_diff"] for row in sample_records])
                ),
                "mean_abs_log_second_diff": float(
                    np.mean([row["mean_abs_log_second_diff"] for row in sample_records])
                ),
                "mean_response_per_block": mean_response.tolist(),
                "std_response_per_block": std_response.tolist(),
                "cv_response_per_block": response_cv.tolist(),
                "mean_log_response_per_block": mean_log_response.tolist(),
                "std_log_response_per_block": std_log_response.tolist(),
                "mean_normalized_response_per_block": mean_normalized_response.tolist(),
                "mean_response_entropy_of_dataset_profile": float(normalized_entropy(mean_normalized_response)),
                "effective_blocks_of_dataset_profile": float(effective_support(mean_normalized_response)),
                "mean_log_response_first_diff": mean_first_diff.tolist(),
                "mean_log_response_second_diff": mean_second_diff.tolist(),
                "sample_records": sample_records,
            }
            (dataset_dir / f"{dataset_name}_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            global_summary["datasets"][dataset_name] = summary

        (out_dir / "gradient_overview.json").write_text(
            json.dumps(global_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    main()