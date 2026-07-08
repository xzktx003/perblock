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
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute whole-model first-block gradient responses.")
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


def locate_first_block(model: torch.nn.Module) -> tuple[str, torch.nn.Module]:
    candidates: list[tuple[str, Any]] = [
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("transformer.h", getattr(getattr(model, "transformer", None), "h", None)),
        ("gpt_neox.layers", getattr(getattr(model, "gpt_neox", None), "layers", None)),
    ]
    for prefix, layers in candidates:
        if layers is not None and len(layers) > 0:
            return f"{prefix}.0", layers[0]
    raise RuntimeError("Unable to locate the first decoder block.")


def get_linear_layers(block_prefix: str, block: torch.nn.Module) -> dict[str, torch.nn.Module]:
    layers: dict[str, torch.nn.Module] = {}
    for name, module in block.named_modules():
        if len(list(module.children())) != 0:
            continue
        if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor) and module.weight.ndim == 2:
            full_name = f"{block_prefix}.{name}" if name else block_prefix
            layers[f"root.{full_name}"] = module
    if not layers:
        raise RuntimeError("No 2D weight layers found inside the first block.")
    return layers


def pooled_profile(hidden_grad: torch.Tensor) -> torch.Tensor:
    return hidden_grad.abs().mean(dim=0)


def normalized_entropy(vector: torch.Tensor, eps: float = 1e-12) -> float:
    values = vector.detach().float().cpu()
    total = float(values.sum().item())
    if total <= eps:
        return 0.0
    probs = (values / total).clamp_min(eps)
    entropy = -(probs * probs.log()).sum().item()
    return float(entropy / math.log(len(values)))


def effective_rank(second_moment: torch.Tensor, eps: float = 1e-12) -> float:
    eigvals = torch.linalg.eigvalsh(second_moment.float()).clamp_min(0)
    mass = float(eigvals.sum().item())
    if mass <= eps:
        return 0.0
    probs = (eigvals / mass).clamp_min(eps)
    entropy = -(probs * probs.log()).sum().item()
    return float(math.exp(entropy))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = parse_dataset_specs(args.dataset)
    dtype = get_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        dtype=dtype,
        device_map=args.device,
    )
    model.eval()

    block_prefix, first_block = locate_first_block(model)
    first_block_name = f"root.{block_prefix}"
    first_block.global_name = first_block_name
    linear_layers = get_linear_layers(block_prefix, first_block)

    hook_state: dict[str, torch.Tensor | None] = {"hidden_states": None}

    def capture_first_block_input(_module, input_args, input_kwargs, _output):
        hidden = input_kwargs.get("hidden_states")
        if hidden is None and input_args:
            hidden = input_args[0]
        if isinstance(hidden, torch.Tensor):
            hidden.retain_grad()
            hook_state["hidden_states"] = hidden

    hook = first_block.register_forward_hook(capture_first_block_input, with_kwargs=True)

    global_summary: dict[str, Any] = {
        "model": args.model,
        "first_block": first_block_name,
        "linear_layers": list(linear_layers.keys()),
        "datasets": {},
    }

    try:
        for dataset_name, dataset_spec in dataset_specs.items():
            dataset_dir = out_dir / dataset_name
            dataset_dir.mkdir(parents=True, exist_ok=True)

            texts = load_texts(dataset_spec)
            sample_records: list[dict[str, Any]] = []
            pooled_profiles: list[torch.Tensor] = []
            layer_energy_rows: list[list[float]] = []
            weighted_grad_sum: dict[str, torch.Tensor] = {}
            token_weight_sum = 0.0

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
                hook_state["hidden_states"] = None

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                    use_cache=False,
                )
                loss = outputs.loss
                loss.backward()

                hidden_states = hook_state["hidden_states"]
                if hidden_states is None or hidden_states.grad is None:
                    raise RuntimeError(f"Failed to capture gradient at first block for dataset={dataset_name}")

                hidden_grad = hidden_states.grad.detach()[0].float().cpu()
                pooled = pooled_profile(hidden_grad)
                pooled_profiles.append(pooled)

                layer_energies: list[float] = []
                active_tokens = float(input_ids.shape[-1] - 1)
                token_weight_sum += active_tokens
                for layer_name, module in linear_layers.items():
                    weight_grad = module.weight.grad
                    if weight_grad is None:
                        grad_cpu = torch.zeros_like(module.weight.detach().float().cpu())
                    else:
                        grad_cpu = weight_grad.detach().float().cpu()
                    if layer_name not in weighted_grad_sum:
                        weighted_grad_sum[layer_name] = torch.zeros_like(grad_cpu)
                    weighted_grad_sum[layer_name] += grad_cpu * active_tokens
                    layer_energies.append(float(grad_cpu.norm().item()))

                sample_strength_l2 = float(hidden_grad.norm().item())
                sample_strength_l2_sq = float(hidden_grad.pow(2).sum().item())
                sample_entropy = normalized_entropy(pooled)
                sample_score = sample_strength_l2_sq * sample_entropy
                layer_energy_rows.append(layer_energies)

                sample_records.append(
                    {
                        "sample_index": len(sample_records),
                        "raw_index": sample_idx,
                        "num_tokens": int(input_ids.shape[-1]),
                        "loss": float(loss.detach().float().item()),
                        "input_grad_l2": sample_strength_l2,
                        "input_grad_l2_sq": sample_strength_l2_sq,
                        "input_grad_abs_mean": float(hidden_grad.abs().mean().item()),
                        "input_grad_profile_entropy": sample_entropy,
                        "sample_grad_score": sample_score,
                        "layer_grad_l2": {
                            layer_name: layer_energies[idx] for idx, layer_name in enumerate(linear_layers.keys())
                        },
                    }
                )

            if not sample_records:
                raise RuntimeError(f"No valid samples found for dataset {dataset_name}")

            pooled_matrix = torch.stack(pooled_profiles, dim=0)
            normalized_profiles = pooled_matrix / pooled_matrix.sum(dim=1, keepdim=True).clamp_min(1e-12)
            second_moment = normalized_profiles.T @ normalized_profiles / normalized_profiles.shape[0]
            dataset_effective_rank = effective_rank(second_moment)
            hidden_size = int(pooled_matrix.shape[1])
            dataset_strength = float(np.mean([row["input_grad_l2_sq"] for row in sample_records]))
            dataset_entropy = float(np.mean([row["input_grad_profile_entropy"] for row in sample_records]))
            dataset_layer_energy = np.array(layer_energy_rows, dtype=np.float64)
            dataset_layer_energy_mean = dataset_layer_energy.mean(axis=0)
            dataset_layer_energy_probs = dataset_layer_energy_mean / max(dataset_layer_energy_mean.sum(), 1e-12)
            layer_entropy = float(
                -(dataset_layer_energy_probs * np.log(np.clip(dataset_layer_energy_probs, 1e-12, None))).sum()
                / math.log(len(dataset_layer_energy_probs))
            )
            robust_grad_coverage = dataset_strength * (dataset_effective_rank / hidden_size)

            whole_grad_mean = {
                layer_name: (grad_sum / max(token_weight_sum, 1e-12)).to(torch.float32)
                for layer_name, grad_sum in weighted_grad_sum.items()
            }
            torch.save(whole_grad_mean, dataset_dir / f"{dataset_name}_whole_firstblock_gradmean.pth")
            np.savez_compressed(
                dataset_dir / f"{dataset_name}_input_grad_profiles.npz",
                pooled_profiles=pooled_matrix.numpy(),
                normalized_profiles=normalized_profiles.numpy(),
                layer_energy=dataset_layer_energy,
            )

            summary = {
                "dataset_name": dataset_name,
                "dataset_spec": dataset_spec,
                "num_samples": len(sample_records),
                "first_block": first_block_name,
                "hidden_size": hidden_size,
                "mean_input_grad_l2_sq": dataset_strength,
                "mean_input_grad_profile_entropy": dataset_entropy,
                "layer_energy_entropy": layer_entropy,
                "gradient_effective_rank": dataset_effective_rank,
                "gradient_effective_rank_ratio": dataset_effective_rank / hidden_size,
                "robust_grad_coverage": robust_grad_coverage,
                "mean_layer_grad_l2": {
                    layer_name: float(dataset_layer_energy_mean[idx])
                    for idx, layer_name in enumerate(linear_layers.keys())
                },
                "sample_records": sample_records,
            }

            with (dataset_dir / f"{dataset_name}_summary.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, ensure_ascii=False)
            global_summary["datasets"][dataset_name] = {
                key: value for key, value in summary.items() if key != "sample_records"
            }

        with (out_dir / "gradient_overview.json").open("w", encoding="utf-8") as handle:
            json.dump(global_summary, handle, indent=2, ensure_ascii=False)
    finally:
        hook.remove()


if __name__ == "__main__":
    main()