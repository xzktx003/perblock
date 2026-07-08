#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires an argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source_from_argv() -> None:
    transformers_src = get_argv_value("--transformers-src")
    if not transformers_src:
        return
    from model_utils import enable_transformers_source

    enable_transformers_source(transformers_src)


maybe_enable_transformers_source_from_argv()

from auto_round.utils import flatten_list, get_block_names, get_lm_head_name, get_module
from model_utils import load_tokenizer_and_model, locate_decoder_layers_with_prefix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze blockwise output-distribution overlap against an FP model.")
    parser.add_argument(
        "--reference-model",
        required=True,
        help="Reference model spec in the form name=path or name|path.",
    )
    parser.add_argument(
        "--compare-model",
        action="append",
        required=True,
        help="Compare model spec in the form name=path or name|path. Repeatable.",
    )
    parser.add_argument("--prompts-file", required=True, help="JSON file containing prompt objects.")
    parser.add_argument("--summary-file", required=True, help="Output JSON summary path.")
    parser.add_argument("--figure-file", required=True, help="Output PNG figure path.")
    parser.add_argument(
        "--weights-file",
        default=None,
        help="Optional JSON file to write suggested per-block weights for one target compare model.",
    )
    parser.add_argument(
        "--weight-source-model",
        default=None,
        help="Compare model name whose worst blocks should receive higher suggested weights.",
    )
    parser.add_argument(
        "--baseline-model",
        default=None,
        help="Optional compare model name used as a reference when generating suggested weights.",
    )
    parser.add_argument("--device", default="cuda:0", help="Execution device visible inside the process.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature applied before softmax.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=256,
        help="Number of FP ranks used when measuring overlap.",
    )
    parser.add_argument(
        "--num-positions",
        type=int,
        default=32,
        help="Number of valid token positions sampled per prompt per block.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.5,
        help="Lower clamp applied to suggested weights after mean normalization.",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=2.0,
        help="Upper clamp applied to suggested weights after mean normalization.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used for compatibility.",
    )
    return parser.parse_args()


def parse_model_spec(spec: str) -> dict[str, str]:
    separator = "|" if "|" in spec else "="
    parts = [part.strip() for part in spec.split(separator, 1)]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid model spec: {spec}")
    return {"name": parts[0], "path": parts[1]}


def load_prompts(path: str | Path) -> list[dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("prompts file must contain a non-empty JSON list")
    prompts: list[dict[str, str]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"prompt entry {index} must be a JSON object")
        name = str(item.get("name", f"prompt_{index + 1:02d}")).strip()
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(f"prompt entry {index} is missing prompt text")
        prompts.append({"name": name, "prompt": prompt})
    return prompts


def primary_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def unload_model(model: torch.nn.Module | None) -> None:
    if model is None:
        return
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unwrap_hidden_states(output: Any) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def resolve_output_projection(model: torch.nn.Module) -> dict[str, Any]:
    output_embedding = self_output_embedding = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    lm_head_name = get_lm_head_name(model)
    if output_embedding is None and lm_head_name is not None:
        output_embedding = get_module(model, lm_head_name)
    if output_embedding is None or not hasattr(output_embedding, "weight"):
        raise ValueError("reference model must expose an output embedding / lm_head")
    output_hidden_size = int(output_embedding.weight.shape[-1])

    def norm_matches_output_hidden_size(module: torch.nn.Module) -> bool:
        weight = getattr(module, "weight", None)
        return weight is not None and int(weight.numel()) == output_hidden_size

    norm_candidates = (
        "model.norm",
        "model.language_model.norm",
        "model.language_model.model.norm",
        "transformer.norm",
        "decoder.norm",
        "language_model.norm",
        "language_model.model.norm",
        "backbone.norm",
        "norm",
    )
    norm_module = None
    norm_name = None
    for candidate in norm_candidates:
        try:
            maybe_module = get_module(model, candidate)
        except Exception:
            maybe_module = None
        if maybe_module is not None and norm_matches_output_hidden_size(maybe_module):
            norm_name = candidate
            norm_module = maybe_module
            break

    if norm_module is None:
        block_prefixes = tuple(f"{name}." for name in flatten_list(get_block_names(model)))
        for name, module in model.named_modules():
            if any(module.children()):
                continue
            if module is output_embedding or name == lm_head_name:
                continue
            if "norm" not in module.__class__.__name__.lower():
                continue
            if not norm_matches_output_hidden_size(module):
                continue
            if block_prefixes and name.startswith(block_prefixes):
                continue
            norm_name = name
            norm_module = module
            break

    if norm_module is None:
        raise ValueError("reference model must expose a final RMSNorm/LayerNorm before lm_head")

    norm_kind = norm_module.__class__.__name__.lower()
    if "rmsnorm" in norm_kind:
        projection_norm_kind = "rmsnorm"
    elif "layernorm" in norm_kind:
        projection_norm_kind = "layernorm"
    else:
        raise ValueError(f"Unsupported final norm type: {norm_module.__class__.__name__}")

    return {
        "norm_name": norm_name,
        "norm_kind": projection_norm_kind,
        "norm_eps": getattr(norm_module, "eps", getattr(norm_module, "variance_epsilon", 1e-6)),
        "norm_weight_ref": norm_module.weight.detach().cpu(),
        "norm_bias_ref": getattr(norm_module, "bias", None).detach().cpu()
        if getattr(norm_module, "bias", None) is not None
        else None,
        "lm_head_name": lm_head_name or output_embedding.__class__.__name__,
        "lm_head_weight_ref": output_embedding.weight.detach().cpu(),
        "lm_head_bias_ref": getattr(output_embedding, "bias", None).detach().cpu()
        if getattr(output_embedding, "bias", None) is not None
        else None,
    }


def projection_to_device(projection: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "norm_name": projection["norm_name"],
        "norm_kind": projection["norm_kind"],
        "norm_eps": projection["norm_eps"],
        "norm_weight": projection["norm_weight_ref"].to(device),
        "norm_bias": projection["norm_bias_ref"].to(device) if projection["norm_bias_ref"] is not None else None,
        "lm_head_name": projection["lm_head_name"],
        "lm_head_weight": projection["lm_head_weight_ref"].to(device),
        "lm_head_bias": projection["lm_head_bias_ref"].to(device) if projection["lm_head_bias_ref"] is not None else None,
        "device": device,
    }


def apply_output_norm(hidden_states: torch.Tensor, projection: dict[str, Any]) -> torch.Tensor:
    norm_input = hidden_states.to(torch.float32)
    norm_weight = projection["norm_weight"].to(torch.float32)
    norm_bias = projection["norm_bias"]
    if norm_bias is not None:
        norm_bias = norm_bias.to(torch.float32)

    if projection["norm_kind"] == "rmsnorm":
        variance = norm_input.pow(2).mean(dim=-1, keepdim=True)
        normed_hidden = norm_input * torch.rsqrt(variance + projection["norm_eps"])
        normed_hidden = normed_hidden * norm_weight
        if norm_bias is not None:
            normed_hidden = normed_hidden + norm_bias
        return normed_hidden

    return F.layer_norm(
        norm_input,
        (norm_input.shape[-1],),
        norm_weight,
        norm_bias,
        projection["norm_eps"],
    )


def select_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    num_positions: int,
) -> torch.Tensor:
    if hidden_states.dim() == 2:
        flat_hidden = hidden_states
    elif hidden_states.dim() >= 3:
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    else:
        raise ValueError("block hidden states must have at least 2 dimensions")

    if attention_mask is not None:
        flat_mask = attention_mask.reshape(-1) > 0
        if flat_mask.numel() == flat_hidden.shape[0]:
            flat_hidden = flat_hidden[flat_mask]

    if flat_hidden.shape[0] == 0:
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])[-1:]

    if flat_hidden.shape[0] > num_positions:
        sample_positions = torch.linspace(0, flat_hidden.shape[0] - 1, steps=num_positions).round().long()
        sample_positions = torch.unique(sample_positions, sorted=True)
        flat_hidden = flat_hidden.index_select(0, sample_positions)
    return flat_hidden


@torch.inference_mode()
def capture_block_hidden_states(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> tuple[list[str], list[torch.Tensor]]:
    layer_prefix, layers = locate_decoder_layers_with_prefix(model)
    outputs: list[torch.Tensor | None] = [None] * len(layers)
    handles = []

    for index, layer in enumerate(layers):
        def hook(_module, _inputs, output, layer_index=index):
            outputs[layer_index] = unwrap_hidden_states(output).detach().to(device="cpu", dtype=torch.float32)

        handles.append(layer.register_forward_hook(hook))

    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    block_names = [f"{layer_prefix}.{index}" for index in range(len(layers))]
    missing = [block_names[index] for index, output in enumerate(outputs) if output is None]
    if missing:
        raise RuntimeError(f"Missing block outputs for: {missing}")
    return block_names, [output for output in outputs if output is not None]


def block_sequences_align(reference_names: list[str], compare_names: list[str]) -> bool:
    if reference_names == compare_names:
        return True
    return len(reference_names) == len(compare_names)


def compute_overlap_metrics(
    ref_hidden: torch.Tensor,
    cmp_hidden: torch.Tensor,
    projection: dict[str, Any],
    temperature: float,
    topk: int,
) -> dict[str, float]:
    device = projection["device"]
    ref_hidden = apply_output_norm(ref_hidden.to(device), projection)
    cmp_hidden = apply_output_norm(cmp_hidden.to(device), projection)

    lm_head_weight = projection["lm_head_weight"]
    lm_head_bias = projection["lm_head_bias"]
    ref_logits = F.linear(ref_hidden.to(lm_head_weight.dtype), lm_head_weight, lm_head_bias)
    cmp_logits = F.linear(cmp_hidden.to(lm_head_weight.dtype), lm_head_weight, lm_head_bias)

    ref_probs = torch.softmax(ref_logits.to(torch.float32) / max(temperature, 1e-6), dim=-1)
    cmp_probs = torch.softmax(cmp_logits.to(torch.float32) / max(temperature, 1e-6), dim=-1)
    effective_topk = min(topk, ref_probs.shape[-1])
    ref_top_probs, ref_top_indices = torch.topk(ref_probs, k=effective_topk, dim=-1)
    cmp_top_probs = torch.gather(cmp_probs, dim=-1, index=ref_top_indices)

    ref_tail = torch.clamp_min(1.0 - ref_top_probs.sum(dim=-1), 0.0)
    cmp_tail = torch.clamp_min(1.0 - cmp_top_probs.sum(dim=-1), 0.0)
    head_overlap = torch.minimum(ref_top_probs, cmp_top_probs).sum(dim=-1)
    tail_overlap = torch.minimum(ref_tail, cmp_tail)
    overlap = head_overlap + tail_overlap
    top1_match = (ref_probs.argmax(dim=-1) == cmp_probs.argmax(dim=-1)).to(torch.float32)

    return {
        "overlap_mean": float(overlap.mean().item()),
        "head_overlap_mean": float(head_overlap.mean().item()),
        "tail_overlap_mean": float(tail_overlap.mean().item()),
        "top1_match_rate": float(top1_match.mean().item()),
    }


def aggregate_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        "overlap_mean": float(np.mean([row["overlap_mean"] for row in rows])),
        "head_overlap_mean": float(np.mean([row["head_overlap_mean"] for row in rows])),
        "tail_overlap_mean": float(np.mean([row["tail_overlap_mean"] for row in rows])),
        "top1_match_rate": float(np.mean([row["top1_match_rate"] for row in rows])),
    }


def build_suggested_weights(
    block_rows: list[dict[str, Any]],
    target_model: str,
    baseline_model: str | None,
    min_weight: float,
    max_weight: float,
) -> dict[str, Any]:
    severities: list[float] = []
    for row in block_rows:
        target_metrics = row["metrics"][target_model]
        severity = max(1e-6, 1.0 - float(target_metrics["overlap_mean"]))
        if baseline_model:
            baseline_overlap = float(row["metrics"][baseline_model]["overlap_mean"])
            severity += max(0.0, baseline_overlap - float(target_metrics["overlap_mean"]))
        severities.append(severity)

    mean_severity = float(np.mean(severities)) if severities else 1.0
    if mean_severity <= 0:
        mean_severity = 1.0

    weights: dict[str, float] = {}
    for row, severity in zip(block_rows, severities):
        normalized_weight = severity / mean_severity
        weights[row["block_name"]] = float(min(max(normalized_weight, min_weight), max_weight))

    return {
        "target_model": target_model,
        "baseline_model": baseline_model,
        "min_weight": min_weight,
        "max_weight": max_weight,
        "weights": weights,
    }


def plot_blockwise_metrics(
    block_rows: list[dict[str, Any]],
    compare_model_names: list[str],
    figure_file: Path,
    suggested_weights: dict[str, Any] | None,
) -> None:
    num_axes = 2 if suggested_weights is not None else 1
    fig, axes = plt.subplots(num_axes, 1, figsize=(14, 4.5 * num_axes), squeeze=False)
    x_axis = np.arange(len(block_rows))
    ax0 = axes[0][0]

    for model_name in compare_model_names:
        overlap_values = [row["metrics"][model_name]["overlap_mean"] for row in block_rows]
        top1_values = [row["metrics"][model_name]["top1_match_rate"] for row in block_rows]
        ax0.plot(x_axis, overlap_values, marker="o", linewidth=1.6, label=f"{model_name} overlap")
        ax0.plot(x_axis, top1_values, linestyle="--", linewidth=1.1, alpha=0.7, label=f"{model_name} top1")

    ax0.set_title("Blockwise overlap and top-1 agreement")
    ax0.set_xlabel("Block index")
    ax0.set_ylabel("Metric value")
    ax0.set_xticks(x_axis)
    ax0.set_xticklabels([str(row["block_index"]) for row in block_rows], rotation=0)
    ax0.set_ylim(0.0, 1.05)
    ax0.grid(alpha=0.25)
    ax0.legend(ncol=2, fontsize=9)

    if suggested_weights is not None:
        ax1 = axes[1][0]
        weight_values = [suggested_weights["weights"][row["block_name"]] for row in block_rows]
        ax1.bar(x_axis, weight_values, color="#b14a27", alpha=0.85)
        ax1.axhline(1.0, color="#0b4f6c", linewidth=1.2, linestyle="--")
        ax1.set_title(
            f"Suggested weights for {suggested_weights['target_model']}"
            + (f" vs {suggested_weights['baseline_model']}" if suggested_weights["baseline_model"] else "")
        )
        ax1.set_xlabel("Block index")
        ax1.set_ylabel("Normalized weight")
        ax1.set_xticks(x_axis)
        ax1.set_xticklabels([str(row["block_index"]) for row in block_rows], rotation=0)
        ax1.grid(alpha=0.25)

    fig.tight_layout()
    figure_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_file, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.min_weight <= 0 or args.max_weight <= 0 or args.min_weight > args.max_weight:
        raise ValueError("min-weight and max-weight must be positive, and min-weight must not exceed max-weight")

    reference_model = parse_model_spec(args.reference_model)
    compare_models = [parse_model_spec(spec) for spec in args.compare_model]
    compare_model_names = [model_spec["name"] for model_spec in compare_models]
    if args.weight_source_model and args.weight_source_model not in compare_model_names:
        raise ValueError("weight-source-model must match one of the compare model names")
    if args.baseline_model and args.baseline_model not in compare_model_names:
        raise ValueError("baseline-model must match one of the compare model names")

    prompts = load_prompts(args.prompts_file)
    dtype = getattr(torch, args.dtype)
    summary_file = Path(args.summary_file)
    figure_file = Path(args.figure_file)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    figure_file.parent.mkdir(parents=True, exist_ok=True)

    ref_tokenizer, ref_model = load_tokenizer_and_model(
        model_path=reference_model["path"],
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    ref_projection = resolve_output_projection(ref_model)
    ref_prompt_states: list[dict[str, Any]] = []
    ref_block_names: list[str] | None = None

    try:
        ref_device = primary_device(ref_model)
        for prompt in prompts:
            encoding = ref_tokenizer(prompt["prompt"], return_tensors="pt", add_special_tokens=False)
            input_ids = encoding["input_ids"].to(ref_device)
            attention_mask = encoding.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(ref_device)
            block_names, hidden_states = capture_block_hidden_states(ref_model, input_ids, attention_mask)
            if ref_block_names is None:
                ref_block_names = block_names
            elif block_names != ref_block_names:
                raise RuntimeError("Reference model block names changed across prompts")

            ref_prompt_states.append(
                {
                    "name": prompt["name"],
                    "prompt": prompt["prompt"],
                    "input_ids": input_ids.cpu(),
                    "attention_mask": attention_mask.cpu() if attention_mask is not None else None,
                    "block_hidden_states": hidden_states,
                }
            )
    finally:
        unload_model(ref_model)

    if ref_block_names is None:
        raise RuntimeError("No reference block states were collected")

    block_prompt_metrics: dict[str, dict[int, list[dict[str, float]]]] = {
        model_spec["name"]: {index: [] for index in range(len(ref_block_names))} for model_spec in compare_models
    }

    for model_spec in compare_models:
        _, model = load_tokenizer_and_model(
            model_path=model_spec["path"],
            dtype=dtype,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            transformers_src=args.transformers_src,
        )
        try:
            projection = projection_to_device(ref_projection, primary_device(model))
            for prompt_state in ref_prompt_states:
                input_ids = prompt_state["input_ids"].to(projection["device"])
                attention_mask = prompt_state["attention_mask"]
                if attention_mask is not None:
                    attention_mask = attention_mask.to(projection["device"])
                block_names, hidden_states = capture_block_hidden_states(model, input_ids, attention_mask)
                if not block_sequences_align(ref_block_names, block_names):
                    raise RuntimeError(
                        f"Block names do not align for {model_spec['name']}: {block_names[:3]} vs {ref_block_names[:3]}"
                    )

                for block_index, (ref_hidden, cmp_hidden) in enumerate(
                    zip(prompt_state["block_hidden_states"], hidden_states)
                ):
                    selected_ref = select_hidden_states(
                        ref_hidden,
                        prompt_state["attention_mask"],
                        args.num_positions,
                    )
                    selected_cmp = select_hidden_states(
                        cmp_hidden,
                        prompt_state["attention_mask"],
                        args.num_positions,
                    )
                    num_positions = min(selected_ref.shape[0], selected_cmp.shape[0])
                    metrics = compute_overlap_metrics(
                        selected_ref[:num_positions],
                        selected_cmp[:num_positions],
                        projection,
                        args.temperature,
                        args.topk,
                    )
                    block_prompt_metrics[model_spec["name"]][block_index].append(metrics)
        finally:
            unload_model(model)

    block_rows: list[dict[str, Any]] = []
    aggregate_by_model: dict[str, dict[str, float]] = {}
    for block_index, block_name in enumerate(ref_block_names):
        metrics = {
            model_name: aggregate_metric_rows(block_prompt_metrics[model_name][block_index])
            for model_name in compare_model_names
        }
        block_rows.append(
            {
                "block_index": block_index,
                "block_name": block_name,
                "metrics": metrics,
            }
        )

    for model_name in compare_model_names:
        aggregate_by_model[model_name] = {
            "blockwise_overlap_mean": float(np.mean([row["metrics"][model_name]["overlap_mean"] for row in block_rows])),
            "blockwise_top1_match_rate": float(
                np.mean([row["metrics"][model_name]["top1_match_rate"] for row in block_rows])
            ),
            "worst_blocks": [
                {
                    "block_index": row["block_index"],
                    "block_name": row["block_name"],
                    "overlap_mean": row["metrics"][model_name]["overlap_mean"],
                    "top1_match_rate": row["metrics"][model_name]["top1_match_rate"],
                }
                for row in sorted(block_rows, key=lambda item: item["metrics"][model_name]["overlap_mean"])[:5]
            ],
        }

    suggested_weights = None
    if args.weight_source_model:
        suggested_weights = build_suggested_weights(
            block_rows,
            target_model=args.weight_source_model,
            baseline_model=args.baseline_model,
            min_weight=args.min_weight,
            max_weight=args.max_weight,
        )
        if args.weights_file:
            weights_path = Path(args.weights_file)
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            weights_path.write_text(json.dumps(suggested_weights, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    plot_blockwise_metrics(block_rows, compare_model_names, figure_file, suggested_weights)

    payload = {
        "reference_model": reference_model,
        "compare_models": compare_models,
        "prompts_file": str(Path(args.prompts_file).resolve()),
        "temperature": args.temperature,
        "topk": args.topk,
        "num_positions": args.num_positions,
        "figure_file": str(figure_file.resolve()),
        "blocks": block_rows,
        "aggregate": aggregate_by_model,
        "suggested_weights": suggested_weights,
    }
    summary_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()