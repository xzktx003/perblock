#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ANALYZE_SCRIPT = RESEARCH_ROOT.parent / "research_0518" / "scripts" / "analyze_blockwise_overlap.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-block hidden-state quantization error.")
    parser.add_argument("--reference-model", required=True, help="Reference model spec in the form name=path.")
    parser.add_argument(
        "--compare-model",
        action="append",
        required=True,
        help="Compare model spec in the form name=path. Repeatable.",
    )
    parser.add_argument("--prompts-file", required=True, help="JSON file containing prompt objects.")
    parser.add_argument("--summary-file", required=True, help="Output JSON summary path.")
    parser.add_argument("--figure-file", required=True, help="Output PNG figure path.")
    parser.add_argument(
        "--baseline-model",
        default=None,
        help="Optional baseline compare model used for lower-panel error ratios.",
    )
    parser.add_argument("--device", default="cuda:0", help="Execution device visible inside the process.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument(
        "--num-positions",
        type=int,
        default=32,
        help="Number of valid token positions sampled per prompt per block.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used for compatibility.",
    )
    return parser.parse_args()


def load_analyze_module():
    spec = importlib.util.spec_from_file_location("analyze_blockwise_overlap", ANALYZE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load analysis helpers from {ANALYZE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plot_hidden_error_summary(
    block_rows: list[dict[str, Any]],
    compare_model_names: list[str],
    figure_file: Path,
    baseline_model: str | None,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), squeeze=False)
    x_axis = np.arange(len(block_rows))
    ax0 = axes[0][0]

    for model_name in compare_model_names:
        mse_values = [row["metrics"][model_name]["hidden_mse_mean"] for row in block_rows]
        ax0.plot(x_axis, mse_values, marker="o", linewidth=1.7, label=model_name)

    ax0.set_yscale("log")
    ax0.set_title("Blockwise hidden-state MSE (lower is better)")
    ax0.set_xlabel("Block index")
    ax0.set_ylabel("Hidden-state MSE")
    ax0.set_xticks(x_axis)
    ax0.set_xticklabels([str(row["block_index"]) for row in block_rows], rotation=0)
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=9)

    ax1 = axes[1][0]
    if baseline_model and baseline_model in compare_model_names and len(compare_model_names) > 1:
        other_models = [model_name for model_name in compare_model_names if model_name != baseline_model]
        width = 0.8 / max(len(other_models), 1)
        for index, model_name in enumerate(other_models):
            ratios = []
            for row in block_rows:
                baseline_mse = row["metrics"][baseline_model]["hidden_mse_mean"]
                model_mse = row["metrics"][model_name]["hidden_mse_mean"]
                ratios.append(model_mse / max(baseline_mse, 1e-12))
            offset = (index - (len(other_models) - 1) / 2.0) * width
            ax1.bar(x_axis + offset, ratios, width=width, alpha=0.85, label=f"{model_name} / {baseline_model}")

        ax1.axhline(1.0, color="#0b4f6c", linewidth=1.2, linestyle="--")
        ax1.set_title("Relative hidden-state MSE vs MSE baseline (1.0 = equal, lower is better)")
        ax1.set_ylabel("Error ratio")
    else:
        for model_name in compare_model_names:
            cosine_values = [row["metrics"][model_name]["cosine_mean"] for row in block_rows]
            ax1.plot(x_axis, cosine_values, marker="o", linewidth=1.7, label=model_name)
        ax1.set_title("Blockwise hidden-state cosine similarity (higher is better)")
        ax1.set_ylabel("Cosine similarity")
        ax1.legend(fontsize=9)

    ax1.set_xlabel("Block index")
    ax1.set_xticks(x_axis)
    ax1.set_xticklabels([str(row["block_index"]) for row in block_rows], rotation=0)
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    figure_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_file, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    analyze = load_analyze_module()
    reference_model = analyze.parse_model_spec(args.reference_model)
    compare_models = [analyze.parse_model_spec(spec) for spec in args.compare_model]
    compare_model_names = [model_spec["name"] for model_spec in compare_models]
    if args.baseline_model and args.baseline_model not in compare_model_names:
        raise ValueError("baseline-model must match one of the compare model names")

    prompts = analyze.load_prompts(args.prompts_file)
    dtype = getattr(torch, args.dtype)
    summary_file = Path(args.summary_file)
    figure_file = Path(args.figure_file)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    figure_file.parent.mkdir(parents=True, exist_ok=True)

    ref_tokenizer, ref_model = analyze.load_tokenizer_and_model(
        model_path=reference_model["path"],
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    ref_prompt_states: list[dict[str, Any]] = []
    ref_block_names: list[str] | None = None

    try:
        ref_device = analyze.primary_device(ref_model)
        for prompt in prompts:
            encoding = ref_tokenizer(prompt["prompt"], return_tensors="pt", add_special_tokens=False)
            input_ids = encoding["input_ids"].to(ref_device)
            attention_mask = encoding.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(ref_device)
            block_names, hidden_states = analyze.capture_block_hidden_states(ref_model, input_ids, attention_mask)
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
        analyze.unload_model(ref_model)

    if ref_block_names is None:
        raise RuntimeError("No reference block states were collected")

    block_prompt_metrics: dict[str, dict[int, list[dict[str, float]]]] = {
        model_spec["name"]: {index: [] for index in range(len(ref_block_names))} for model_spec in compare_models
    }

    for model_spec in compare_models:
        _, model = analyze.load_tokenizer_and_model(
            model_path=model_spec["path"],
            dtype=dtype,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            transformers_src=args.transformers_src,
        )
        try:
            model_device = analyze.primary_device(model)
            for prompt_state in ref_prompt_states:
                input_ids = prompt_state["input_ids"].to(model_device)
                attention_mask = prompt_state["attention_mask"]
                if attention_mask is not None:
                    attention_mask = attention_mask.to(model_device)
                block_names, hidden_states = analyze.capture_block_hidden_states(model, input_ids, attention_mask)
                if not analyze.block_sequences_align(ref_block_names, block_names):
                    raise RuntimeError(
                        f"Block names do not align for {model_spec['name']}: {block_names[:3]} vs {ref_block_names[:3]}"
                    )

                for block_index, (ref_hidden, cmp_hidden) in enumerate(
                    zip(prompt_state["block_hidden_states"], hidden_states)
                ):
                    selected_ref = analyze.select_hidden_states(
                        ref_hidden,
                        prompt_state["attention_mask"],
                        args.num_positions,
                    )
                    selected_cmp = analyze.select_hidden_states(
                        cmp_hidden,
                        prompt_state["attention_mask"],
                        args.num_positions,
                    )
                    num_positions = min(selected_ref.shape[0], selected_cmp.shape[0])
                    ref_slice = selected_ref[:num_positions].to(torch.float32)
                    cmp_slice = selected_cmp[:num_positions].to(torch.float32)
                    mse = torch.mean((ref_slice - cmp_slice) ** 2).item()
                    mae = torch.mean(torch.abs(ref_slice - cmp_slice)).item()
                    cosine = torch.nn.functional.cosine_similarity(ref_slice, cmp_slice, dim=-1).mean().item()
                    block_prompt_metrics[model_spec["name"]][block_index].append(
                        {
                            "hidden_mse": float(mse),
                            "hidden_mae": float(mae),
                            "cosine": float(cosine),
                        }
                    )
        finally:
            analyze.unload_model(model)

    block_rows: list[dict[str, Any]] = []
    aggregate_by_model: dict[str, dict[str, float]] = {}
    for block_index, block_name in enumerate(ref_block_names):
        metrics: dict[str, Any] = {}
        for model_name in compare_model_names:
            rows = block_prompt_metrics[model_name][block_index]
            metrics[model_name] = {
                "hidden_mse_mean": float(np.mean([row["hidden_mse"] for row in rows])),
                "hidden_mae_mean": float(np.mean([row["hidden_mae"] for row in rows])),
                "cosine_mean": float(np.mean([row["cosine"] for row in rows])),
            }
        block_rows.append({"block_index": block_index, "block_name": block_name, "metrics": metrics})

    for model_name in compare_model_names:
        aggregate_by_model[model_name] = {
            "blockwise_hidden_mse_mean": float(np.mean([row["metrics"][model_name]["hidden_mse_mean"] for row in block_rows])),
            "blockwise_hidden_mae_mean": float(np.mean([row["metrics"][model_name]["hidden_mae_mean"] for row in block_rows])),
            "blockwise_cosine_mean": float(np.mean([row["metrics"][model_name]["cosine_mean"] for row in block_rows])),
        }

    plot_hidden_error_summary(block_rows, compare_model_names, figure_file, args.baseline_model)

    payload = {
        "reference_model": reference_model,
        "compare_models": compare_models,
        "prompts_file": str(Path(args.prompts_file).resolve()),
        "num_positions": args.num_positions,
        "figure_file": str(figure_file.resolve()),
        "baseline_model": args.baseline_model,
        "blocks": block_rows,
        "aggregate": aggregate_by_model,
    }
    summary_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()