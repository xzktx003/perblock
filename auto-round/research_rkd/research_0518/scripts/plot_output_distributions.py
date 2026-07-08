#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot output-distribution overlap curves for FP and quantized models.")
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
    parser.add_argument("--out-dir", required=True, help="Directory for PNG figures.")
    parser.add_argument("--summary-file", required=True, help="Output JSON summary path.")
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
        help="Number of FP ranks visualized explicitly.",
    )
    parser.add_argument(
        "--plot-topk",
        type=int,
        default=None,
        help="Number of FP ranks shown in the full-view panel. Defaults to max(topk, display_head_topk).",
    )
    parser.add_argument(
        "--display-head-topk",
        type=int,
        default=100,
        help="Number of FP head ranks re-normalized in the head-focus panel. Set to 0 to disable the panel.",
    )
    parser.add_argument(
        "--display-temperature",
        type=float,
        default=0.35,
        help="Visualization-only temperature for the head-focus panel; values below 1 sharpen the head.",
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


def build_slug(value: str) -> str:
    slug = []
    for char in value.lower():
        if char.isalnum():
            slug.append(char)
        elif slug and slug[-1] != "_":
            slug.append("_")
    return "".join(slug).strip("_") or "item"


def primary_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


@torch.inference_mode()
def next_token_distribution(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    temperature: float,
) -> tuple[torch.Tensor, list[str], list[int]]:
    device = primary_device(model)
    encoding = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, -1, :]
    probs = torch.softmax(logits.to(torch.float32) / max(temperature, 1e-6), dim=-1).squeeze(0).cpu()
    top_values, top_indices = torch.topk(probs, k=min(5, probs.numel()))
    top_tokens = [
        tokenizer.decode([int(index)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for index in top_indices.tolist()
    ]
    return probs, top_tokens, [int(index) for index in top_indices.tolist()]


def unload_model(model: torch.nn.Module | None) -> None:
    if model is None:
        return
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sharpen_and_normalize(curve: np.ndarray, temperature: float) -> np.ndarray:
    array = np.asarray(curve, dtype=np.float64)
    if array.size == 0:
        return array
    total = float(array.sum())
    if total <= 0:
        return np.zeros_like(array)
    normalized = array / total
    exponent = 1.0 / max(temperature, 1e-6)
    sharpened = np.power(np.clip(normalized, 1e-30, None), exponent)
    return sharpened / max(float(sharpened.sum()), 1e-30)


def head_focus_curve(curve: np.ndarray, head_topk: int, display_temperature: float) -> np.ndarray:
    if head_topk <= 0:
        return np.asarray([], dtype=np.float64)
    return sharpen_and_normalize(np.asarray(curve[:head_topk], dtype=np.float64), display_temperature)


def plot_curve_panel(
    axis,
    ref_curve: np.ndarray,
    cmp_curve: np.ndarray,
    ref_label: str,
    cmp_label: str,
    title: str,
    overlap_label: str,
    x_label: str,
) -> None:
    x_axis = np.arange(1, ref_curve.shape[0] + 1)
    overlap_curve = np.minimum(ref_curve, cmp_curve)
    axis.plot(x_axis, ref_curve, label=ref_label, color="#0b4f6c", linewidth=2.0)
    axis.plot(x_axis, cmp_curve, label=cmp_label, color="#b14a27", linewidth=1.8)
    axis.fill_between(x_axis, 0.0, overlap_curve, color="#7fb069", alpha=0.35, label=overlap_label)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Probability mass")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right", fontsize=9)


def model_display_name(name: str) -> str:
    normalized = name.lower()
    if "abnormal_peak" in normalized or normalized.endswith("overlap_peak"):
        return "Overlap+Head+Peak"
    if "head_focus" in normalized:
        return "Overlap+Head Focus"
    if "dist_overlap" in normalized or ("overlap" in normalized and "mse" not in normalized):
        return "Overlap"
    if "mse" in normalized:
        return "MSE"
    return name


def subplot_shape(panel_count: int) -> tuple[int, int]:
    if panel_count <= 1:
        return 1, 1
    if panel_count <= 4:
        return math.ceil(panel_count / 2), 2
    return math.ceil(panel_count / 3), 3


def hide_unused_axes(axes: np.ndarray, used_count: int) -> None:
    for axis in axes.flat[used_count:]:
        axis.set_visible(False)


def plot_prompt_comparison(
    prompt_name: str,
    prompt_text: str,
    ref_curve: np.ndarray,
    model_curves: list[dict[str, Any]],
    display_head_topk: int,
    display_temperature: float,
    out_file: Path,
) -> None:
    del display_head_topk
    del display_temperature

    num_rows, num_cols = subplot_shape(len(model_curves))
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(7.4 * num_cols, 4.8 * num_rows), squeeze=False)

    for axis, item in zip(axes.flat, model_curves):
        label = model_display_name(item["name"])
        plot_curve_panel(
            axis,
            ref_curve,
            item["curve"],
            "FP",
            label,
            f"FP vs {label}\nOverlap = {item['overlap']:.2%}",
            "Overlap area",
            "FP rank after sorting",
        )

    hide_unused_axes(axes, len(model_curves))

    title = f"Prompt: {prompt_name}\n{prompt_text}"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_average_comparison(
    ref_curve: np.ndarray,
    model_curves: list[dict[str, Any]],
    display_head_topk: int,
    display_temperature: float,
    out_file: Path,
) -> None:
    del display_head_topk
    del display_temperature

    num_rows, num_cols = subplot_shape(len(model_curves))
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(7.4 * num_cols, 4.6 * num_rows), squeeze=False)

    for axis, item in zip(axes.flat, model_curves):
        label = model_display_name(item["name"])
        plot_curve_panel(
            axis,
            ref_curve,
            item["curve"],
            "FP mean",
            label,
            f"FP vs {label}\nOverlap = {item['overlap_mean']:.2%}",
            "Overlap area",
            "FP rank after sorting",
        )

    hide_unused_axes(axes, len(model_curves))

    fig.suptitle("Average output-distribution curves across probe prompts", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_objective_overlap_summary(model_curves: list[dict[str, Any]], out_file: Path) -> None:
    labels = [model_display_name(item["name"]) for item in model_curves]
    values = [float(item["overlap_mean"]) * 100.0 for item in model_curves]
    colors = ["#b14a27", "#6c8e47", "#8b5fbf", "#c97b17"][: len(model_curves)]

    fig, axis = plt.subplots(figsize=(max(7.2, 1.8 * len(labels) + 3.0), 4.8))
    bars = axis.bar(labels, values, color=colors, width=0.62)
    axis.set_ylabel("Average overlap (%)")
    axis.set_ylim(0.0, min(100.0, max(values) * 1.12 if values else 100.0))
    axis.set_title("Average final-output overlap across probe prompts")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.6,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    reference_model = parse_model_spec(args.reference_model)
    compare_models = [parse_model_spec(spec) for spec in args.compare_model]
    prompts = load_prompts(args.prompts_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = Path(args.summary_file)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, args.dtype)
    plot_topk = args.plot_topk if args.plot_topk is not None else max(args.topk, args.display_head_topk)

    ref_tokenizer, ref_model = load_tokenizer_and_model(
        model_path=reference_model["path"],
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    try:
        ref_prompt_results: list[dict[str, Any]] = []
        for prompt in prompts:
            probs, top_tokens, top_indices = next_token_distribution(
                ref_model,
                ref_tokenizer,
                prompt["prompt"],
                args.temperature,
            )
            ref_prompt_results.append(
                {
                    "probs": probs,
                    "top_tokens": top_tokens,
                    "top_indices": top_indices,
                }
            )

        compare_prompt_results: dict[str, list[dict[str, Any]]] = {}
        for model_spec in compare_models:
            tokenizer, model = load_tokenizer_and_model(
                model_path=model_spec["path"],
                dtype=dtype,
                device=args.device,
                trust_remote_code=args.trust_remote_code,
                transformers_src=args.transformers_src,
            )
            try:
                model_results: list[dict[str, Any]] = []
                for prompt in prompts:
                    probs, top_tokens, top_indices = next_token_distribution(
                        model,
                        tokenizer,
                        prompt["prompt"],
                        args.temperature,
                    )
                    model_results.append(
                        {
                            "probs": probs,
                            "top_tokens": top_tokens,
                            "top_indices": top_indices,
                        }
                    )
                compare_prompt_results[model_spec["name"]] = model_results
            finally:
                unload_model(model)
    finally:
        unload_model(ref_model)

    prompt_summaries: list[dict[str, Any]] = []
    aggregate_curves: dict[str, list[np.ndarray]] = {model_spec["name"]: [] for model_spec in compare_models}
    aggregate_overlaps: dict[str, list[float]] = {model_spec["name"]: [] for model_spec in compare_models}
    aggregate_head_overlaps: dict[str, list[float]] = {model_spec["name"]: [] for model_spec in compare_models}
    aggregate_tail_overlaps: dict[str, list[float]] = {model_spec["name"]: [] for model_spec in compare_models}
    aggregate_display_head_overlaps: dict[str, list[float]] = {model_spec["name"]: [] for model_spec in compare_models}
    aggregate_top1_match: dict[str, list[float]] = {model_spec["name"]: [] for model_spec in compare_models}
    reference_curves: list[np.ndarray] = []

    for prompt_index, prompt in enumerate(prompts):
        ref_probs = ref_prompt_results[prompt_index]["probs"]
        fp_sorted_indices = torch.argsort(ref_probs, descending=True)
        metric_topk = min(args.topk, ref_probs.numel())
        visible_topk = min(plot_topk, ref_probs.numel())
        fp_metric_indices = fp_sorted_indices[:metric_topk]
        fp_visible_indices = fp_sorted_indices[:visible_topk]
        ref_metric_curve = ref_probs[fp_metric_indices].numpy()
        ref_curve = ref_probs[fp_visible_indices].numpy()
        ref_display_head_curve = head_focus_curve(ref_curve, args.display_head_topk, args.display_temperature)
        reference_curves.append(ref_curve)
        model_metrics: dict[str, Any] = {}
        plot_items: list[dict[str, Any]] = []

        for model_spec in compare_models:
            model_name = model_spec["name"]
            cmp_probs = compare_prompt_results[model_name][prompt_index]["probs"]
            cmp_metric_curve = cmp_probs[fp_metric_indices].numpy()
            cmp_curve = cmp_probs[fp_visible_indices].numpy()
            ref_tail = float(ref_probs[fp_sorted_indices[metric_topk:]].sum().item()) if metric_topk < ref_probs.numel() else 0.0
            cmp_tail = float(cmp_probs[fp_sorted_indices[metric_topk:]].sum().item()) if metric_topk < cmp_probs.numel() else 0.0
            head_overlap = float(np.minimum(ref_metric_curve, cmp_metric_curve).sum())
            tail_overlap = float(min(ref_tail, cmp_tail))
            overlap = head_overlap + tail_overlap
            display_head_overlap = float(
                np.minimum(ref_display_head_curve, head_focus_curve(cmp_curve, args.display_head_topk, args.display_temperature)).sum()
            )
            top1_match = int(
                compare_prompt_results[model_name][prompt_index]["top_indices"][0]
                == ref_prompt_results[prompt_index]["top_indices"][0]
            )
            aggregate_curves[model_name].append(cmp_curve)
            aggregate_overlaps[model_name].append(overlap)
            aggregate_head_overlaps[model_name].append(head_overlap)
            aggregate_tail_overlaps[model_name].append(tail_overlap)
            aggregate_display_head_overlaps[model_name].append(display_head_overlap)
            aggregate_top1_match[model_name].append(float(top1_match))
            model_metrics[model_name] = {
                "overlap": overlap,
                "head_overlap": head_overlap,
                "tail_overlap": tail_overlap,
                "display_head_overlap": display_head_overlap,
                "ref_tail_mass": ref_tail,
                "cmp_tail_mass": cmp_tail,
                "top1_match": bool(top1_match),
                "ref_top_tokens": ref_prompt_results[prompt_index]["top_tokens"],
                "cmp_top_tokens": compare_prompt_results[model_name][prompt_index]["top_tokens"],
            }
            plot_items.append(
                {
                    "name": model_name,
                    "curve": cmp_curve,
                    "overlap": overlap,
                    "head_overlap": head_overlap,
                    "tail_overlap": tail_overlap,
                    "display_head_overlap": display_head_overlap,
                    "top1_match": bool(top1_match),
                }
            )

        prompt_slug = build_slug(prompt["name"])
        figure_path = out_dir / f"{prompt_index + 1:02d}_{prompt_slug}.png"
        plot_prompt_comparison(
            prompt["name"],
            prompt["prompt"],
            ref_curve,
            plot_items,
            args.display_head_topk,
            args.display_temperature,
            figure_path,
        )
        prompt_summaries.append(
            {
                "name": prompt["name"],
                "prompt": prompt["prompt"],
                "figure": str(figure_path),
                "metrics": model_metrics,
            }
        )

    reference_curve_mean = np.stack(reference_curves, axis=0).mean(axis=0)
    aggregate_summary: dict[str, Any] = {}
    average_plot_items: list[dict[str, Any]] = []
    for model_spec in compare_models:
        model_name = model_spec["name"]
        mean_curve = np.stack(aggregate_curves[model_name], axis=0).mean(axis=0)
        overlap_mean = float(np.mean(aggregate_overlaps[model_name]))
        aggregate_summary[model_name] = {
            "overlap_mean": overlap_mean,
            "overlap_std": float(np.std(aggregate_overlaps[model_name])),
            "head_overlap_mean": float(np.mean(aggregate_head_overlaps[model_name])),
            "tail_overlap_mean": float(np.mean(aggregate_tail_overlaps[model_name])),
            "display_head_overlap_mean": float(np.mean(aggregate_display_head_overlaps[model_name])),
            "top1_match_rate": float(np.mean(aggregate_top1_match[model_name])),
        }
        average_plot_items.append(
            {
                "name": model_name,
                "curve": mean_curve,
                "overlap_mean": overlap_mean,
                "display_head_overlap_mean": float(np.mean(aggregate_display_head_overlaps[model_name])),
                "top1_match_rate": float(np.mean(aggregate_top1_match[model_name])),
            }
        )

    average_figure = out_dir / "average_overlap.png"
    plot_average_comparison(
        reference_curve_mean,
        average_plot_items,
        args.display_head_topk,
        args.display_temperature,
        average_figure,
    )

    objective_summary_figure = out_dir / "objective_overlap_summary.png"
    plot_objective_overlap_summary(average_plot_items, objective_summary_figure)

    summary_payload = {
        "reference_model": reference_model,
        "compare_models": compare_models,
        "temperature": args.temperature,
        "topk": args.topk,
        "plot_topk": plot_topk,
        "display_head_topk": args.display_head_topk,
        "display_temperature": args.display_temperature,
        "device": args.device,
        "dtype": args.dtype,
        "objective_summary_figure": str(objective_summary_figure),
        "average_figure": str(average_figure),
        "prompts": prompt_summaries,
        "aggregate": aggregate_summary,
    }
    summary_file.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()