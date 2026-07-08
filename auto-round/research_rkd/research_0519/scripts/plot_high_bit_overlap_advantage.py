#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


RESEARCH_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a simple W4 objective-overlap summary.")
    parser.add_argument("--research-root", default=str(RESEARCH_ROOT))
    parser.add_argument("--model-id", default="qwen3_8b")
    parser.add_argument("--model-ids", default=None, help="Optional comma-separated model ids for a combined figure.")
    parser.add_argument("--bit", type=int, default=4)
    parser.add_argument(
        "--out-file",
        default=str(RESEARCH_ROOT / "figures" / "w4_objective_summary_combined.png"),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def display_name(name: str) -> str:
    normalized = name.lower()
    if "abnormal_peak" in normalized or normalized.endswith("overlap_peak"):
        return "Overlap+Head+Peak"
    if "head_focus" in normalized:
        return "Overlap+Head Focus"
    if "overlap" in normalized and "mse" not in normalized:
        return "Overlap"
    if "mse" in normalized:
        return "MSE"
    return name


def model_label(model_id: str) -> str:
    if model_id == "qwen3_8b":
        return "Qwen3-8B"
    if model_id == "qwen35_9b":
        return "Qwen3.5-9B"
    return model_id


def load_model_summary(research_root: Path, model_id: str, bit: int) -> tuple[list[str], list[float]]:
    summary_path = research_root / "results" / model_id / f"bit{bit}" / "overlap_summary.json"
    payload = load_json(summary_path)
    aggregate = payload.get("aggregate", {})
    compare_models = payload.get("compare_models", [])

    labels: list[str] = []
    overlap_values: list[float] = []
    for item in compare_models:
        model_name = item.get("name")
        if not model_name:
            continue
        overlap = aggregate.get(model_name, {}).get("overlap_mean")
        if overlap is None:
            continue
        labels.append(display_name(str(model_name)))
        overlap_values.append(float(overlap) * 100.0)
    return labels, overlap_values


def main() -> None:
    args = parse_args()
    research_root = Path(args.research_root)
    model_ids = [item.strip() for item in (args.model_ids.split(",") if args.model_ids else [args.model_id]) if item.strip()]
    summaries: list[tuple[str, list[str], list[float]]] = []
    for model_id in model_ids:
        labels, overlap_values = load_model_summary(research_root, model_id, args.bit)
        if labels:
            summaries.append((model_id, labels, overlap_values))

    if not summaries:
        raise SystemExit("no completed overlap summaries found for the requested model/bit")

    fig, axes = plt.subplots(1, len(summaries), figsize=(7.6 * len(summaries), 5.2), squeeze=False)
    palette = {"MSE": "#b14a27", "Overlap": "#6c8e47", "Overlap+Head Focus": "#8b5fbf", "Overlap+Head+Peak": "#c97b17"}

    for axis, (model_id, labels, overlap_values) in zip(axes[0], summaries):
        x_axis = np.arange(len(labels), dtype=np.float64)
        colors = [palette.get(label, "#5f6c7b") for label in labels]
        bars = axis.bar(x_axis, overlap_values, width=0.58, color=colors)
        axis.set_xticks(x_axis)
        axis.set_xticklabels(labels)
        axis.set_ylabel("Average overlap (%)")
        axis.set_ylim(0.0, min(100.0, max(overlap_values) * 1.15))
        axis.set_title(f"{model_label(model_id)} W{args.bit}")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

        for bar, value in zip(bars, overlap_values):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.8,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                color="#1f3b4d",
                fontweight="bold",
            )

    fig.suptitle(f"W{args.bit}: final output overlap by objective", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()