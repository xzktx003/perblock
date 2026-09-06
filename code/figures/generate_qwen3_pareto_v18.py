#!/usr/bin/env python3
"""Generate the V18 matched-bit Qwen3 quality-frontier figure."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "code" / "figures" / "data" / "qwen3_pareto_v18.csv"
FIGURE_STEM = REPO_ROOT / "img" / "figure2_qwen3_pareto_v18"


@dataclass(frozen=True)
class Result:
    model: str
    method: str
    bits: float
    ppl: float
    macro: float


RESULTS = (
    Result("Qwen3-4B", "GPTQ", 4.3994, 12.4567, 63.8044),
    Result("Qwen3-4B", "OmniQuant", 4.3918, 12.3398, 63.4865),
    Result("Qwen3-4B", "AutoRound", 4.3918, 12.0977, 65.1302),
    Result("Qwen3-4B", "TesseraQ", 4.3918, 12.1110, 65.4357),
    Result("Qwen3-4B", "SliderQuant", 4.3918, 12.4423, 63.9054),
    Result("Qwen3-4B", "DPRQ", 4.3918, 11.6873, 65.4501),
    Result("Qwen3-4B", "CIRS", 4.3918, 11.7515, 66.1725),
    Result("Qwen3-8B", "GPTQ", 5.1070, 11.6319, 64.8856),
    Result("Qwen3-8B", "OmniQuant", 5.1018, 11.5509, 66.1808),
    Result("Qwen3-8B", "AutoRound", 5.1018, 11.1840, 68.9843),
    Result("Qwen3-8B", "TesseraQ", 5.1018, 11.2908, 67.8124),
    Result("Qwen3-8B", "DPRQ", 5.1018, 11.1429, 68.9333),
    Result("Qwen3-8B", "CIRS", 5.1018, 11.0409, 68.8252),
    Result("Qwen3-14B", "GPTQ", 4.5069, 9.9896, 69.2982),
    Result("Qwen3-14B", "OmniQuant", 4.5027, 9.9267, 71.3284),
    Result("Qwen3-14B", "AutoRound", 4.5027, 9.6736, 72.1452),
    Result("Qwen3-14B", "DPRQ", 4.5027, 9.6636, 72.2729),
    Result("Qwen3-14B", "TesseraQ", 4.5027, 9.5638, 72.4493),
    Result("Qwen3-14B", "CIRS", 4.5027, 9.5417, 72.2141),
    Result("Qwen3-32B", "GPTQ", 3.7627, 8.9821, 71.0292),
    Result("Qwen3-32B", "OmniQuant", 3.7590, 8.2222, 73.4863),
    Result("Qwen3-32B", "TesseraQ", 3.7590, 8.3149, 73.5947),
    Result("Qwen3-32B", "AutoRound", 3.7590, 8.5700, 73.7174),
    Result("Qwen3-32B", "DPRQ", 3.7590, 8.5722, 73.6897),
    Result("Qwen3-32B", "CIRS", 3.7590, 8.2412, 73.7052),
)

STYLE = {
    "GPTQ": ("#b7b7bf", "o"),
    "OmniQuant": ("#666666", "s"),
    "AutoRound": ("#1d1d1f", "D"),
    "TesseraQ": ("#5e7a9b", "P"),
    "SliderQuant": ("#9c6b50", "X"),
    "DPRQ": ("#7c8f6f", "^"),
    "CIRS": ("#d2a36c", "*"),
}


def pareto_front(points: list[Result]) -> list[Result]:
    front = []
    for point in points:
        dominated = any(
            other.ppl <= point.ppl
            and other.macro >= point.macro
            and (other.ppl < point.ppl or other.macro > point.macro)
            for other in points
        )
        if not dominated:
            front.append(point)
    return sorted(front, key=lambda item: item.ppl)


def write_data() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("model", "method", "average_bits", "ppl", "six_task_macro"))
        for item in RESULTS:
            writer.writerow((item.model, item.method, item.bits, item.ppl, item.macro))


def plot() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 180,
        }
    )
    models = ("Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B")
    figure, axes = plt.subplots(2, 2, figsize=(7.5, 5.4), constrained_layout=True)
    for axis, model in zip(axes.flat, models, strict=True):
        points = [item for item in RESULTS if item.model == model]
        front = pareto_front(points)
        axis.plot(
            [item.ppl for item in front],
            [item.macro for item in front],
            color="#1d1d1f",
            linewidth=1.2,
            zorder=1,
        )
        for point in points:
            color, marker = STYLE[point.method]
            size = 95 if point.method == "CIRS" else 45
            axis.scatter(
                point.ppl,
                point.macro,
                s=size,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
        frontier_names = " / ".join(item.method for item in front)
        bits = [item.bits for item in points]
        axis.set_title(
            f"{model}  ·  {min(bits):.3f}–{max(bits):.3f} bit\n"
            f"frontier: {frontier_names}",
            loc="left",
        )
        axis.set_xlabel("WikiText-2 PPL ↓")
        axis.set_ylabel("Six-task macro (%) ↑")
        axis.grid(color="#d9dce0", linewidth=0.55, alpha=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=0.12, y=0.18)

    handles = []
    labels = []
    for method, (color, marker) in STYLE.items():
        handles.append(
            plt.Line2D(
                [], [], marker=marker, linestyle="none", color=color,
                markeredgecolor="white", markersize=7 if method != "CIRS" else 10,
            )
        )
        labels.append(method)
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=7,
        frameon=False,
        handletextpad=0.25,
        columnspacing=1.0,
    )
    figure.suptitle(
        "Matched-bit quality frontiers change with model scale",
        fontsize=12,
        fontweight="bold",
    )
    FIGURE_STEM.parent.mkdir(parents=True, exist_ok=True)
    svg_path = FIGURE_STEM.with_suffix(".svg")
    figure.savefig(svg_path, bbox_inches="tight")
    figure.savefig(FIGURE_STEM.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(FIGURE_STEM.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines())
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    write_data()
    plot()
    print(f"wrote {DATA_PATH}")
    for suffix in (".svg", ".pdf", ".png"):
        print(f"wrote {FIGURE_STEM.with_suffix(suffix)}")


if __name__ == "__main__":
    main()
