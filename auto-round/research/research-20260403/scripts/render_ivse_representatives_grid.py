#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = ["ivse", "naive", "beam", "low_temperature"]
METHOD_LABELS = {
    "ivse": "IVSE",
    "naive": "Naive Sampling",
    "beam": "Beam Search",
    "low_temperature": "Low-Temp Sampling",
}
METHOD_COLORS = {
    "ivse": "#0f766e",
    "naive": "#b45309",
    "beam": "#1d4ed8",
    "low_temperature": "#7c3aed",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a multi-row IVSE representative figure grid.")
    parser.add_argument(
        "--row",
        nargs=2,
        action="append",
        metavar=("LABEL", "SUMMARY_JSON"),
        required=True,
        help="A row label and its corresponding summary.json path. Repeat for each row.",
    )
    parser.add_argument("--out", required=True, help="Output image path.")
    return parser.parse_args()


def load_summary(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def render_grid(rows: list[tuple[str, dict]], out_path: Path) -> None:
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, 3, figsize=(18, 4.3 * nrows), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.965, bottom=0.065, hspace=0.36, wspace=0.16)

    top_titles = ["IVSE trajectory", "actual logdet", "final eigenvalue distribution"]

    for row_index, (row_label, summary) in enumerate(rows):
        payload = summary["representative"]
        trajectory = payload["ivse"]["trajectory"]
        steps = np.arange(1, len(trajectory["actual_logdet"]) + 1)

        axes[row_index, 0].plot(
            steps,
            trajectory["normalized_actual_logdet"],
            color="#111827",
            linewidth=2.2,
            label="Actual logdet",
        )
        axes[row_index, 0].plot(
            steps,
            trajectory["normalized_surrogate"],
            color=METHOD_COLORS["ivse"],
            linewidth=2.2,
            label="Surrogate",
        )
        if row_index == 0:
            axes[row_index, 0].set_title(top_titles[0])
        axes[row_index, 0].text(
            0.03,
            0.96,
            f"Pearson={trajectory['pearson']:.3f}, Spearman={trajectory['spearman']:.3f}",
            transform=axes[row_index, 0].transAxes,
            va="top",
            ha="left",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.9},
        )
        axes[row_index, 0].set_xlabel("Generation step")
        axes[row_index, 0].set_ylabel("Normalized trajectory")
        axes[row_index, 0].grid(alpha=0.25)
        axes[row_index, 0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.86))

        for method_name in METHOD_ORDER:
            axes[row_index, 1].plot(
                steps,
                payload[method_name]["trajectory"]["actual_logdet"],
                color=METHOD_COLORS[method_name],
                linewidth=2.0,
                label=METHOD_LABELS[method_name],
            )
        if row_index == 0:
            axes[row_index, 1].set_title(top_titles[1])
        axes[row_index, 1].set_xlabel("Generation step")
        axes[row_index, 1].set_ylabel("Delta logdet")
        axes[row_index, 1].grid(alpha=0.25)
        axes[row_index, 1].legend(frameon=False, loc="upper left")

        for method_name in METHOD_ORDER:
            spectrum = np.asarray(payload[method_name]["trajectory"]["final_spectrum"], dtype=np.float64)
            axes[row_index, 2].plot(
                np.arange(1, len(spectrum) + 1),
                spectrum,
                color=METHOD_COLORS[method_name],
                linewidth=2.0,
                label=METHOD_LABELS[method_name],
            )
        if row_index == 0:
            axes[row_index, 2].set_title(top_titles[2])
        axes[row_index, 2].set_xlabel("Eigenvalue rank")
        axes[row_index, 2].set_ylabel("Normalized eigenvalue mass")
        axes[row_index, 2].set_yscale("log")
        axes[row_index, 2].grid(alpha=0.25)
        axes[row_index, 2].legend(frameon=False, loc="upper right")

        row_box = axes[row_index, 0].get_position()
        fig.text(
            0.02,
            0.5 * (row_box.y0 + row_box.y1),
            row_label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=15,
            fontweight="bold",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = [(label, load_summary(summary_path)) for label, summary_path in args.row]
    render_grid(rows, Path(args.out))


if __name__ == "__main__":
    main()