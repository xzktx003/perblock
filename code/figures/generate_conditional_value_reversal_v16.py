#!/usr/bin/env python3
"""Plot how a block's measured value changes with the accepted block set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = REPO_ROOT / "code" / "research_propagation" / "results"
DATA_OUTPUT = REPO_ROOT / "code" / "figures" / "data" / "conditional_value_reversal_v16.csv"
FIGURE_STEM = REPO_ROOT / "img" / "conditional_value_reversal_v16"

EXPERIMENTS = {
    "Qwen3-4B": (
        RESULT_ROOT / "qwen3_4b_w3_full_budget_bihcba_20260825"
        / "conditional_forward_selection.json",
        RESULT_ROOT / "qwen3_4b_w3_full_budget_bihcba_20260825"
        / "conditional_reverse_selection.json",
    ),
    "Qwen3-8B": (
        RESULT_ROOT / "qwen3_8b_w3_full_budget_pareto_bihcba_20260825"
        / "conditional_forward_selection.json",
        RESULT_ROOT / "qwen3_8b_w3_full_budget_pareto_bihcba_20260825"
        / "conditional_reverse_selection.json",
    ),
    "Qwen3-14B": (
        RESULT_ROOT / "qwen3_14b_w3_full_budget_pareto_bihcba_20260825"
        / "conditional_forward_selection.json",
        RESULT_ROOT / "qwen3_14b_w3_full_budget_pareto_bihcba_20260825"
        / "conditional_reverse_selection.json",
    ),
    "Qwen3-32B": (
        RESULT_ROOT / "qwen3_32b_w3_screen_certified_composition_20260827"
        / "conditional_forward_certification.json",
        RESULT_ROOT / "qwen3_32b_w3_screen_certified_composition_20260827"
        / "conditional_reverse_certification.json",
    ),
}


def _nll_improvements(path: Path) -> dict[int, tuple[float, bool]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    improvements: dict[int, tuple[float, bool]] = {}
    for decision in payload["decisions"]:
        value = decision.get("deltas", {}).get(
            "nll_improvement", decision.get("nll_improvement")
        )
        if value is None:
            raise ValueError(f"missing NLL improvement in {path}")
        index = int(decision["block_index"])
        improvements[index] = (float(value), bool(decision["accepted"]))
    return improvements


def collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model, (forward_path, reverse_path) in EXPERIMENTS.items():
        forward = _nll_improvements(forward_path)
        reverse = _nll_improvements(reverse_path)
        if forward.keys() != reverse.keys():
            raise ValueError(f"forward/reverse block sets differ for {model}")
        for index in sorted(forward):
            forward_value, forward_accepted = forward[index]
            reverse_value, reverse_accepted = reverse[index]
            rows.append(
                {
                    "model": model,
                    "block_index": index,
                    "forward_nll_improvement": forward_value,
                    "reverse_nll_improvement": reverse_value,
                    "sign_reversal": forward_value * reverse_value < 0,
                    "acceptance_disagreement": forward_accepted != reverse_accepted,
                    "forward_accepted": forward_accepted,
                    "reverse_accepted": reverse_accepted,
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]]) -> None:
    DATA_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with DATA_OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict[str, object]]) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    for axis, model in zip(axes.flat, EXPERIMENTS, strict=True):
        model_rows = [row for row in rows if row["model"] == model]
        values = [
            abs(float(row[key]))
            for row in model_rows
            for key in ("forward_nll_improvement", "reverse_nll_improvement")
        ]
        limit = max(values) * 1.12
        axis.axhspan(0, limit, xmin=0.5, xmax=1.0, color="#E7F4E4", zorder=0)
        axis.axhline(0, color="#808080", linewidth=0.7)
        axis.axvline(0, color="#808080", linewidth=0.7)
        axis.plot([-limit, limit], [-limit, limit], color="#B8B8B8", linewidth=0.8,
                  linestyle="--", zorder=1)
        for row in model_rows:
            reversal = bool(row["sign_reversal"])
            disagreement = bool(row["acceptance_disagreement"])
            x = float(row["forward_nll_improvement"])
            y = float(row["reverse_nll_improvement"])
            axis.scatter(
                x,
                y,
                s=42 if reversal else 19,
                marker="D" if disagreement else "o",
                color="#C53D43" if reversal else "#426A8C",
                edgecolor="white",
                linewidth=0.5,
                alpha=0.95 if reversal else 0.72,
                zorder=3,
            )
            if reversal:
                axis.annotate(
                    str(row["block_index"]),
                    (x, y),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color="#8D2329",
                )
        reversals = sum(bool(row["sign_reversal"]) for row in model_rows)
        disagreements = sum(bool(row["acceptance_disagreement"]) for row in model_rows)
        axis.set_title(
            f"{model}: {reversals}/{len(model_rows)} sign reversals, "
            f"{disagreements} gate changes"
        )
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.ticklabel_format(axis="both", style="sci", scilimits=(-2, 2))
        axis.grid(color="#D7D7D7", linewidth=0.45, alpha=0.55)

    for axis in axes[-1, :]:
        axis.set_xlabel(r"Forward conditional value $\Delta\mathrm{NLL}_{\rightarrow}$")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"Reverse conditional value $\Delta\mathrm{NLL}_{\leftarrow}$")
    figure.suptitle(
        "A quantized block has no context-free value",
        fontsize=12,
        fontweight="bold",
    )
    figure.text(
        0.5,
        -0.02,
        "Red: the same block changes sign after the accepted set changes. "
        "Diamonds: the final risk gate also changes its decision.",
        ha="center",
        fontsize=8,
        color="#444444",
    )
    FIGURE_STEM.parent.mkdir(parents=True, exist_ok=True)
    svg_path = FIGURE_STEM.with_suffix(".svg")
    figure.savefig(svg_path)
    figure.savefig(FIGURE_STEM.with_suffix(".pdf"))
    figure.savefig(FIGURE_STEM.with_suffix(".png"), dpi=220)
    plt.close(figure)
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines())
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    rows = collect_rows()
    write_csv(rows)
    plot(rows)
    print(f"wrote {DATA_OUTPUT}")
    print(f"wrote {FIGURE_STEM.with_suffix('.svg')}")
    print(f"wrote {FIGURE_STEM.with_suffix('.pdf')}")
    print(f"wrote {FIGURE_STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
