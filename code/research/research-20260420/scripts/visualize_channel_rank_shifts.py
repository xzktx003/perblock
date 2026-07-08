#!/usr/bin/env python3
from __future__ import annotations

import argparse
import colorsys
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


DATASET_ORDER = ["wikitext2", "gsm8k_high", "gsm8k_mid", "gsm8k_low"]
DATASET_LABELS = {
    "wikitext2": "WikiText2",
    "gsm8k_high": "GSM8K-High",
    "gsm8k_mid": "GSM8K-Mid",
    "gsm8k_low": "GSM8K-Low",
}
NPZ_KEYS = {
    "wikitext2": "anchor_mean",
    "gsm8k_high": "gsm8k_high_mean",
    "gsm8k_mid": "gsm8k_mid_mean",
    "gsm8k_low": "gsm8k_low_mean",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize channel-rank shifts against the WikiText2 anchor.")
    parser.add_argument(
        "--input-npz",
        default="research/research-20260420/analysis/channel_response_shift_summary.npz",
        help="NPZ containing anchor_mean and subset mean matrices.",
    )
    parser.add_argument(
        "--output-json",
        default="research/research-20260420/analysis/channel_rank_visual_summary.json",
        help="Where to write the machine-readable rank summary.",
    )
    parser.add_argument(
        "--figures-dir",
        default="research/research-20260420/figures",
        help="Directory for generated figures.",
    )
    parser.add_argument(
        "--selected-layers",
        default="0,1,2,10,11,12",
        help="Comma-separated layer indices to visualize with per-layer rank heatmaps.",
    )
    parser.add_argument("--top-k", type=int, default=32, help="Top-K channels used for rank comparisons.")
    parser.add_argument(
        "--focus-top-n",
        type=int,
        default=12,
        help="Use the union of each dataset's top-N channels as the row set for rank heatmaps.",
    )
    parser.add_argument(
        "--frequency-top-n",
        type=int,
        default=10,
        help="Count how often a channel enters each layer's top-N set in early layers.",
    )
    parser.add_argument(
        "--frequency-layers",
        default="0:12",
        help="Layer range used for top-N frequency counts. Format start:end, end exclusive.",
    )
    parser.add_argument(
        "--relation-top-n",
        type=int,
        default=10,
        help="Per-layer top-N channels shown in the rank-relation diagram.",
    )
    return parser.parse_args()


def to_absolute_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def parse_layer_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_range(value: str) -> list[int]:
    start_str, end_str = value.split(":", maxsplit=1)
    start = int(start_str)
    end = int(end_str)
    return list(range(start, end))


def top_rank_list(matrix: np.ndarray, layer_index: int, top_k: int) -> list[int]:
    return np.argsort(-matrix[layer_index], kind="stable")[:top_k].astype(int).tolist()


def rank_lookup(rank_list: list[int]) -> dict[int, int]:
    return {channel_id: rank_index + 1 for rank_index, channel_id in enumerate(rank_list)}


def sort_focus_channels(
    focus_channels: set[int],
    anchor_top: list[int],
    lookups: dict[str, dict[int, int]],
) -> list[int]:
    anchor_position = {channel_id: idx for idx, channel_id in enumerate(anchor_top)}

    def key(channel_id: int) -> tuple[int, int, int, int]:
        anchor_rank = lookups["wikitext2"].get(channel_id, 10_000)
        best_subset_rank = min(lookups[name].get(channel_id, 10_000) for name in DATASET_ORDER[1:])
        appears_in = sum(1 for name in DATASET_ORDER if channel_id in lookups[name])
        return (
            0 if channel_id in anchor_position else 1,
            anchor_position.get(channel_id, 10_000),
            best_subset_rank,
            -appears_in,
        )

    return sorted(focus_channels, key=key)


def build_layer_payload(
    arrays: dict[str, np.ndarray],
    anchor_layer_share: np.ndarray,
    layer_index: int,
    top_k: int,
    focus_top_n: int,
) -> dict[str, Any]:
    ranks = {name: top_rank_list(matrix, layer_index, top_k) for name, matrix in arrays.items()}
    lookups = {name: rank_lookup(rank_list) for name, rank_list in ranks.items()}

    focus_channels: set[int] = set(ranks["wikitext2"][:focus_top_n])
    for dataset_name in DATASET_ORDER[1:]:
        focus_channels.update(ranks[dataset_name][:focus_top_n])
    ordered_channels = sort_focus_channels(focus_channels, ranks["wikitext2"][:focus_top_n], lookups)

    rank_matrix = np.zeros((len(ordered_channels), len(DATASET_ORDER)), dtype=np.int32)
    presence_matrix = np.zeros_like(rank_matrix, dtype=bool)
    for row_index, channel_id in enumerate(ordered_channels):
        for column_index, dataset_name in enumerate(DATASET_ORDER):
            rank_value = lookups[dataset_name].get(channel_id, 0)
            rank_matrix[row_index, column_index] = rank_value
            presence_matrix[row_index, column_index] = rank_value > 0

    overlap_counts = {
        dataset_name: int(len(set(ranks["wikitext2"]) & set(ranks[dataset_name])))
        for dataset_name in DATASET_ORDER[1:]
    }

    return {
        "layer_index": int(layer_index),
        "anchor_layer_share": float(anchor_layer_share[layer_index]),
        "focus_channels": [int(channel_id) for channel_id in ordered_channels],
        "rank_matrix": rank_matrix.tolist(),
        "overlap_counts": overlap_counts,
        "top32": {dataset_name: [int(channel_id) for channel_id in rank_list] for dataset_name, rank_list in ranks.items()},
    }


def channel_relation_color(channel_id: int) -> tuple[float, float, float]:
    hue = (channel_id * 0.6180339887498949) % 1.0
    return colorsys.hsv_to_rgb(hue, 0.42, 0.95)


def build_relation_payload(
    arrays: dict[str, np.ndarray],
    anchor_layer_share: np.ndarray,
    layer_index: int,
    top_n: int,
) -> dict[str, Any]:
    topn = {name: top_rank_list(matrix, layer_index, top_n) for name, matrix in arrays.items()}
    lookups = {name: rank_lookup(rank_list) for name, rank_list in topn.items()}

    appearance_counter: Counter[int] = Counter()
    for rank_list in topn.values():
        appearance_counter.update(rank_list)

    repeated_channels = sorted(
        [channel_id for channel_id, count in appearance_counter.items() if count >= 2],
        key=lambda channel_id: (
            -appearance_counter[channel_id],
            lookups["wikitext2"].get(channel_id, 10_000),
            channel_id,
        ),
    )
    overlap_to_anchor = {
        dataset_name: int(len(set(topn["wikitext2"]) & set(topn[dataset_name])))
        for dataset_name in DATASET_ORDER[1:]
    }
    return {
        "layer_index": int(layer_index),
        "anchor_layer_share": float(anchor_layer_share[layer_index]),
        "top_n": int(top_n),
        "topn": {dataset_name: [int(channel_id) for channel_id in rank_list] for dataset_name, rank_list in topn.items()},
        "appearance_counts": {str(channel_id): int(count) for channel_id, count in sorted(appearance_counter.items())},
        "repeated_channels": [int(channel_id) for channel_id in repeated_channels],
        "overlap_to_anchor": overlap_to_anchor,
    }


def plot_layer_rank_heatmaps(layer_payloads: list[dict[str, Any]], top_k: int, out_path: Path) -> None:
    columns = min(3, len(layer_payloads))
    rows = int(math.ceil(len(layer_payloads) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(6.4 * columns, 0.42 * max(len(payload["focus_channels"]) for payload in layer_payloads) * rows + 2.8),
    )
    axes_array = np.atleast_1d(axes).reshape(rows, columns)
    cmap = plt.cm.YlGnBu_r.copy()
    cmap.set_bad("#f4f4f4")
    image = None

    for subplot_index, payload in enumerate(layer_payloads):
        axis = axes_array[subplot_index // columns, subplot_index % columns]
        rank_matrix = np.asarray(payload["rank_matrix"], dtype=np.float64)
        masked = np.ma.masked_where(rank_matrix <= 0, rank_matrix)
        image = axis.imshow(masked, aspect="auto", cmap=cmap, vmin=1, vmax=top_k)

        axis.set_xticks(np.arange(len(DATASET_ORDER)))
        axis.set_xticklabels([DATASET_LABELS[name] for name in DATASET_ORDER], rotation=25, ha="right")
        axis.set_yticks(np.arange(len(payload["focus_channels"])))
        axis.set_yticklabels([str(channel_id) for channel_id in payload["focus_channels"]], fontsize=8)
        axis.set_xlabel("Dataset")
        axis.set_ylabel("Channel ID")

        overlap_text = "/".join(
            str(payload["overlap_counts"][dataset_name]) for dataset_name in ["gsm8k_high", "gsm8k_mid", "gsm8k_low"]
        )
        axis.set_title(
            f"Layer {payload['layer_index']} | anchor share={payload['anchor_layer_share']:.3f}\n"
            f"Top-{top_k} overlap H/M/L = {overlap_text}",
            fontsize=10,
        )

        axis.set_xticks(np.arange(-0.5, len(DATASET_ORDER), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(payload["focus_channels"]), 1), minor=True)
        axis.grid(which="minor", color="#d9d9d9", linewidth=0.6)
        axis.tick_params(which="minor", bottom=False, left=False)

        for row_index, channel_id in enumerate(payload["focus_channels"]):
            for column_index, dataset_name in enumerate(DATASET_ORDER):
                rank_value = int(rank_matrix[row_index, column_index])
                text = str(rank_value) if rank_value > 0 else "-"
                text_color = "white" if 0 < rank_value <= max(8, top_k // 4) else ("#1f1f1f" if rank_value > 0 else "#9a9a9a")
                axis.text(column_index, row_index, text, ha="center", va="center", fontsize=7, color=text_color)

    total_axes = rows * columns
    for subplot_index in range(len(layer_payloads), total_axes):
        axes_array[subplot_index // columns, subplot_index % columns].axis("off")

    if image is not None:
        fig.subplots_adjust(left=0.07, right=0.88, bottom=0.05, top=0.955, wspace=0.18, hspace=0.22)
        colorbar_axis = fig.add_axes([0.90, 0.16, 0.018, 0.66])
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("Rank within Top-K (blank = outside Top-K)")
    else:
        fig.subplots_adjust(left=0.07, right=0.88, bottom=0.05, top=0.955, wspace=0.18, hspace=0.22)

    fig.suptitle("Selected-layer Top-32 strong-channel rank shifts", fontsize=14, y=0.995)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_frequency_payload(
    arrays: dict[str, np.ndarray],
    layers: list[int],
    top_n: int,
) -> dict[str, Any]:
    counts = {dataset_name: Counter() for dataset_name in DATASET_ORDER}
    for dataset_name, matrix in arrays.items():
        for layer_index in layers:
            counts[dataset_name].update(top_rank_list(matrix, layer_index, top_n))

    selected_channels: set[int] = set()
    for dataset_name in DATASET_ORDER:
        selected_channels.update(channel_id for channel_id, _ in counts[dataset_name].most_common(10))

    def sort_key(channel_id: int) -> tuple[int, int, int]:
        return (
            -counts["wikitext2"][channel_id],
            -max(counts[dataset_name][channel_id] for dataset_name in DATASET_ORDER),
            channel_id,
        )

    ordered_channels = sorted(selected_channels, key=sort_key)
    frequency_matrix = np.asarray(
        [[counts[dataset_name][channel_id] for dataset_name in DATASET_ORDER] for channel_id in ordered_channels],
        dtype=np.int32,
    )

    return {
        "layers": [int(layer_index) for layer_index in layers],
        "top_n": int(top_n),
        "channels": [int(channel_id) for channel_id in ordered_channels],
        "frequency_matrix": frequency_matrix.tolist(),
    }


def plot_frequency_heatmap(payload: dict[str, Any], out_path: Path) -> None:
    frequency_matrix = np.asarray(payload["frequency_matrix"], dtype=np.float64)
    fig_height = max(4.5, 0.42 * len(payload["channels"]) + 2.0)
    fig, axis = plt.subplots(figsize=(9.0, fig_height))
    image = axis.imshow(frequency_matrix, aspect="auto", cmap="Blues", vmin=0, vmax=max(payload["layers"]) + 1)

    axis.set_xticks(np.arange(len(DATASET_ORDER)))
    axis.set_xticklabels([DATASET_LABELS[name] for name in DATASET_ORDER], rotation=20, ha="right")
    axis.set_yticks(np.arange(len(payload["channels"])))
    axis.set_yticklabels([str(channel_id) for channel_id in payload["channels"]], fontsize=9)
    axis.set_xlabel("Dataset")
    axis.set_ylabel("Channel ID")
    layer_range_text = f"layers {payload['layers'][0]}-{payload['layers'][-1]}"
    axis.set_title(f"Front-layer Top-{payload['top_n']} frequency by channel ({layer_range_text})")

    axis.set_xticks(np.arange(-0.5, len(DATASET_ORDER), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(payload["channels"]), 1), minor=True)
    axis.grid(which="minor", color="#d9d9d9", linewidth=0.6)
    axis.tick_params(which="minor", bottom=False, left=False)

    for row_index, channel_id in enumerate(payload["channels"]):
        for column_index, dataset_name in enumerate(DATASET_ORDER):
            value = int(frequency_matrix[row_index, column_index])
            text_color = "white" if value >= 7 else "#1f1f1f"
            axis.text(column_index, row_index, str(value), ha="center", va="center", fontsize=8, color=text_color)

    colorbar = fig.colorbar(image, ax=axis, shrink=0.92, pad=0.02)
    colorbar.set_label("Count of entering a layer's Top-N set")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_relation_panels(payloads: list[dict[str, Any]], out_path: Path) -> None:
    columns = min(2, len(payloads))
    rows = int(math.ceil(len(payloads) / columns))
    top_n = max(payload["top_n"] for payload in payloads)
    fig, axes = plt.subplots(rows, columns, figsize=(14.5, rows * (0.72 * top_n + 2.4)))
    axes_array = np.atleast_1d(axes).reshape(rows, columns)
    dataset_edge_colors = {
        "wikitext2": "#111827",
        "gsm8k_high": "#d1495b",
        "gsm8k_mid": "#edae49",
        "gsm8k_low": "#00798c",
    }

    for subplot_index, payload in enumerate(payloads):
        axis = axes_array[subplot_index // columns, subplot_index % columns]
        topn = payload["topn"]
        lookups = {name: rank_lookup(rank_list) for name, rank_list in topn.items()}
        repeated_channels = set(payload["repeated_channels"])

        axis.set_xlim(-0.45, len(DATASET_ORDER) - 0.55)
        axis.set_ylim(payload["top_n"] + 0.75, 0.25)
        axis.set_xticks([])
        axis.set_yticks(range(1, payload["top_n"] + 1))
        axis.set_yticklabels([f"#{rank}" for rank in range(1, payload["top_n"] + 1)], fontsize=9)
        axis.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.22)
        for x in range(len(DATASET_ORDER) - 1):
            axis.axvline(x + 0.5, color="#e5e7eb", linewidth=1.0, zorder=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

        for x, dataset_name in enumerate(DATASET_ORDER):
            axis.text(
                x,
                0.42,
                DATASET_LABELS[dataset_name],
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color=dataset_edge_colors[dataset_name],
            )

        for channel_id in repeated_channels:
            color = channel_relation_color(channel_id)
            positions: list[tuple[float, float]] = []
            for dataset_index, dataset_name in enumerate(DATASET_ORDER):
                rank_value = lookups[dataset_name].get(channel_id)
                if rank_value is not None:
                    positions.append((dataset_index, float(rank_value)))
            for (x1, y1), (x2, y2) in zip(positions[:-1], positions[1:]):
                axis.plot([x1, x2], [y1, y2], color=color, linewidth=1.8, alpha=0.82, zorder=1)

        for dataset_index, dataset_name in enumerate(DATASET_ORDER):
            for rank_index, channel_id in enumerate(topn[dataset_name], start=1):
                repeated = channel_id in repeated_channels
                facecolor = channel_relation_color(channel_id) if repeated else (1.0, 1.0, 1.0)
                text_color = "#0f172a" if repeated else "#374151"
                axis.text(
                    dataset_index,
                    rank_index,
                    str(channel_id),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=text_color,
                    bbox={
                        "boxstyle": "round,pad=0.25,rounding_size=0.16",
                        "facecolor": facecolor,
                        "edgecolor": dataset_edge_colors[dataset_name],
                        "linewidth": 1.2,
                    },
                    zorder=2,
                )

        overlap_text = "/".join(
            str(payload["overlap_to_anchor"][dataset_name]) for dataset_name in ["gsm8k_high", "gsm8k_mid", "gsm8k_low"]
        )
        axis.set_title(
            f"Layer {payload['layer_index']} | anchor share={payload['anchor_layer_share']:.3f} | "
            f"Top-{payload['top_n']} overlap vs WikiText2 = {overlap_text}",
            fontsize=10,
        )

    total_axes = rows * columns
    for subplot_index in range(len(payloads), total_axes):
        axes_array[subplot_index // columns, subplot_index % columns].axis("off")

    fig.suptitle(
        "Per-layer Top-10 output-channel rank relations (same fill color = same channel across datasets)",
        fontsize=14,
        y=0.995,
    )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.04, top=0.955, wspace=0.16, hspace=0.28)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_npz_path = to_absolute_path(args.input_npz)
    output_json_path = to_absolute_path(args.output_json)
    figures_dir = to_absolute_path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    selected_layers = parse_layer_list(args.selected_layers)
    frequency_layers = parse_range(args.frequency_layers)

    npz_payload = np.load(input_npz_path, allow_pickle=True)
    arrays = {dataset_name: np.asarray(npz_payload[npz_key], dtype=np.float32) for dataset_name, npz_key in NPZ_KEYS.items()}
    anchor_layer_share = arrays["wikitext2"].sum(axis=1).astype(np.float64)
    anchor_layer_share /= max(float(anchor_layer_share.sum()), 1e-12)

    layer_payloads = [
        build_layer_payload(arrays, anchor_layer_share, layer_index, args.top_k, args.focus_top_n)
        for layer_index in selected_layers
    ]
    layer_rank_path = figures_dir / "channel_rank_selected_layers.png"
    plot_layer_rank_heatmaps(layer_payloads, args.top_k, layer_rank_path)

    frequency_payload = build_frequency_payload(arrays, frequency_layers, args.frequency_top_n)
    frequency_path = figures_dir / "channel_rank_front12_frequency.png"
    plot_frequency_heatmap(frequency_payload, frequency_path)

    relation_payloads = [
        build_relation_payload(arrays, anchor_layer_share, layer_index, args.relation_top_n)
        for layer_index in selected_layers
    ]
    relation_path = figures_dir / "channel_rank_top10_relations.png"
    plot_relation_panels(relation_payloads, relation_path)

    summary = {
        "input_npz": str(input_npz_path),
        "top_k": int(args.top_k),
        "focus_top_n": int(args.focus_top_n),
        "frequency_top_n": int(args.frequency_top_n),
        "relation_top_n": int(args.relation_top_n),
        "figures": {
            "selected_layer_rank_heatmap": str(layer_rank_path),
            "front_layer_frequency_heatmap": str(frequency_path),
            "selected_layer_relation_diagram": str(relation_path),
        },
        "selected_layers": layer_payloads,
        "selected_layer_relations": relation_payloads,
        "front_layer_frequency": frequency_payload,
    }
    output_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": str(output_json_path), "figures": summary["figures"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()