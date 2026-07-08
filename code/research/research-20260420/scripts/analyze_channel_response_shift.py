#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = RESEARCH_ROOT.parent.parent
CHANNEL_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260416" / "scripts"
if str(CHANNEL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(CHANNEL_SCRIPT_DIR))

from analyze_channel_gradient_anchor import (  # type: ignore
    ChannelResponseCapture,
    compute_response_matrix,
    load_rows,
    maybe_clear_cuda_cache,
)
from model_utils import load_tokenizer_and_model, locate_decoder_layers_with_prefix  # type: ignore

EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare subset-average layer/channel gradient responses against the WikiText2 anchor.")
    parser.add_argument(
        "--model",
        default="/data01/home/chenzx/model/Qwen3-8B",
        help="Model path used for channel-response extraction.",
    )
    parser.add_argument(
        "--anchor-payload",
        default="research/research-20260416/results/qwen3_8b_channel_anchor/wikitext2_anchor_payload.npz",
        help="Existing WikiText2 anchor payload npz.",
    )
    parser.add_argument(
        "--high-dataset",
        default="research/research-20260420/data/gsm8k_high_128x512.jsonl",
        help="High-correlation subset jsonl.",
    )
    parser.add_argument(
        "--mid-dataset",
        default="research/research-20260420/data/gsm8k_mid_128x512.jsonl",
        help="Mid-correlation subset jsonl.",
    )
    parser.add_argument(
        "--low-dataset",
        default="research/research-20260420/data/gsm8k_low_128x512.jsonl",
        help="Low-correlation subset jsonl.",
    )
    parser.add_argument(
        "--out-json",
        default="research/research-20260420/analysis/channel_response_shift_summary.json",
        help="Where to write the summary json.",
    )
    parser.add_argument(
        "--figures-dir",
        default="research/research-20260420/figures",
        help="Directory for generated figures.",
    )
    parser.add_argument("--device", default="cuda:1", help="Torch device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer truncation length.")
    parser.add_argument(
        "--channel-metric",
        default="mean_square",
        choices=["mean_square", "mean_abs"],
        help="How to reduce token gradients into per-channel response strength.",
    )
    parser.add_argument("--top-k", type=int, default=32, help="Top-K channel overlap measured against the anchor.")
    parser.add_argument("--log-every", type=int, default=16, help="Progress log interval.")
    parser.add_argument("--cache-clear-every", type=int, default=16, help="CUDA cache clear interval.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument("--transformers-src", default=None, help="Optional local transformers checkout.")
    return parser.parse_args()


def to_absolute_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def cosine_similarity(x: np.ndarray, y: np.ndarray) -> float:
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= EPS:
        return 0.0
    return float(np.dot(x, y) / denom)


def topk_overlap(anchor_order: np.ndarray, sample_order: np.ndarray, top_k: int) -> float:
    actual_top_k = min(top_k, anchor_order.shape[0], sample_order.shape[0])
    if actual_top_k <= 0:
        return 0.0
    anchor_top = set(anchor_order[:actual_top_k].tolist())
    sample_top = set(sample_order[:actual_top_k].tolist())
    return float(len(anchor_top & sample_top) / actual_top_k)


def compute_subset_mean_response(
    model,
    tokenizer,
    capture: ChannelResponseCapture,
    rows: list[dict[str, Any]],
    max_length: int,
    device: torch.device,
    subset_name: str,
    log_every: int,
    cache_clear_every: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    running_sum: np.ndarray | None = None
    processed = 0
    start_time = time.time()

    for sample_index, row in enumerate(rows):
        response_matrix, meta = compute_response_matrix(
            model=model,
            tokenizer=tokenizer,
            capture=capture,
            text=row["text"],
            max_length=max_length,
            device=device,
        )
        if response_matrix is None:
            continue
        if running_sum is None:
            running_sum = np.zeros_like(response_matrix, dtype=np.float64)
        running_sum += response_matrix.astype(np.float64)
        processed += 1

        if log_every > 0 and processed % log_every == 0:
            elapsed = time.time() - start_time
            print(
                f"[subset:{subset_name}] processed {processed}/{len(rows)} samples in {elapsed / max(processed, 1):.2f}s/sample; last_loss={meta['loss']:.4f}",
                flush=True,
            )
        maybe_clear_cuda_cache(device, processed, cache_clear_every)

    if processed == 0 or running_sum is None:
        raise RuntimeError(f"No usable samples were processed for subset {subset_name}.")

    return (running_sum / processed).astype(np.float32), {"num_samples": processed}


def build_subset_summary(anchor_mean: np.ndarray, subset_mean: np.ndarray, subset_name: str, top_k: int) -> dict[str, Any]:
    anchor_layer_mass = anchor_mean.sum(axis=1).astype(np.float64)
    subset_layer_mass = subset_mean.sum(axis=1).astype(np.float64)
    anchor_layer_share = anchor_layer_mass / max(float(anchor_layer_mass.sum()), EPS)
    subset_layer_share = subset_layer_mass / max(float(subset_layer_mass.sum()), EPS)

    anchor_ranking = np.argsort(-anchor_mean, axis=1, kind="stable")
    subset_ranking = np.argsort(-subset_mean, axis=1, kind="stable")
    layer_cosine = np.asarray(
        [cosine_similarity(anchor_mean[layer_index].astype(np.float64), subset_mean[layer_index].astype(np.float64)) for layer_index in range(anchor_mean.shape[0])],
        dtype=np.float64,
    )
    layer_topk_overlap = np.asarray(
        [topk_overlap(anchor_ranking[layer_index], subset_ranking[layer_index], top_k) for layer_index in range(anchor_mean.shape[0])],
        dtype=np.float64,
    )
    anchor_top1 = anchor_ranking[:, 0].astype(int)
    subset_top1 = subset_ranking[:, 0].astype(int)
    top1_same = (anchor_top1 == subset_top1)
    weighted_topk_overlap = float(np.dot(anchor_layer_share, layer_topk_overlap))
    weighted_top1_same_ratio = float(np.dot(anchor_layer_share, top1_same.astype(np.float64)))

    def average_window(values: np.ndarray, start: int, end: int) -> float:
        window = values[start:end]
        if window.size == 0:
            return 0.0
        return float(window.mean())

    layer_rows = []
    for layer_index in range(anchor_mean.shape[0]):
        layer_rows.append(
            {
                "layer_index": int(layer_index),
                "anchor_layer_share": float(anchor_layer_share[layer_index]),
                "subset_layer_share": float(subset_layer_share[layer_index]),
                "share_delta": float(subset_layer_share[layer_index] - anchor_layer_share[layer_index]),
                "cosine_to_anchor": float(layer_cosine[layer_index]),
                f"top{top_k}_overlap": float(layer_topk_overlap[layer_index]),
                "anchor_top1_channel": int(anchor_top1[layer_index]),
                "subset_top1_channel": int(subset_top1[layer_index]),
                "top1_same": bool(top1_same[layer_index]),
            }
        )

    top_shift_layers = sorted(layer_rows, key=lambda item: abs(item["share_delta"]), reverse=True)[:5]
    low_overlap_layers = sorted(layer_rows, key=lambda item: item[f"top{top_k}_overlap"])[:5]
    high_overlap_layers = sorted(layer_rows, key=lambda item: item[f"top{top_k}_overlap"], reverse=True)[:5]

    return {
        "subset_name": subset_name,
        "num_layers": int(anchor_mean.shape[0]),
        "top_k": int(top_k),
        "layer_mass_share": subset_layer_share.tolist(),
        "layer_mass_corr_to_anchor": float(np.corrcoef(anchor_layer_share, subset_layer_share)[0, 1]),
        "layer_cosine_mean": float(layer_cosine.mean()),
        f"top{top_k}_overlap_mean": float(layer_topk_overlap.mean()),
        f"weighted_top{top_k}_overlap": weighted_topk_overlap,
        "top1_same_count": int(top1_same.sum()),
        "top1_same_ratio": float(top1_same.mean()),
        "weighted_top1_same_ratio": weighted_top1_same_ratio,
        f"front12_top{top_k}_overlap": average_window(layer_topk_overlap, 0, 12),
        f"mid12_top{top_k}_overlap": average_window(layer_topk_overlap, 12, 24),
        f"tail12_top{top_k}_overlap": average_window(layer_topk_overlap, 24, 36),
        "top1_same_layers": [int(index) for index in np.where(top1_same)[0]],
        "highest_response_layers": [int(index) for index in np.argsort(-subset_layer_share)[:5]],
        "largest_mass_shift_layers": top_shift_layers,
        f"lowest_top{top_k}_overlap_layers": low_overlap_layers,
        f"highest_top{top_k}_overlap_layers": high_overlap_layers,
        "per_layer": layer_rows,
    }


def plot_layer_mass(anchor_share: np.ndarray, subset_shares: dict[str, np.ndarray], out_path: Path) -> None:
    layers = np.arange(anchor_share.shape[0])
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(layers, anchor_share, marker="o", linewidth=2.2, label="WikiText2")
    color_map = {
        "gsm8k_high": "#d1495b",
        "gsm8k_mid": "#edae49",
        "gsm8k_low": "#00798c",
    }
    label_map = {
        "gsm8k_high": "GSM8K-High",
        "gsm8k_mid": "GSM8K-Mid",
        "gsm8k_low": "GSM8K-Low",
    }
    for subset_name, share in subset_shares.items():
        ax.plot(layers, share, marker="o", linewidth=1.8, alpha=0.95, label=label_map[subset_name], color=color_map[subset_name])
    ax.set_title("Per-layer Mean Gradient Mass Share vs WikiText2 Anchor")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Normalized Layer Mass")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_topk_overlap(subset_metrics: dict[str, dict[str, Any]], top_k: int, out_path: Path) -> None:
    layers = np.arange(len(next(iter(subset_metrics.values()))["per_layer"]))
    fig, ax = plt.subplots(figsize=(12, 6))
    color_map = {
        "gsm8k_high": "#d1495b",
        "gsm8k_mid": "#edae49",
        "gsm8k_low": "#00798c",
    }
    label_map = {
        "gsm8k_high": "GSM8K-High",
        "gsm8k_mid": "GSM8K-Mid",
        "gsm8k_low": "GSM8K-Low",
    }
    for subset_name, payload in subset_metrics.items():
        overlap = np.asarray([row[f"top{top_k}_overlap"] for row in payload["per_layer"]], dtype=np.float64)
        ax.plot(layers, overlap, marker="o", linewidth=1.8, alpha=0.95, label=label_map[subset_name], color=color_map[subset_name])
    ax.set_title(f"Per-layer Top-{top_k} Strong-channel Overlap vs WikiText2")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel(f"Top-{top_k} Overlap Ratio")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    anchor_payload_path = to_absolute_path(args.anchor_payload)
    figures_dir = to_absolute_path(args.figures_dir)
    out_json_path = to_absolute_path(args.out_json)
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    anchor_payload = np.load(anchor_payload_path, allow_pickle=True)
    anchor_mean = np.asarray(anchor_payload["anchor_mean"], dtype=np.float32)

    dataset_paths = {
        "gsm8k_high": to_absolute_path(args.high_dataset),
        "gsm8k_mid": to_absolute_path(args.mid_dataset),
        "gsm8k_low": to_absolute_path(args.low_dataset),
    }
    dataset_rows = {name: load_rows(path, None) for name, path in dataset_paths.items()}

    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    _, decoder_layers = locate_decoder_layers_with_prefix(model)
    capture = ChannelResponseCapture(decoder_layers, metric=args.channel_metric)
    model_device = next(model.parameters()).device

    subset_means: dict[str, np.ndarray] = {}
    subset_metrics: dict[str, dict[str, Any]] = {}
    try:
        for subset_name, rows in dataset_rows.items():
            subset_mean, subset_meta = compute_subset_mean_response(
                model=model,
                tokenizer=tokenizer,
                capture=capture,
                rows=rows,
                max_length=args.max_length,
                device=model_device,
                subset_name=subset_name,
                log_every=args.log_every,
                cache_clear_every=args.cache_clear_every,
            )
            subset_means[subset_name] = subset_mean
            subset_metrics[subset_name] = {
                **subset_meta,
                **build_subset_summary(anchor_mean, subset_mean, subset_name, args.top_k),
            }
    finally:
        capture.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    anchor_layer_share = (anchor_mean.sum(axis=1) / max(float(anchor_mean.sum()), EPS)).astype(np.float64)
    plot_layer_mass(
        anchor_layer_share,
        {name: np.asarray(metrics["layer_mass_share"], dtype=np.float64) for name, metrics in subset_metrics.items()},
        figures_dir / "channel_response_layer_mass_compare.png",
    )
    plot_topk_overlap(subset_metrics, args.top_k, figures_dir / f"channel_response_top{args.top_k}_overlap.png")

    np.savez_compressed(
        out_json_path.with_suffix(".npz"),
        anchor_mean=anchor_mean.astype(np.float32),
        gsm8k_high_mean=subset_means["gsm8k_high"].astype(np.float32),
        gsm8k_mid_mean=subset_means["gsm8k_mid"].astype(np.float32),
        gsm8k_low_mean=subset_means["gsm8k_low"].astype(np.float32),
    )

    summary = {
        "anchor_payload": str(anchor_payload_path),
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "channel_metric": args.channel_metric,
        "top_k": int(args.top_k),
        "figures": {
            "layer_mass_compare": str(figures_dir / "channel_response_layer_mass_compare.png"),
            "topk_overlap": str(figures_dir / f"channel_response_top{args.top_k}_overlap.png"),
        },
        "subsets": subset_metrics,
    }
    out_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": str(out_json_path), "figures": summary["figures"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()