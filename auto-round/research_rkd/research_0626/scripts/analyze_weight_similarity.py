#!/usr/bin/env python3
"""Compute per-layer weight similarity to the last layer (research_0626).

For each transformer block L0..L{N-2} we measure how "similar" its weight set is
to the last block L{N-1}. Two complementary notions of similarity are reported:

1. **Aggregate cosine** (``cos_agg``): flatten ALL weight tensors inside the
   block into one long vector and compute cosine similarity vs the same
   flattening of the last block.  This captures global direction alignment.

2. **Per-module cosine** (``cos_per_module``): for each shared submodule name
   (e.g. ``self_attn.q_proj.weight``, ``mlp.down_proj.weight``) compute cosine
   similarity between the corresponding tensors of layer L and the last layer,
   then average across modules.  This captures per-projection alignment and is
   more robust to sign flips / block-size effects.

The ranking is produced by ``cos_per_module`` (primary) with ``cos_agg`` as a
sanity cross-check.  Results are saved to ``weight_similarity_analysis.json``
and a bar-plot ``layer_weight_similarity.png`` is generated.

Usage:
    python analyze_weight_similarity.py --model /data01/datasets/Qwen3-8B \
        --output ../results --last-block model.layers.35
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
for p in (str(WORKSPACE_ROOT), str(LEGACY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_utils import enable_transformers_source, read_model_type  # noqa: E402

TRANSFORMERS_SRC = WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main"


def _maybe_enable_transformers_src(model_path: str):
    model_type = read_model_type(model_path)
    if model_type in {"qwen3", "qwen3_5"} and TRANSFORMERS_SRC.exists():
        enable_transformers_source(str(TRANSFORMERS_SRC))


def _layer_idx_from_name(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def _flatten_layer_weights(model, layer_idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return (flattened concat of all weight tensors, per-module dict)."""
    per_module: dict[str, torch.Tensor] = {}
    flat_chunks: list[torch.Tensor] = []
    prefix = f"model.layers.{layer_idx}."
    for name, param in model.named_parameters():
        if not name.startswith(prefix) or "weight" not in name:
            continue
        # Drop the layer-index prefix so module names are comparable across layers.
        module_name = name[len(prefix):]
        w = param.data.detach().float().flatten()
        per_module[module_name] = w
        flat_chunks.append(w)
    if not flat_chunks:
        return torch.empty(0), {}
    return torch.cat(flat_chunks), per_module


def compute_weight_similarity(model, last_layer_idx: int) -> dict:
    """Compute similarity of every layer (except last) to the last layer."""
    last_flat, last_modules = _flatten_layer_weights(model, last_layer_idx)

    # Collect all candidate layers (all layers that have weights).
    all_layer_idxs: list[int] = []
    seen = set()
    for name, _ in model.named_parameters():
        if "layers." not in name or "weight" not in name:
            continue
        idx = _layer_idx_from_name(name)
        if idx is not None and idx not in seen:
            seen.add(idx)
            all_layer_idxs.append(idx)
    all_layer_idxs = sorted(all_layer_idxs)

    results = {}
    for idx in all_layer_idxs:
        flat, modules = _flatten_layer_weights(model, idx)
        cos_agg = float(F.cosine_similarity(
            flat.unsqueeze(0), last_flat.unsqueeze(0), dim=-1
        ).clamp(-1.0, 1.0).item()) if flat.numel() > 0 else 0.0

        # Per-module cosine: only modules present in BOTH layers.
        cos_vals: list[float] = []
        per_module_cos: dict[str, float] = {}
        for mname, w in modules.items():
            if mname in last_modules:
                ref = last_modules[mname]
                if ref.shape == w.shape and ref.numel() > 0:
                    c = float(F.cosine_similarity(
                        w.unsqueeze(0), ref.unsqueeze(0), dim=-1
                    ).clamp(-1.0, 1.0).item())
                    cos_vals.append(c)
                    per_module_cos[mname] = c
        cos_per_module = float(np.mean(cos_vals)) if cos_vals else 0.0

        results[f"model.layers.{idx}"] = {
            "layer_idx": idx,
            "cos_per_module": cos_per_module,
            "cos_agg": cos_agg,
            "num_modules": len(per_module_cos),
            "per_module_cos": per_module_cos,
        }

    return {
        "last_layer_idx": last_layer_idx,
        "last_layer_key": f"model.layers.{last_layer_idx}",
        "num_layers": len(all_layer_idxs),
        "layer_similarity": results,
    }


def rank_layers(sim_data: dict, topk: int = 2, exclude_last: bool = True,
                primary: str = "cos_agg") -> list[dict]:
    """Rank layers by similarity to last layer (descending).

    ``primary`` selects the ranking metric. ``cos_agg`` (aggregate flattened
    cosine) is the default because it is highly discriminative for late layers
    that are directionally aligned with the last block; ``cos_per_module`` tends
    to concentrate near a constant in high-dim weight spaces and is reported as
    a cross-check.
    """
    items = []
    last_key = sim_data["last_layer_key"]
    for key, info in sim_data["layer_similarity"].items():
        if exclude_last and key == last_key:
            continue
        items.append({"block_name": key, **{k: v for k, v in info.items() if k != "per_module_cos"}})
    items.sort(key=lambda x: x[primary], reverse=True)
    if topk > 0:
        items = items[:topk]
    return items


def plot_similarity(sim_data: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = sorted(sim_data["layer_similarity"].values(), key=lambda x: x["layer_idx"])
    idxs = [l["layer_idx"] for l in layers]
    cos_pm = [l["cos_per_module"] for l in layers]
    cos_agg = [l["cos_agg"] for l in layers]
    last_idx = sim_data["last_layer_idx"]

    fig, ax = plt.subplots(figsize=(12, 5))
    width = 0.4
    x = np.arange(len(idxs))
    ax.bar(x - width / 2, cos_pm, width, label="cos_per_module", color="#2E86C1")
    ax.bar(x + width / 2, cos_agg, width, label="cos_agg", color="#E67E22", alpha=0.8)
    # Highlight the last layer
    last_pos = idxs.index(last_idx) if last_idx in idxs else None
    if last_pos is not None:
        ax.axvspan(last_pos - 0.5, last_pos + 0.5, color="red", alpha=0.08)
        ax.annotate("last layer\n(self=1.0)", (last_pos, 1.0), ha="center", va="bottom",
                    color="red", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in idxs], rotation=90, fontsize=7)
    ax.set_ylabel("Cosine similarity to last layer")
    ax.set_title("Per-layer weight similarity to the last transformer block (Qwen3-8B)")
    ax.set_ylim(min(min(cos_pm), min(cos_agg)) - 0.05, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data01/datasets/Qwen3-8B")
    parser.add_argument("--output", default=None)
    parser.add_argument("--last-block", default="model.layers.35")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--topk", type=int, default=2, help="Number of most-similar layers to report")
    parser.add_argument("--primary", default="cos_agg", choices=("cos_agg", "cos_per_module"),
                        help="Ranking metric for top-k selection")
    args = parser.parse_args()

    out_dir = Path(args.output) if args.output else Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    _maybe_enable_transformers_src(args.model)

    last_layer_idx = int(args.last_block.split(".")[-1])

    print(f"Loading model from {args.model} (device={args.device})...")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=args.device, trust_remote_code=True
    )

    print("Computing weight similarity to last layer...")
    sim_data = compute_weight_similarity(model, last_layer_idx)

    topk_layers = rank_layers(sim_data, topk=args.topk, exclude_last=True, primary=args.primary)
    sim_data["topk_most_similar"] = topk_layers
    sim_data["config"] = {
        "model": args.model, "last_block": args.last_block, "topk": args.topk,
        "primary": args.primary,
    }

    out_json = out_dir / "weight_similarity_analysis.json"
    out_json.write_text(json.dumps(sim_data, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved similarity analysis -> {out_json}")

    plot_path = out_dir / "figures" / "layer_weight_similarity.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        plot_similarity(sim_data, plot_path)
        print(f"Saved figure -> {plot_path}")
    except Exception as e:
        print(f"[WARN] plotting failed: {e}")

    print("\n=== Top-{} most similar layers to {} ===".format(args.topk, args.last_block))
    for r in topk_layers:
        print(f"  {r['block_name']}: cos_per_module={r['cos_per_module']:.4f}  cos_agg={r['cos_agg']:.4f}")
    print("\n=== Per-layer summary (sorted by cos_per_module desc, excl. last) ===")
    all_sorted = sorted(sim_data["layer_similarity"].values(),
                        key=lambda x: x["cos_per_module"], reverse=True)
    for l in all_sorted:
        if l["layer_idx"] == last_layer_idx:
            continue
        print(f"  L{l['layer_idx']:2d}: cos_per_module={l['cos_per_module']:+.4f}  cos_agg={l['cos_agg']:+.4f}")


if __name__ == "__main__":
    main()
