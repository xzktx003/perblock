#!/usr/bin/env python3
"""Plot L35 output distribution curves comparing adaptive methods (research_0612)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
WORKSPACE = ROOT.parents[1]
TRANSFORMERS_SRC = WORKSPACE / "research" / "research-20260406" / "third_party" / "transformers_main"
PROMPTS = WORKSPACE / "research_rkd" / "research_0518" / "data" / "probe_prompts.json"
ANALYZE = WORKSPACE / "research_rkd" / "research_0518" / "scripts" / "analyze_blockwise_overlap.py"

for p in (str(WORKSPACE), str(WORKSPACE / "research" / "research-20260403" / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_utils import enable_transformers_source, load_tokenizer_and_model
enable_transformers_source(str(TRANSFORMERS_SRC))
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(ANALYZE.parent))
import importlib.util
_spec = importlib.util.spec_from_file_location("block_overlap", ANALYZE)
_block_overlap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_block_overlap)

capture_block_hidden_states = _block_overlap.capture_block_hidden_states
resolve_output_projection = _block_overlap.resolve_output_projection
projection_to_device = _block_overlap.projection_to_device
select_hidden_states = _block_overlap.select_hidden_states
compute_overlap_metrics = _block_overlap.compute_overlap_metrics

TEMPERATURE = 0.65
TOPK = 64
NUM_POSITIONS = 32

COLORS = {
    "fp": "#2c3e50",
    "base_loq": "#7f8c8d",
    "lalw": "#2980b9",
    "als": "#8e44ad",
    "lalw_als": "#27ae60",
    "w4_mse": "#e74c3c",
}

MODELS_DIR = ROOT / "results" / "qwen3_8b" / "bit4" / "models"


def load_model(path, device):
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    model.eval()
    return model


def get_l35_distribution(model, tokenizer, prompts, device, last_block_idx=35):
    """Get probability distributions at L35 output for given prompts."""
    projection = resolve_output_projection(model)
    projection = projection_to_device(projection, device)

    all_probs = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            hidden = outputs.hidden_states[last_block_idx + 1]

            # Apply norm + lm_head
            if hasattr(model.model, "norm"):
                normed = model.model.norm(hidden)
            else:
                normed = hidden
            logits = normed @ projection["weight"].T
            if projection.get("bias") is not None:
                logits = logits + projection["bias"]

            # Temperature scaling
            probs = F.softmax(logits / TEMPERATURE, dim=-1)

            # Sample positions
            seq_len = probs.shape[1]
            positions = np.linspace(0, seq_len - 1, min(NUM_POSITIONS, seq_len), dtype=int)
            for pos in positions:
                all_probs.append(probs[0, pos].cpu())

    return torch.stack(all_probs)


def compute_band_curve(fp_probs, quant_probs, topk=TOPK):
    """Compute average probability mass per FP-ranked band."""
    fp_curves = []
    quant_curves = []
    overlaps = []

    for i in range(min(len(fp_probs), len(quant_probs))):
        fp_p = fp_probs[i]
        q_p = quant_probs[i]

        # Sort by FP probability (descending)
        sorted_idx = torch.argsort(fp_p, descending=True)
        fp_sorted = fp_p[sorted_idx[:topk]]
        q_sorted = q_p[sorted_idx[:topk]]

        fp_curves.append(fp_sorted.numpy())
        quant_curves.append(q_sorted.numpy())

        # Compute overlap
        overlap = torch.min(fp_p, q_p).sum().item()
        overlaps.append(overlap)

    return np.mean(fp_curves, axis=0), np.mean(quant_curves, axis=0), np.mean(overlaps)


def plot_distribution_comparison(results, output_path):
    """Plot L35 distribution curves for all methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Head rank curves
    ax = axes[0]
    ranks = np.arange(1, TOPK + 1)
    for name, (fp_curve, q_curve, overlap) in results.items():
        if name == "fp":
            ax.plot(ranks, fp_curve, color=COLORS["fp"], linewidth=2, label=f"FP (reference)")
        else:
            color = COLORS.get(name, "#333333")
            ax.plot(ranks, q_curve, color=color, linewidth=1.5,
                    label=f"{name} (overlap={overlap:.3f})")

    ax.set_xlabel("FP-ranked head position")
    ax.set_ylabel("Probability mass")
    ax.set_title("L35 Output Distribution (Head Top-64)")
    ax.legend(fontsize=8)
    ax.set_xlim(1, TOPK)
    ax.grid(True, alpha=0.3)

    # Right: Overlap bar chart
    ax = axes[1]
    names = [n for n in results if n != "fp"]
    overlaps = [results[n][2] for n in names]
    colors = [COLORS.get(n, "#333333") for n in names]
    bars = ax.barh(names, overlaps, color=colors, alpha=0.8)
    ax.set_xlabel("L35 Overlap with FP")
    ax.set_title("Distribution Overlap Comparison")
    ax.set_xlim(0.8, 1.0)
    for bar, val in zip(bars, overlaps):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved distribution plot to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--suffix", default="pile")
    args = parser.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)

    # Load prompts
    if PROMPTS.exists():
        prompts = json.loads(PROMPTS.read_text())[:8]
    else:
        prompts = ["The quick brown fox", "In a recent study", "Machine learning is",
                   "The capital of France", "def fibonacci(n):", "Once upon a time",
                   "The meaning of life", "According to research"]

    cache_path = ROOT / "results" / f"l35_curves_{args.suffix}.json"

    if args.skip_inference and cache_path.exists():
        print("Loading cached curves...")
        cached = json.loads(cache_path.read_text())
        # Reconstruct numpy arrays
        results = {}
        for k, v in cached.items():
            results[k] = (np.array(v["fp_curve"]), np.array(v["q_curve"]), v["overlap"])
    else:
        # Load FP model
        fp_model_path = "/data01/datasets/Qwen3-8B"
        print("Loading FP model...")
        tokenizer, _ = load_tokenizer_and_model(fp_model_path, device_map=args.device)
        fp_model = load_model(fp_model_path, args.device)
        fp_probs = get_l35_distribution(fp_model, tokenizer, prompts, args.device)
        del fp_model
        torch.cuda.empty_cache()

        # Compare models
        compare_specs = []
        suffix = args.suffix
        for name in ["base_loq", "lalw", "als", "lalw_als"]:
            model_name = f"{name}_{suffix}"
            model_path = MODELS_DIR / model_name
            if model_path.exists():
                compare_specs.append((name, model_path))

        # Also add W4-MSE from 0609
        mse_path = WORKSPACE / "research_rkd" / "research_0609" / "results" / "qwen3_8b" / "bit4" / "models" / "mse"
        if mse_path.exists():
            compare_specs.append(("w4_mse", mse_path))

        results = {}
        fp_curve_mean = np.mean([fp_probs[i][torch.argsort(fp_probs[i], descending=True)[:TOPK]].numpy()
                                  for i in range(len(fp_probs))], axis=0)
        results["fp"] = (fp_curve_mean, fp_curve_mean, 1.0)

        for name, path in compare_specs:
            print(f"Loading {name} from {path}...")
            q_model = load_model(path, args.device)
            q_probs = get_l35_distribution(q_model, tokenizer, prompts, args.device)
            fp_curve, q_curve, overlap = compute_band_curve(fp_probs, q_probs)
            results[name] = (fp_curve, q_curve, overlap)
            del q_model
            torch.cuda.empty_cache()
            print(f"  {name}: overlap = {overlap:.4f}")

        # Cache results
        cached = {}
        for k, (fp_c, q_c, ov) in results.items():
            cached[k] = {"fp_curve": fp_c.tolist(), "q_curve": q_c.tolist(), "overlap": ov}
        cache_path.write_text(json.dumps(cached, indent=2) + "\n")

    # Plot
    plot_distribution_comparison(results, FIG / f"l35_adaptive_comparison_{args.suffix}.png")


if __name__ == "__main__":
    main()
