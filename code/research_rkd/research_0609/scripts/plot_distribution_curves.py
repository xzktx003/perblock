#!/usr/bin/env python3
"""L35 final output distribution curves only (no per-layer plots)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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

if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
LEGACY = WORKSPACE / "research" / "research-20260403" / "scripts"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

from model_utils import enable_transformers_source, load_tokenizer_and_model  # noqa: E402

enable_transformers_source(str(TRANSFORMERS_SRC))
from transformers import AutoModelForCausalLM  # noqa: E402


def load_compare_model(path: Path, device: str) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model

# Import overlap helpers from the official analyzer (same metric as Phase-1 gate).
sys.path.insert(0, str(ANALYZE.parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("block_overlap", ANALYZE)
_block_overlap = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_block_overlap)

capture_block_hidden_states = _block_overlap.capture_block_hidden_states
resolve_output_projection = _block_overlap.resolve_output_projection
projection_to_device = _block_overlap.projection_to_device
select_hidden_states = _block_overlap.select_hidden_states
compute_overlap_metrics = _block_overlap.compute_overlap_metrics

COLORS = {
    "fp": "#2c3e50",
    "w4_mse": "#7f8c8d",
    "full_rkl": "#c0392b",
    "last_rkl": "#2980b9",
    "mid_huber": "#8e44ad",
    "loq": "#27ae60",
}

# FP + five compare methods (match report §4 table).
COMPARE_SPECS = [
    ("W4-MSE", "w4_mse", ROOT / "results" / "qwen3_8b" / "bit4" / "models" / "mse"),
    ("Full-net Band-RKL", "full_rkl", WORKSPACE / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "models" / "rkl"),
    ("Last-layer RKL", "last_rkl", ROOT / "results" / "qwen3_8b" / "bit4" / "models" / "abl_tail_a2_mse_last_band_fkl"),
    ("Mid Huber", "mid_huber", ROOT / "results" / "qwen3_8b" / "bit4" / "models" / "abl_mid_h3_huber"),
    ("LOQ Huber+last", "loq", ROOT / "results" / "qwen3_8b" / "bit4" / "models" / "loq_huber_last_band"),
]

TEMPERATURE = 0.65
TOPK = 64
NUM_POSITIONS = 32
LAST_BLOCK_INDEX = 35


def band_head_curves(ref_probs: torch.Tensor, cmp_probs: torch.Tensor, topk: int) -> tuple[np.ndarray, np.ndarray, float]:
    """FP-sorted head ranks 1..K only (plot); overlap still uses (K+1)-band gate metric."""
    k = min(topk, ref_probs.shape[-1])
    ref_top_probs, ref_top_idx = torch.topk(ref_probs, k=k, dim=-1)
    cmp_top_probs = torch.gather(cmp_probs, dim=-1, index=ref_top_idx)
    ref_head = ref_top_probs.squeeze(0).cpu().numpy()
    cmp_head = cmp_top_probs.squeeze(0).cpu().numpy()
    ref_tail = float(torch.clamp_min(1.0 - ref_top_probs.sum(dim=-1), 0.0).item())
    cmp_tail = float(torch.clamp_min(1.0 - cmp_top_probs.sum(dim=-1), 0.0).item())
    overlap = float(np.minimum(ref_head, cmp_head).sum() + min(ref_tail, cmp_tail))
    return ref_head, cmp_head, overlap


@torch.inference_mode()
def l35_logits_probs(
    hidden: torch.Tensor,
    projection: dict[str, Any],
    temperature: float,
) -> torch.Tensor:
    device = projection["device"]
    normed = _block_overlap.apply_output_norm(hidden.to(device), projection)
    w = projection["lm_head_weight"]
    b = projection["lm_head_bias"]
    logits = F.linear(normed.to(w.dtype), w, b)
    return torch.softmax(logits.to(torch.float32) / max(temperature, 1e-6), dim=-1)


def compute_l35_curves(device: str = "cuda:0") -> dict[str, Any]:
    fp_path = Path("/data01/datasets/Qwen3-8B")
    prompts = json.loads(PROMPTS.read_text())

    ref_tok, ref_model = load_tokenizer_and_model(
        model_path=str(fp_path),
        dtype=torch.bfloat16,
        device=device,
        trust_remote_code=True,
        transformers_src=str(TRANSFORMERS_SRC),
    )
    projection = projection_to_device(resolve_output_projection(ref_model), torch.device(device))

    ref_band_curves: list[np.ndarray] = []
    cmp_band: dict[str, list[np.ndarray]] = {s[1]: [] for s in COMPARE_SPECS}
    gate_overlaps: dict[str, list[float]] = {s[1]: [] for s in COMPARE_SPECS}

    try:
        ref_l35_by_prompt: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        for prompt in prompts:
            enc = ref_tok(prompt["prompt"], return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            mask = enc.get("attention_mask")
            if mask is not None:
                mask = mask.to(device)
            _, ref_blocks = capture_block_hidden_states(ref_model, input_ids, mask)
            ref_l35 = ref_blocks[LAST_BLOCK_INDEX]
            ref_l35_by_prompt.append((ref_l35, mask.cpu() if mask is not None else None))
            ref_sel = select_hidden_states(ref_l35, mask.cpu() if mask is not None else None, NUM_POSITIONS)
            for pos in range(ref_sel.shape[0]):
                ref_p = l35_logits_probs(ref_sel[pos : pos + 1], projection, TEMPERATURE)
                ref_c, _, _ = band_head_curves(ref_p, ref_p, TOPK)
                ref_band_curves.append(ref_c)

        for model_label, key, model_path in COMPARE_SPECS:
            model = load_compare_model(model_path, device)
            try:
                for prompt, (ref_l35, ref_mask) in zip(prompts, ref_l35_by_prompt):
                    enc = ref_tok(prompt["prompt"], return_tensors="pt", add_special_tokens=False)
                    input_ids = enc["input_ids"].to(device)
                    mask = enc.get("attention_mask")
                    if mask is not None:
                        mask = mask.to(device)
                    _, cmp_blocks = capture_block_hidden_states(model, input_ids, mask)
                    cmp_l35 = cmp_blocks[LAST_BLOCK_INDEX]

                    ref_sel = select_hidden_states(ref_l35, ref_mask, NUM_POSITIONS)
                    cmp_sel = select_hidden_states(cmp_l35, mask.cpu() if mask is not None else None, NUM_POSITIONS)
                    n = min(ref_sel.shape[0], cmp_sel.shape[0])

                    for pos in range(n):
                        ref_h = ref_sel[pos : pos + 1]
                        cmp_h = cmp_sel[pos : pos + 1]
                        metrics = compute_overlap_metrics(ref_h, cmp_h, projection, TEMPERATURE, TOPK)
                        gate_overlaps[key].append(metrics["overlap_mean"])

                        ref_p = l35_logits_probs(ref_h, projection, TEMPERATURE)
                        cmp_p = l35_logits_probs(cmp_h, projection, TEMPERATURE)
                        _, cmp_c, _ = band_head_curves(ref_p, cmp_p, TOPK)
                        cmp_band[key].append(cmp_c)
            finally:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        del ref_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fp_mean = np.mean(np.stack(ref_band_curves), axis=0)
    summary = {
        "metric": "L35 hidden -> norm -> lm_head, band on FP ranks",
        "temperature": TEMPERATURE,
        "topk": TOPK,
        "num_positions": NUM_POSITIONS,
        "n_prompts": len(prompts),
        "plot_ranks": f"1..{TOPK} (head only; tail excluded from curves)",
        "fp_mean_curve": fp_mean.tolist(),
        "methods": [],
    }
    for model_label, key, _ in COMPARE_SPECS:
        curves = np.stack(cmp_band[key])
        summary["methods"].append(
            {
                "label": model_label,
                "key": key,
                "mean_curve": curves.mean(axis=0).tolist(),
                "overlap_mean_gate": float(np.mean(gate_overlaps[key])),
            }
        )
    return summary


def _head_curves(summary: dict[str, Any]) -> tuple[np.ndarray, list[tuple[str, str, np.ndarray, float]]]:
    fp = np.asarray(summary["fp_mean_curve"], dtype=np.float64)[:TOPK]
    items = []
    for m in summary["methods"]:
        curve = np.asarray(m["mean_curve"], dtype=np.float64)[:TOPK]
        items.append((m["key"], m.get("label", m["key"]), curve, m["overlap_mean_gate"]))
    return fp, items


def fig_l35_output_curves(summary: dict[str, Any], out: Path) -> None:
    fp, method_items = _head_curves(summary)
    x = np.arange(1, TOPK + 1)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(x, fp, color=COLORS["fp"], linewidth=2.8, label="FP (reference)", zorder=10)

    display = {
        "w4_mse": "W4-MSE",
        "full_rkl": "Full-net Band-RKL",
        "last_rkl": "Last-layer RKL",
        "mid_huber": "Mid Huber",
        "loq": "LOQ Huber+last",
    }
    linestyles = {"full_rkl": "--", "w4_mse": "-", "last_rkl": "-", "mid_huber": "-", "loq": "-"}
    for key, label, curve, ov in method_items:
        name = display.get(key, label)
        ax.plot(
            x,
            curve,
            color=COLORS[key],
            linewidth=1.9,
            linestyle=linestyles.get(key, "-"),
            label=f"{name} (L35 ov={ov:.3f})",
            alpha=0.92,
        )

    ax.set_xlabel("FP rank (head 1–64)")
    ax.set_ylabel("Probability mass on FP top-K token")
    ax.set_title(
        "L35 head output distribution "
        f"(avg {summary['n_prompts']} prompts × {summary['num_positions']} pos, τ={TEMPERATURE}, K={TOPK})"
    )
    ax.set_xlim(1, TOPK)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_mid_huber_l35_zoom(summary: dict[str, Any], out: Path) -> None:
    """Middle-layer ablation: MSE vs Huber at L35 head ranks 1–20."""
    fp, _ = _head_curves(summary)
    x = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, fp[:20], color=COLORS["fp"], linewidth=2.4, label="FP")
    for key, label in [("w4_mse", "W4-MSE (mid MSE)"), ("mid_huber", "Mid Huber")]:
        item = next(m for m in summary["methods"] if m["key"] == key)
        curve = np.asarray(item["mean_curve"], dtype=np.float64)[:TOPK]
        ax.plot(x, curve[:20], color=COLORS[key], linewidth=1.9, label=f"{label} (ov={item['overlap_mean_gate']:.3f})")
    ax.set_xlabel("FP rank (head, top 20)")
    ax.set_ylabel("Probability mass")
    ax.set_title("Middle-layer objective ablation — L35 output only (head zoom)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-inference", action="store_true")
    args = p.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    summary_path = FIG / "l35_output_curves_summary.json"

    if args.skip_inference and summary_path.exists():
        summary = json.loads(summary_path.read_text())
    elif args.skip_inference:
        raise SystemExit("missing l35_output_curves_summary.json; run without --skip-inference first")
    else:
        summary = compute_l35_curves(args.device)
        summary_path.write_text(json.dumps(summary, indent=2))
        print("wrote", summary_path)

    fig_l35_output_curves(summary, FIG / "report_l35_output_curves.png")
    fig_mid_huber_l35_zoom(summary, FIG / "report_mid_huber_l35_zoom.png")
    print("wrote L35-only distribution figures")


if __name__ == "__main__":
    main()
