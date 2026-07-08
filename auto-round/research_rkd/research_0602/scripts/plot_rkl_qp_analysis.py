#!/usr/bin/env python3
"""Visualize FP teacher p vs quantized student q mismatch (Naive-RKL vs W4-MSE)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
PROBE_PROMPTS = RESEARCH_ROOT.parent / "research_0518" / "data" / "probe_prompts.json"
EXP2_ROOT = WORKSPACE_ROOT / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "models"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import enable_transformers_source, load_tokenizer_and_model  # noqa: E402

COL_P = "#0b4f6c"
COL_MSE = "#2E86AB"
COL_RKL = "#C73E1D"
COL_HALL = "#f4a261"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--fp-model", default="/data01/datasets/Qwen3-8B")
    p.add_argument("--mse-model", default=str(EXP2_ROOT / "mse"))
    p.add_argument("--rkl-model", default=str(EXP2_ROOT / "rkl"))
    p.add_argument("--prompts-file", default=str(PROBE_PROMPTS))
    p.add_argument("--out-dir", default=str(RESEARCH_ROOT / "figures"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--temperature", type=float, default=0.65, help="Match 0602 calibration τ.")
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--clip-min", type=float, default=1e-8, help="Naive-RKL p clip (exp2).")
    p.add_argument("--log-cap", type=float, default=4.0, help="CH-RKL cap for reference.")
    p.add_argument("--rel-p-floor", type=float, default=1e-3)
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def load_prompts(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [{"name": str(x["name"]), "prompt": str(x["prompt"])} for x in data]


@torch.inference_mode()
def last_token_probs(model, tokenizer, prompt: str, temperature: float) -> np.ndarray:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    mask = enc.get("attention_mask")
    if mask is not None:
        mask = mask.to(device)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1, :]
    probs = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1).squeeze(0).cpu().numpy()
    return probs


def topk_by_teacher(p: np.ndarray, q: np.ndarray, k: int) -> dict[str, np.ndarray]:
    k = min(k, p.size)
    idx = np.argsort(p)[::-1][:k]
    p_top = p[idx]
    q_top = q[idx]
    ranks = np.arange(1, k + 1)
    p_safe_naive = np.maximum(p_top, 1e-30)
    q_safe = np.maximum(q_top, 1e-30)
    p_clip = np.maximum(p_top, 1e-8)
    log_ratio_naive = np.log(q_safe) - np.log(p_clip)
    p_peak = float(p.max())
    p_rel = np.maximum(p_top, 1e-3 * p_peak)
    log_ratio_capped = np.minimum(np.log(q_safe / np.maximum(p_rel, 1e-30)), 4.0)
    log_ratio_capped = np.maximum(log_ratio_capped, 0.0)
    hall = q_top > p_top
    tail_p = max(0.0, 1.0 - float(p_top.sum()))
    tail_q = max(0.0, 1.0 - float(q_top.sum()))
    return {
        "idx": idx,
        "ranks": ranks,
        "p_top": p_top,
        "q_top": q_top,
        "log_ratio_naive": log_ratio_naive,
        "log_ratio_capped": log_ratio_capped,
        "hallucination": hall,
        "sum_p_top": float(p_top.sum()),
        "sum_q_top": float(q_top.sum()),
        "tail_p": tail_p,
        "tail_q": tail_q,
        "max_log_ratio": float(log_ratio_naive.max()) if log_ratio_naive.size else 0.0,
        "halluc_mass": float((q_top - p_top)[hall].sum()) if hall.any() else 0.0,
        "rkl_contrib": float((q_top * log_ratio_naive).sum()),
    }


def unload(model) -> None:
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def plot_rank_curves(
    p_top: np.ndarray,
    curves: list[tuple[str, np.ndarray, str]],
    title: str,
    out: Path,
) -> None:
    x = np.arange(1, len(p_top) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, p_top, label="FP teacher $p$", color=COL_P, lw=2.2)
    for label, q_top, color in curves:
        ax.plot(x, q_top, label=label, color=color, lw=1.8, alpha=0.9)
    ax.set_xlabel("Rank by FP probability (top-K=64)")
    ax.set_ylabel("Probability mass")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 1.2)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_log_ratio(
    ranks: np.ndarray,
    series: list[tuple[str, np.ndarray, str]],
    clip_min: float,
    log_cap: float,
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, log_r, color in series:
        ax.plot(ranks, log_r, label=label, color=color, lw=1.8)
    ax.axhline(np.log(1.0 / clip_min), color="gray", ls=":", lw=1, label=f"Naive clip floor ($p\\geq${clip_min:g})")
    ax.axhline(log_cap, color=COL_HALL, ls="--", lw=1, label=f"CH-RKL cap ({log_cap:g})")
    ax.set_xlabel("FP rank")
    ax.set_ylabel("$\\log(q/p)$ on top-K (naive clip)")
    ax.set_title("Per-rank log-ratio: where $q\\gg p$, Naive-RKL gradient explodes")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_scatter_pq(points: list[tuple[str, np.ndarray, np.ndarray, str]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    lo, hi = 1e-12, 1.0
    diag = np.logspace(np.log10(lo), 0, 50)
    ax.plot(diag, diag, "k--", alpha=0.35, lw=1, label="$q=p$")
    ax.fill_between(diag, diag, hi, alpha=0.08, color=COL_HALL, label="$q>p$ (hallucination)")
    for label, p_top, q_top, color in points:
        m = (p_top > 0) & (q_top > 0)
        ax.scatter(p_top[m], q_top[m], s=18, alpha=0.55, c=color, label=label, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("FP mass $p_i$ (top-K by teacher rank)")
    ax.set_ylabel("Quantized mass $q_i$")
    ax.set_title("Top-K tokens: student vs teacher mass (all probe prompts)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_tail_budget(stats: dict[str, dict], out: Path) -> None:
    labels = list(stats.keys())
    x = np.arange(len(labels))
    w = 0.35
    head_p = [stats[k]["sum_p_top"] for k in labels]
    head_q = [stats[k]["sum_q_top"] for k in labels]
    tail_p = [stats[k]["tail_p"] for k in labels]
    tail_q = [stats[k]["tail_q"] for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, head_p, w, label="FP head $\\sum_{i\\in K} p_i$", color=COL_P, alpha=0.85)
    ax.bar(x + w / 2, head_q, w, label="Quant head $\\sum_{i\\in K} q_i$", color=COL_RKL, alpha=0.75)
    ax2 = ax.twinx()
    ax2.plot(x, tail_p, "o--", color=COL_P, label="FP tail $1-\\sum_K p$")
    ax2.plot(x, tail_q, "s--", color=COL_RKL, label="Quant tail $1-\\sum_K q$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Top-K mass (not renormalized)")
    ax2.set_ylabel("Tail mass")
    ax.set_title("Unnormalized top-K: head+tail $\\neq 1$ → Naive-RKL is not simplex KL")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_halluc_hist(mse_lr: np.ndarray, rkl_lr: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, min(12, max(mse_lr.max(), rkl_lr.max(), 4) + 0.5), 30)
    ax.hist(mse_lr, bins=bins, alpha=0.55, color=COL_MSE, label="W4-MSE ($q>p$ only)", density=True)
    ax.hist(rkl_lr, bins=bins, alpha=0.55, color=COL_RKL, label="Naive-RKL ($q>p$ only)", density=True)
    ax.axvline(4.0, color=COL_HALL, ls="--", label="CH cap = 4")
    ax.set_xlabel("$\\log(q/p)$ with naive $p$ clip ($10^{-8}$)")
    ax.set_ylabel("Density")
    ax.set_title("Hallucination tokens: RKL pushes more extreme $q/p$ ratios")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_worst_token_panel(p: np.ndarray, q_rkl: np.ndarray, k: int, clip_min: float, out: Path) -> None:
    """Zoom on FP-rank where RKL has the largest naive log(q/p)."""
    idx = np.argsort(p)[::-1][:k]
    p_top = p[idx]
    qr = q_rkl[idx]
    # find worst log ratio index in top-k
    p_clip = np.maximum(p_top, clip_min)
    log_r = np.log(np.maximum(qr, 1e-30) / p_clip)
    j = int(np.argmax(log_r))
    rank = j + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sl = slice(max(0, j - 5), min(k, j + 6))
    xs = np.arange(sl.start + 1, sl.stop + 1)
    axes[0].bar(xs - 0.15, p_top[sl], width=0.3, label="$p$", color=COL_P)
    axes[0].bar(xs + 0.15, qr[sl], width=0.3, label="$q$ (RKL)", color=COL_RKL)
    axes[0].set_yscale("log")
    axes[0].set_title(f"Local ranks {sl.start+1}–{sl.stop}: mass on FP tail rank")
    axes[0].legend()
    axes[0].set_ylabel("probability")
    pi, qi = float(p_top[j]), float(qr[j])
    naive = np.log(max(qi, 1e-30) / max(pi, clip_min))
    capped = min(max(np.log(qi / max(pi, 1e-3 * p.max())), 0), 4.0)
    names = ["true $p_i$", f"clip $p\\geq${clip_min:g}", "Naive $\\log(q/p)$", "CH capped"]
    vals = [pi, max(pi, clip_min), naive, capped]
    colors = [COL_P, "#888", COL_RKL, COL_HALL]
    axes[1].barh(names, vals, color=colors)
    axes[1].set_xscale("symlog", linthresh=1e-10)
    axes[1].set_title(f"Worst hallucination @ FP rank {rank}: $p$={pi:.2e}, $q$={qi:.2e}")
    axes[1].axvline(4.0, color=COL_HALL, ls="--", alpha=0.7)
    fig.suptitle("Why hard clip creates fake huge $\\log(q/p)$", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    enable_transformers_source(args.transformers_src)
    prompts = load_prompts(Path(args.prompts_file))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading FP teacher...")
    tok, fp_model = load_tokenizer_and_model(
        args.fp_model,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
    )
    p_by_prompt: dict[str, np.ndarray] = {}
    for item in prompts:
        p_by_prompt[item["name"]] = last_token_probs(fp_model, tok, item["prompt"], args.temperature)
    unload(fp_model)

    def load_quant(path: str, tag: str) -> dict[str, np.ndarray]:
        print(f"Loading {tag}...")
        _, model = load_tokenizer_and_model(
            path,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
        out: dict[str, np.ndarray] = {}
        for item in prompts:
            out[item["name"]] = last_token_probs(model, tok, item["prompt"], args.temperature)
        unload(model)
        return out

    q_mse = load_quant(args.mse_model, "W4-MSE")
    q_rkl = load_quant(args.rkl_model, "Naive-RKL")

    # aggregate
    mse_hall_lr: list[float] = []
    rkl_hall_lr: list[float] = []
    scatter_mse_p: list[float] = []
    scatter_mse_q: list[float] = []
    scatter_rkl_p: list[float] = []
    scatter_rkl_q: list[float] = []
    tail_stats: dict[str, dict] = {}

    reasoning = next((x for x in prompts if "reason" in x["name"]), prompts[0])
    rname = reasoning["name"]
    p_ref = p_by_prompt[rname]
    mse_top = topk_by_teacher(p_ref, q_mse[rname], args.topk)
    rkl_top = topk_by_teacher(p_ref, q_rkl[rname], args.topk)

    for item in prompts:
        name = item["name"]
        p = p_by_prompt[name]
        for tag, q_dict in (("W4-MSE", q_mse), ("Naive-RKL", q_rkl)):
            m = topk_by_teacher(p, q_dict[name], args.topk)
            key = f"{name}\n{tag}"
            tail_stats[key] = m
            hall = m["hallucination"]
            if hall.any():
                lr = m["log_ratio_naive"][hall]
                if tag == "W4-MSE":
                    mse_hall_lr.extend(lr.tolist())
                    scatter_mse_p.extend(m["p_top"][hall].tolist())
                    scatter_mse_q.extend(m["q_top"][hall].tolist())
                else:
                    rkl_hall_lr.extend(lr.tolist())
                    scatter_rkl_p.extend(m["p_top"][hall].tolist())
                    scatter_rkl_q.extend(m["q_top"][hall].tolist())

    file_tag = "qwen3_8b"
    plot_rank_curves(
        mse_top["p_top"],
        [
            ("W4-MSE $q$", mse_top["q_top"], COL_MSE),
            ("Naive-RKL $q$", rkl_top["q_top"], COL_RKL),
        ],
        f"Next-token distribution (τ={args.temperature}, prompt={rname})",
        out_dir / f"{file_tag}_qp_rank_curves.png",
    )
    plot_log_ratio(
        mse_top["ranks"],
        [
            ("W4-MSE", mse_top["log_ratio_naive"], COL_MSE),
            ("Naive-RKL", rkl_top["log_ratio_naive"], COL_RKL),
        ],
        args.clip_min,
        args.log_cap,
        out_dir / f"{file_tag}_qp_log_ratio_by_rank.png",
    )
    plot_scatter_pq(
        [
            ("W4-MSE", np.array(scatter_mse_p), np.array(scatter_mse_q), COL_MSE),
            ("Naive-RKL", np.array(scatter_rkl_p), np.array(scatter_rkl_q), COL_RKL),
        ],
        out_dir / f"{file_tag}_qp_scatter_hallucination.png",
    )
    # average tail budget across prompts for MSE vs RKL
    avg: dict[str, dict] = {}
    for label in ("W4-MSE", "Naive-RKL"):
        keys = [k for k in tail_stats if k.endswith(label)]
        avg[label] = {
            "sum_p_top": float(np.mean([tail_stats[k]["sum_p_top"] for k in keys])),
            "sum_q_top": float(np.mean([tail_stats[k]["sum_q_top"] for k in keys])),
            "tail_p": float(np.mean([tail_stats[k]["tail_p"] for k in keys])),
            "tail_q": float(np.mean([tail_stats[k]["tail_q"] for k in keys])),
        }
    plot_tail_budget(avg, out_dir / f"{file_tag}_qp_topk_tail_mass.png")
    if mse_hall_lr and rkl_hall_lr:
        plot_halluc_hist(
            np.array(mse_hall_lr), np.array(rkl_hall_lr), out_dir / f"{file_tag}_qp_halluc_logratio_hist.png"
        )
    plot_worst_token_panel(
        p_ref, q_rkl[rname], args.topk, args.clip_min, out_dir / f"{file_tag}_qp_worst_hallucination.png"
    )

    summary = {
        "temperature": args.temperature,
        "topk": args.topk,
        "reasoning_prompt": rname,
        "mse_max_log_ratio": mse_top["max_log_ratio"],
        "rkl_max_log_ratio": rkl_top["max_log_ratio"],
        "mse_rkl_contrib": mse_top["rkl_contrib"],
        "rkl_rkl_contrib": rkl_top["rkl_contrib"],
        "mse_halluc_mass": mse_top["halluc_mass"],
        "rkl_halluc_mass": rkl_top["halluc_mass"],
        "n_halluc_mse": len(mse_hall_lr),
        "n_halluc_rkl": len(rkl_hall_lr),
    }
    (out_dir / f"{file_tag}_qp_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote figures under {out_dir}")


if __name__ == "__main__":
    main()
