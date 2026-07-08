#!/usr/bin/env python3
"""
Quantitative analysis of weight-gradient observations.

After running compute_weight_gradients.py and plot_weight_grad_heatmaps.py,
this script:

  A) Computes candidate metrics for calibration-set quality scoring
  B) Correlates metrics with known quantization accuracy (if available)
  C) Derives the Weighted Gradient Information (WGI) metric
  D) Outputs analysis report as JSON + Markdown

Candidate metrics explored:
  M1  Mean Layer Entropy (MLE) — uniformity of gradient share across layers
  M2  Gradient Sensitivity Variance (GSV) — cross-sample CV profile
  M3  Effective Gradient Rank (EGR) — SVD-based rank of sample×layer matrix
  M4  Gradient-Weight Alignment (GWA) — cos(∇W, W) per layer
  M5  Weighted Gradient Information (WGI) — composite: MLE × √(EGR/L) × (1 - MPC)

Usage:
    python analyze_metrics.py --data-root ../data --out-dir ../results
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

EPS = 1e-12


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def normalized_entropy(values: np.ndarray) -> float:
    if values.size <= 1:
        return 0.0
    pos = np.clip(values.astype(np.float64), 0.0, None)
    total = pos.sum()
    if total < EPS:
        return 0.0
    p = np.clip(pos / total, EPS, None)
    ent = float(-(p * np.log(p)).sum())
    return ent / math.log(len(values))


# ── M1: Mean Layer Entropy ──────────────────────────────────────────
def metric_mle(share_mat: np.ndarray) -> dict:
    """Per-sample entropy of gradient share → mean & std."""
    entropies = np.array([normalized_entropy(share_mat[i]) for i in range(share_mat.shape[0])])
    return {
        "mle_mean": float(entropies.mean()),
        "mle_std": float(entropies.std()),
        "mle_min": float(entropies.min()),
        "mle_max": float(entropies.max()),
        "mle_per_sample": entropies.tolist(),
    }


# ── M2: Gradient Sensitivity Variance ──────────────────────────────
def metric_gsv(frob_mat: np.ndarray) -> dict:
    """CV of Frobenius norms across samples per layer; then aggregate."""
    mean_per_layer = frob_mat.mean(axis=0)
    std_per_layer = frob_mat.std(axis=0)
    cv = std_per_layer / np.clip(mean_per_layer, EPS, None)
    return {
        "gsv_mean_cv": float(cv.mean()),
        "gsv_max_cv": float(cv.max()),
        "gsv_cv_per_layer": cv.tolist(),
        "gsv_high_var_layers": [int(i) for i in np.where(cv > cv.mean() + cv.std())[0]],
    }


# ── M3: Effective Gradient Rank ─────────────────────────────────────
def metric_egr(frob_mat: np.ndarray) -> dict:
    """SVD-based effective rank of the sample×layer gradient matrix."""
    # Normalize rows
    norms = np.linalg.norm(frob_mat, axis=1, keepdims=True)
    normed = frob_mat / np.clip(norms, EPS, None)

    # SVD
    try:
        sv = np.linalg.svd(normed, compute_uv=False)
    except np.linalg.LinAlgError:
        return {"egr": float("nan"), "egr_ratio": float("nan")}

    # Effective rank via entropy of normalized singular values
    sv_pos = np.clip(sv, EPS, None)
    p = sv_pos / sv_pos.sum()
    ent = float(-(p * np.log(p)).sum())
    eff_rank = math.exp(ent)
    max_rank = min(frob_mat.shape)

    return {
        "egr": float(eff_rank),
        "egr_ratio": float(eff_rank / max_rank) if max_rank > 0 else 0.0,
        "top5_sv": sv[:5].tolist(),
        "sv_entropy": float(ent),
    }


# ── M4: Mean Pairwise Cosine (gradient share vectors) ──────────────
def metric_mpc(share_mat: np.ndarray) -> dict:
    """Average pairwise cosine similarity of gradient-share vectors.
    Lower MPC → more diverse samples."""
    norms = np.linalg.norm(share_mat, axis=1, keepdims=True)
    normed = share_mat / np.clip(norms, EPS, None)
    cos_mat = normed @ normed.T
    upper = cos_mat[np.triu_indices_from(cos_mat, k=1)]
    return {
        "mpc_mean": float(upper.mean()) if upper.size else 1.0,
        "mpc_std": float(upper.std()) if upper.size else 0.0,
        "mpc_min": float(upper.min()) if upper.size else 1.0,
    }


# ── M5: Weighted Gradient Information (WGI) ────────────────────────
def metric_wgi(mle: dict, egr: dict, mpc: dict, n_layers: int) -> dict:
    """
    WGI = MLE × √(EGR / L) × (1 - MPC)

    Rationale:
      - MLE high → gradient is distributed across layers (good coverage)
      - EGR high → samples span diverse gradient patterns (good diversity)
      - MPC low → samples are not redundant (good complementarity)
    """
    mle_val = mle["mle_mean"]
    egr_val = egr.get("egr", 0.0)
    mpc_val = mpc["mpc_mean"]
    if not (np.isfinite(mle_val) and np.isfinite(egr_val) and np.isfinite(mpc_val)):
        return {"wgi": float("nan")}
    wgi = mle_val * math.sqrt(max(egr_val / max(n_layers, 1), 0.0)) * (1.0 - mpc_val)
    return {
        "wgi": float(wgi),
        "wgi_components": {
            "mle": mle_val,
            "egr_ratio": egr_val / max(n_layers, 1),
            "diversity": 1.0 - mpc_val,
        },
    }


# ── Per-sample quality score (for generation guidance) ──────────────
def per_sample_scores(share_mat: np.ndarray, frob_mat: np.ndarray) -> dict:
    """
    For each sample, compute a marginal contribution score
    that estimates how adding this sample improves WGI.

    Uses a leave-one-out approximation:
      score_i ≈ (1 - max_cos_to_others) × layer_entropy_i × log(total_strength_i)
    """
    n = share_mat.shape[0]
    norms = np.linalg.norm(share_mat, axis=1, keepdims=True)
    normed = share_mat / np.clip(norms, EPS, None)

    # Max cosine to any other sample
    cos_mat = normed @ normed.T
    np.fill_diagonal(cos_mat, -1.0)
    max_cos = cos_mat.max(axis=1)

    # Per-sample layer entropy
    entropies = np.array([normalized_entropy(share_mat[i]) for i in range(n)])

    # Total gradient strength
    total_strength = frob_mat.sum(axis=1)
    log_strength = np.log1p(total_strength)

    # Combined score
    scores = entropies * (1.0 - np.clip(max_cos, 0, 1)) * log_strength
    # Normalize to [0, 1]
    smax = scores.max()
    if smax > EPS:
        scores /= smax

    return {
        "per_sample_score": scores.tolist(),
        "per_sample_entropy": entropies.tolist(),
        "per_sample_max_cos": max_cos.tolist(),
        "per_sample_log_strength": log_strength.tolist(),
    }


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    all_results: dict[str, dict] = {}

    for model_dir in model_dirs:
        model_name = model_dir.name
        ds_dirs = sorted([d for d in model_dir.iterdir() if d.is_dir()])
        model_results: dict[str, dict] = {}

        for ds_dir in ds_dirs:
            npz_path = ds_dir / "weight_gradients.npz"
            if not npz_path.exists():
                continue
            ds_name = ds_dir.name
            data = load_npz(npz_path)

            frob_mat = data["frob_matrix"]      # (S, L)
            share_mat = data["share_matrix"]     # (S, L)
            n_layers = frob_mat.shape[1]

            mle = metric_mle(share_mat)
            gsv = metric_gsv(frob_mat)
            egr = metric_egr(frob_mat)
            mpc = metric_mpc(share_mat)
            wgi = metric_wgi(mle, egr, mpc, n_layers)
            pss = per_sample_scores(share_mat, frob_mat)

            result = {
                "model": model_name,
                "dataset": ds_name,
                "num_samples": int(frob_mat.shape[0]),
                "num_layers": n_layers,
                "mean_loss": float(data["sample_losses"].mean()),
                **mle, **gsv, **egr, **mpc, **wgi, **pss,
            }
            # Remove large lists for summary
            result_summary = {k: v for k, v in result.items()
                            if not isinstance(v, list) or len(v) <= 10}
            model_results[ds_name] = result

            # Save full per-dataset result
            with (ds_dir / "metrics.json").open("w") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            print(f"  {model_name}/{ds_name}: WGI={wgi['wgi']:.4f}, "
                  f"MLE={mle['mle_mean']:.4f}, EGR={egr.get('egr', 0):.2f}, "
                  f"MPC={mpc['mpc_mean']:.4f}")

        all_results[model_name] = model_results

    # ── Write comparative summary ───────────────────────────────────
    summary_rows = []
    for model_name, datasets in sorted(all_results.items()):
        for ds_name, res in sorted(datasets.items()):
            summary_rows.append({
                "model": model_name,
                "dataset": ds_name,
                "wgi": res.get("wgi", float("nan")),
                "mle": res.get("mle_mean", float("nan")),
                "egr": res.get("egr", float("nan")),
                "egr_ratio": res.get("egr_ratio", float("nan")),
                "mpc": res.get("mpc_mean", float("nan")),
                "gsv": res.get("gsv_mean_cv", float("nan")),
                "mean_loss": res.get("mean_loss", float("nan")),
            })

    with (out_dir / "comparison.json").open("w") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    # Markdown table
    md_lines = [
        "# Weight-Gradient Metric Comparison",
        "",
        "| Model | Dataset | WGI | MLE | EGR | EGR/L | MPC | GSV | Loss |",
        "|-------|---------|-----|-----|-----|-------|-----|-----|------|",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['model']} | {row['dataset']} "
            f"| {row['wgi']:.4f} | {row['mle']:.4f} "
            f"| {row['egr']:.2f} | {row['egr_ratio']:.4f} "
            f"| {row['mpc']:.4f} | {row['gsv']:.4f} "
            f"| {row['mean_loss']:.4f} |"
        )

    with (out_dir / "comparison.md").open("w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n[COMPLETE] Results saved to {out_dir}")


if __name__ == "__main__":
    main()
