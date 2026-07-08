#!/usr/bin/env python3
"""
Reference-Aligned Gradient Coverage (RAGC) — model-adaptive calibration set selection.

Key insight: MMGDC treats all gradient directions equally, so it dilutes model-relevant
domains with geometrically novel but quantization-irrelevant data. RAGC fixes this by:

1. Scoring a reference set (proxy suite) on the target model
2. Computing the reference gradient covariance → eigendecomposition  
3. Reweighting the feature space to amplify model-relevant directions
4. Greedy logdet in the reweighted space

This automatically adapts because different models respond differently to the same reference:
- Small models (0.6B): gradient variance concentrates on LM patterns → selects more LM data
- Large models (9B): gradient variance concentrates on reasoning → selects more reasoning data

The expensive scoring step (model forward+backward per candidate) is REUSED from MMGDC scored
caches. Only the reference suite needs fresh scoring (~224 samples, ~30 seconds per model).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gradient_cover_utils import (
    SampleFeatures,
    compute_reference_stats,
    load_model_bundle,
    load_rows,
    score_rows,
    summarize_feature_set,
    write_jsonl,
    EPS,
)


# ---------------------------------------------------------------------------
# Cache loading
# ---------------------------------------------------------------------------

def load_scored_cache(path: Path) -> list[SampleFeatures]:
    """Load pre-scored candidates from JSONL cache (with full feature_vector)."""
    scored: list[SampleFeatures] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            scored.append(SampleFeatures(
                text=d["text"],
                source=d["source"],
                candidate_id=d["candidate_id"],
                token_count=d["token_count"],
                length_utilization=d["length_utilization"],
                mean_logprob=d["mean_logprob"],
                loss=d["loss"],
                total_strength=d["total_strength"],
                log_strength=d["log_strength"],
                layer_entropy_norm=d["layer_entropy_norm"],
                token_entropy_norm=d["token_entropy_norm"],
                gep=d["gep"],
                quality_score=d["quality_score"],
                layer_strengths=d["layer_strengths"],
                position_profile=d["position_profile"],
                hidden_projection=d["hidden_projection"],
                feature_vector=d["feature_vector"],
            ))
    return scored


# ---------------------------------------------------------------------------
# RAGC core: reference alignment
# ---------------------------------------------------------------------------

def compute_ragc_transform(
    reference_features: np.ndarray,
    alignment_power: float = 1.0,
    regularization: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the reference-alignment transform matrix.

    Steps:
    1. Center reference features → covariance matrix
    2. Eigendecompose
    3. Reweight: w_i = ((λ_i + γ) / (mean(λ) + γ))^(power/2)
       - Directions with high reference variance → amplified (model-relevant)
       - Directions with low reference variance → dampened (noise/irrelevant)
    4. Transform W = eigenvectors * weights (column-wise scaling)

    Returns (W, mu, eigenvalues)
    """
    N, d = reference_features.shape
    mu = reference_features.mean(axis=0)
    centered = reference_features - mu
    cov = centered.T @ centered / max(N - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    eigenvalues = np.maximum(eigenvalues, 0.0)

    gamma = regularization * max(float(eigenvalues.max()), EPS)
    mean_ev = float(eigenvalues.mean()) + gamma
    weights = np.power(
        (eigenvalues + gamma) / max(mean_ev, EPS),
        alignment_power / 2.0,
    )

    # W: (d, d) — each column of eigenvectors scaled by its weight
    W = eigenvectors * weights[np.newaxis, :]
    return W, mu, eigenvalues


def greedy_logdet_select_ragc(
    scored: list[SampleFeatures],
    reference_features: np.ndarray,
    select_size: int,
    prior: float = 1.0,
    alignment_power: float = 1.0,
    center_strength: float = 0.5,
    regularization: float = 0.1,
) -> tuple[list[SampleFeatures], list[dict[str, Any]], dict[str, Any]]:
    """
    Greedy logdet selection in reference-aligned feature space.

    The transform amplifies gradient directions where the reference set has high
    variance on the specific model, automatically adapting to each model's needs.
    """
    W, mu, eigenvalues = compute_ragc_transform(
        reference_features, alignment_power, regularization,
    )

    raw_features = np.array([s.feature_vector for s in scored], dtype=np.float64)
    shifted = raw_features - center_strength * mu[np.newaxis, :]
    transformed = shifted @ W

    dim = transformed.shape[1]
    a_inv = np.eye(dim, dtype=np.float64) / max(prior, EPS)
    selected: list[SampleFeatures] = []
    trace: list[dict[str, Any]] = []
    remaining = list(range(len(scored)))
    seen_texts: set[str] = set()

    while len(selected) < min(select_size, len(scored)):
        best_idx = -1
        best_score = -1.0
        best_gain = 0.0

        for idx in remaining:
            s = scored[idx]
            if s.text in seen_texts:
                continue
            phi = transformed[idx]
            quad = float(phi @ a_inv @ phi)
            gain = float(math.log1p(max(quad, 0.0)))
            novelty = float(1.0 - math.exp(-gain))
            sel_score = float(
                math.sqrt(max(s.quality_score, EPS) * max(novelty, EPS))
            )
            if sel_score > best_score:
                best_idx = idx
                best_score = sel_score
                best_gain = gain

        if best_idx < 0:
            break

        s = scored[best_idx]
        selected.append(s)
        seen_texts.add(s.text)
        trace.append({
            "step": len(selected),
            "candidate_id": s.candidate_id,
            "source": s.source,
            "quality_score": s.quality_score,
            "logdet_gain": best_gain,
            "selection_score": best_score,
            "token_count": s.token_count,
            "text_preview": s.text[:160],
        })

        phi = transformed[best_idx]
        proj = a_inv @ phi
        quad = float(phi @ proj)
        a_inv -= np.outer(proj, proj) / max(1.0 + quad, EPS)
        remaining = [i for i in remaining if i != best_idx]

    # Diagnostics
    diagnostics = {
        "eigenvalue_max": float(eigenvalues.max()),
        "eigenvalue_min": float(eigenvalues.min()),
        "eigenvalue_mean": float(eigenvalues.mean()),
        "condition_number": float(eigenvalues.max() / max(eigenvalues.min(), EPS)),
        "effective_rank_reference": float(
            math.exp(-sum(
                (p * math.log(max(p, EPS)))
                for lam in eigenvalues
                if (p := max(lam, 0.0) / max(eigenvalues.sum(), EPS)) > 0
            ))
        ),
        "alignment_power": alignment_power,
        "center_strength": center_strength,
        "regularization": regularization,
    }
    return selected, trace, diagnostics


# ---------------------------------------------------------------------------
# Hyperparameter sweep (cheap: all CPU, no GPU)
# ---------------------------------------------------------------------------

def sweep_alignment_power(
    scored: list[SampleFeatures],
    reference_features: np.ndarray,
    reference_scored: list[SampleFeatures],
    select_size: int,
    prior: float,
    powers: list[float],
    center_strength: float = 0.5,
    regularization: float = 0.1,
) -> list[dict[str, Any]]:
    """Try multiple alignment powers, return summary for each."""
    ref_stats = compute_reference_stats(reference_scored)
    results = []
    for power in powers:
        selected, trace, diag = greedy_logdet_select_ragc(
            scored, reference_features, select_size,
            prior=prior,
            alignment_power=power,
            center_strength=center_strength,
            regularization=regularization,
        )
        summary = summarize_feature_set(selected, prior=prior, reference_stats=ref_stats)
        source_counts = summary.get("source_counts", {})
        results.append({
            "alignment_power": power,
            "proxy_generalization_score": summary.get("proxy_generalization_score", 0.0),
            "normalized_logdet": summary.get("normalized_logdet", 0.0),
            "proxy_alignment_cosine": summary.get("proxy_alignment_cosine", 0.0),
            "source_entropy": summary.get("source_entropy", 0.0),
            "source_counts": source_counts,
            "top_source": max(source_counts, key=source_counts.get) if source_counts else "?",
            "top_source_pct": max(source_counts.values()) / select_size * 100 if source_counts else 0,
        })
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RAGC: Reference-Aligned Gradient Coverage.")
    p.add_argument("--model", required=True)
    p.add_argument("--reference-suite", nargs="+", required=True,
                    help="Reference dataset specs (name:path).")
    p.add_argument("--candidate-cache", required=True,
                    help="Scored candidate JSONL from MMGDC build run.")
    p.add_argument("--out-file", required=True)
    p.add_argument("--select-size", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--projection-dim", type=int, default=32)
    p.add_argument("--position-bins", type=int, default=16)
    p.add_argument("--seed", type=int, default=20260407)
    p.add_argument("--prior", type=float, default=1.0)
    p.add_argument("--alignment-power", type=float, default=None,
                    help="If not set, auto-sweep [0.5, 1.0, 1.5, 2.0, 3.0] and pick best.")
    p.add_argument("--center-strength", type=float, default=0.5)
    p.add_argument("--regularization", type=float, default=0.1)
    p.add_argument("--layer-weight", type=float, default=1.0)
    p.add_argument("--hidden-weight", type=float, default=1.35)
    p.add_argument("--position-weight", type=float, default=0.7)
    p.add_argument("--scalar-weight", type=float, default=0.35)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    start = time.time()
    dtype = getattr(torch, args.dtype)

    # 1. Load model and score reference suite
    tokenizer, model = load_model_bundle(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    ref_rows = load_rows(args.reference_suite)
    print(f"Scoring {len(ref_rows)} reference samples...", flush=True)
    ref_scored = score_rows(
        model=model,
        tokenizer=tokenizer,
        rows=ref_rows,
        max_length=args.max_length,
        projection_dim=args.projection_dim,
        position_bins=args.position_bins,
        seed=args.seed,
        layer_weight=args.layer_weight,
        hidden_weight=args.hidden_weight,
        position_weight=args.position_weight,
        scalar_weight=args.scalar_weight,
    )
    print(f"Scored {len(ref_scored)} reference samples.", flush=True)

    # Free GPU memory — rest is CPU-only
    del model
    torch.cuda.empty_cache()

    # 2. Load pre-scored candidates
    cand_scored = load_scored_cache(Path(args.candidate_cache))
    print(f"Loaded {len(cand_scored)} candidates from cache.", flush=True)

    ref_features = np.array([s.feature_vector for s in ref_scored], dtype=np.float64)

    # 3. Determine alignment_power (auto-sweep or fixed)
    if args.alignment_power is not None:
        best_power = args.alignment_power
        print(f"Using fixed alignment_power={best_power}", flush=True)
    else:
        powers = [0.5, 1.0, 1.5, 2.0, 3.0]
        print(f"Auto-sweeping alignment_power over {powers}...", flush=True)
        sweep = sweep_alignment_power(
            cand_scored, ref_features, ref_scored,
            select_size=args.select_size,
            prior=args.prior,
            powers=powers,
            center_strength=args.center_strength,
            regularization=args.regularization,
        )
        for r in sweep:
            print(f"  power={r['alignment_power']:.1f}  "
                  f"proxy_gen={r['proxy_generalization_score']:.4f}  "
                  f"logdet={r['normalized_logdet']:.4f}  "
                  f"align_cos={r['proxy_alignment_cosine']:.4f}  "
                  f"src_entropy={r['source_entropy']:.3f}  "
                  f"top={r['top_source']}({r['top_source_pct']:.0f}%)",
                  flush=True)
        best_power = max(sweep, key=lambda r: r["proxy_generalization_score"])["alignment_power"]
        print(f"Auto-selected alignment_power={best_power}", flush=True)

        # Save sweep results
        sweep_path = Path(str(args.out_file) + ".sweep.json")
        sweep_path.parent.mkdir(parents=True, exist_ok=True)
        sweep_path.write_text(json.dumps(sweep, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Final RAGC selection
    selected, trace, diagnostics = greedy_logdet_select_ragc(
        cand_scored, ref_features, args.select_size,
        prior=args.prior,
        alignment_power=best_power,
        center_strength=args.center_strength,
        regularization=args.regularization,
    )
    print(f"Selected {len(selected)} samples via RAGC (power={best_power}).", flush=True)

    # 5. Write output
    out_path = Path(args.out_file)
    write_jsonl(
        out_path,
        ({
            "index": i,
            "text": s.text,
            "source": s.source,
            "candidate_id": s.candidate_id,
            "token_count": s.token_count,
            "quality_score": s.quality_score,
        } for i, s in enumerate(selected)),
    )

    # 6. Save reference scored cache (for reproducibility)
    ref_cache_path = Path(str(out_path) + ".ref_scored.jsonl")
    write_jsonl(ref_cache_path, (s.to_json() for s in ref_scored))

    # 7. Summary
    ref_stats = compute_reference_stats(ref_scored)
    selected_summary = summarize_feature_set(selected, prior=args.prior, reference_stats=ref_stats)
    candidate_summary = summarize_feature_set(cand_scored, prior=args.prior, reference_stats=ref_stats)

    source_counts = selected_summary.get("source_counts", {})
    print("\nSource distribution:", flush=True)
    for src, cnt in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"  {src}: {cnt} ({cnt/len(selected)*100:.1f}%)", flush=True)

    meta = {
        "method": "RAGC",
        "model": args.model,
        "alignment_power": best_power,
        "center_strength": args.center_strength,
        "regularization": args.regularization,
        "num_reference": len(ref_scored),
        "num_candidates": len(cand_scored),
        "select_size": len(selected),
        "diagnostics": diagnostics,
        "candidate_summary": candidate_summary,
        "selected_summary": selected_summary,
        "selection_trace": trace,
        "elapsed_seconds": time.time() - start,
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{json.dumps(selected_summary, indent=2)}", flush=True)
    print(f"\nWrote {out_path}", flush=True)
    print(f"Elapsed: {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
