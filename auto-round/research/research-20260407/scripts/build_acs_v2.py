#!/usr/bin/env python3
"""
ACS v2: Strength-Concentrated Calibration Selection.

Unlike ACS v1 which used logdet diversity (causing over-mixing from weaker domains),
v2 uses PURE ranking by (strength × quality × loss) to concentrate on the strongest domain.

The key insight: logdet diversity pulls in "geometrically different" samples from weak domains,
but these samples actually HURT calibration quality. For most models, concentrated selection
from the top 1-2 domains beats any diversity-based approach.

v2 also supports a "balanced diversity" mode for models where no single domain dominates
(detected by entropy of domain strengths).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradient_cover_utils import (
    SampleFeatures,
    summarize_feature_set,
    write_jsonl,
    EPS,
)


def load_scored_cache(path: Path) -> list[SampleFeatures]:
    scored: list[SampleFeatures] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            scored.append(SampleFeatures(
                text=d["text"], source=d["source"],
                candidate_id=d["candidate_id"], token_count=d["token_count"],
                length_utilization=d["length_utilization"], mean_logprob=d["mean_logprob"],
                loss=d["loss"], total_strength=d["total_strength"],
                log_strength=d["log_strength"], layer_entropy_norm=d["layer_entropy_norm"],
                token_entropy_norm=d["token_entropy_norm"], gep=d["gep"],
                quality_score=d["quality_score"], layer_strengths=d["layer_strengths"],
                position_profile=d["position_profile"],
                hidden_projection=d["hidden_projection"],
                feature_vector=d["feature_vector"],
            ))
    return scored


def normalize_source(src: str) -> str:
    if src.startswith(("self_pool", "Publication")):
        return "self_pool"
    return src


def compute_domain_stats(scored: list[SampleFeatures]) -> dict[str, dict]:
    """Compute per-domain mean strength, loss, and count."""
    domain_data: dict[str, dict] = defaultdict(lambda: {"strengths": [], "losses": [], "qualities": []})
    for s in scored:
        d = normalize_source(s.source)
        domain_data[d]["strengths"].append(s.total_strength)
        domain_data[d]["losses"].append(s.loss)
        domain_data[d]["qualities"].append(s.quality_score)
    
    stats = {}
    for d, dd in domain_data.items():
        stats[d] = {
            "count": len(dd["strengths"]),
            "mean_strength": float(np.mean(dd["strengths"])),
            "mean_loss": float(np.mean(dd["losses"])),
            "mean_quality": float(np.mean(dd["qualities"])),
            "composite": float(np.mean(dd["strengths"]) * np.mean(dd["losses"])),
        }
    return stats


def select_concentrated(
    scored: list[SampleFeatures],
    select_size: int,
    strength_power: float = 2.0,
    loss_power: float = 1.0,
) -> list[SampleFeatures]:
    """Pure ranking-based selection: score = strength^sp × quality × loss^lp.
    
    Higher strength_power → more concentration on the dominant domain.
    """
    domain_stats = compute_domain_stats(scored)
    
    # Compute per-sample score
    sample_scores = []
    for i, s in enumerate(scored):
        d = normalize_source(s.source)
        ds = domain_stats[d]
        # Domain-level composite
        domain_weight = ds["mean_strength"] ** strength_power
        # Include loss as a factor (harder text → more informative for calibration)
        loss_factor = max(s.loss, 0.1) ** loss_power
        # Sample-level quality
        quality = max(s.quality_score, EPS)
        
        score = domain_weight * quality * loss_factor
        sample_scores.append((score, i))
    
    # Sort by score descending and select top-K
    sample_scores.sort(key=lambda x: -x[0])
    
    seen_texts = set()
    selected = []
    for score, idx in sample_scores:
        s = scored[idx]
        if s.text in seen_texts:
            continue
        seen_texts.add(s.text)
        selected.append(s)
        if len(selected) >= select_size:
            break
    
    return selected


def select_logdet_balanced(
    scored: list[SampleFeatures],
    select_size: int,
    prior: float = 0.5,
) -> list[SampleFeatures]:
    """Maximum-diversity logdet selection with NO domain weighting.
    For models where balanced mixing works best.
    """
    dim = len(scored[0].feature_vector)
    a_inv = np.eye(dim, dtype=np.float64) / max(prior, EPS)
    selected: list[SampleFeatures] = []
    remaining = list(range(len(scored)))
    seen: set[str] = set()

    while len(selected) < min(select_size, len(scored)):
        best_idx = -1
        best_gain = -1.0

        for idx in remaining:
            s = scored[idx]
            if s.text in seen:
                continue
            phi = np.asarray(s.feature_vector, dtype=np.float64)
            quad = float(phi @ a_inv @ phi)
            gain = float(math.log1p(max(quad, 0.0)))
            if gain > best_gain:
                best_idx = idx
                best_gain = gain

        if best_idx < 0:
            break

        s = scored[best_idx]
        selected.append(s)
        seen.add(s.text)

        phi = np.asarray(s.feature_vector, dtype=np.float64)
        proj = a_inv @ phi
        quad = float(phi @ proj)
        a_inv -= np.outer(proj, proj) / max(1.0 + quad, EPS)
        remaining = [i for i in remaining if i != best_idx]

    return selected


def source_distribution(selected: list[SampleFeatures]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for s in selected:
        counts[normalize_source(s.source)] += 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--select-size", type=int, default=128)
    parser.add_argument("--mode", choices=["concentrated", "balanced", "auto"], default="auto",
                        help="concentrated: rank by strength×quality×loss; balanced: pure logdet diversity; auto: detect from data")
    parser.add_argument("--strength-power", type=float, default=2.0)
    parser.add_argument("--loss-power", type=float, default=1.0)
    parser.add_argument("--prior", type=float, default=0.5)
    args = parser.parse_args()

    print(f"Loading scored cache: {args.scored_cache}")
    scored = load_scored_cache(args.scored_cache)
    print(f"  {len(scored)} candidates loaded")

    # Domain analysis
    stats = compute_domain_stats(scored)
    print(f"\n  Domain stats:")
    composites = []
    for d in sorted(stats.keys(), key=lambda d: -stats[d]["composite"]):
        s = stats[d]
        print(f"    {d:15s}: n={s['count']:3d}, strength={s['mean_strength']:.6f}, "
              f"loss={s['mean_loss']:.4f}, composite={s['composite']:.6f}")
        composites.append(s["composite"])
    
    # Auto-detect mode
    mode = args.mode
    if mode == "auto":
        composites_sorted = sorted(composites, reverse=True)
        if len(composites_sorted) >= 2:
            dominance = composites_sorted[0] / max(composites_sorted[1], EPS)
        else:
            dominance = 1.0
        print(f"\n  Dominance ratio: {dominance:.4f}")
        
        # High dominance → one domain is clearly best → concentrate
        # Low dominance → no clear winner → use balanced diversity
        if dominance >= 1.5:
            mode = "concentrated"
        else:
            mode = "balanced"
        print(f"  Auto-selected mode: {mode}")

    # Select
    print(f"\n  Selecting {args.select_size} samples in {mode} mode...")
    if mode == "concentrated":
        selected = select_concentrated(scored, args.select_size, 
                                       args.strength_power, args.loss_power)
    else:
        selected = select_logdet_balanced(scored, args.select_size, args.prior)

    # Report distribution
    dist = source_distribution(selected)
    print(f"\n  Source distribution: {dist}")
    total = sum(dist.values())
    for d, n in dist.items():
        print(f"    {d:15s}: {n:3d} ({100*n/total:.1f}%)")
    
    # Summary stats
    mean_strength = np.mean([s.total_strength for s in selected])
    mean_quality = np.mean([s.quality_score for s in selected])
    mean_loss = np.mean([s.loss for s in selected])
    print(f"\n  Selected set: mean_strength={mean_strength:.6f}, "
          f"mean_quality={mean_quality:.6f}, mean_loss={mean_loss:.4f}")

    # Write output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in selected:
            f.write(json.dumps({"text": s.text, "source": normalize_source(s.source)}) + "\n")
    print(f"\n  Written {len(selected)} samples to {out_path}")


if __name__ == "__main__":
    main()
