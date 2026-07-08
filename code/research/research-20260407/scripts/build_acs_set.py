#!/usr/bin/env python3
"""
Adaptive Calibration Selection (ACS): model-adaptive domain-weighted greedy selection.

Key insight: per-domain mean gradient strength on the specific model predicts which
domain produces the best calibration set (correct for 3/4 tested models). ACS:

1. Computes domain weights from gradient strength (model-specific, from scored cache)
2. Multiplies each candidate's quality by its domain weight
3. Uses quality-biased greedy logdet: Q^α * novelty^(1-α) with α > 0.5
4. Prior τ controls quality-diversity balance (higher = more quality-driven)

This is GPU-FREE: reuses scored caches from MMGDC build. Runs in ~5 seconds per model.
Multiple settings can be swept instantly to find the best domain distribution.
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


def compute_domain_weights(scored: list[SampleFeatures]) -> dict[str, float]:
    """Domain weight = mean gradient strength, normalized by overall mean."""
    domain_strengths: dict[str, list[float]] = defaultdict(list)
    for s in scored:
        domain_strengths[normalize_source(s.source)].append(s.total_strength)
    means = {d: float(np.mean(v)) for d, v in domain_strengths.items()}
    overall = float(np.mean(list(means.values())))
    return {d: v / max(overall, EPS) for d, v in means.items()}


def greedy_logdet_acs(
    scored: list[SampleFeatures],
    select_size: int,
    domain_weights: dict[str, float],
    prior: float = 2.0,
    quality_exponent: float = 0.65,
    strength_power: float = 1.0,
) -> tuple[list[SampleFeatures], list[dict[str, Any]]]:
    """Quality-biased greedy logdet with domain-weighted quality."""
    dim = len(scored[0].feature_vector)
    a_inv = np.eye(dim, dtype=np.float64) / max(prior, EPS)
    selected: list[SampleFeatures] = []
    trace: list[dict[str, Any]] = []
    remaining = list(range(len(scored)))
    seen: set[str] = set()

    alpha = quality_exponent
    beta = 1.0 - alpha

    while len(selected) < min(select_size, len(scored)):
        best_idx = -1
        best_score = -1.0
        best_gain = 0.0

        for idx in remaining:
            s = scored[idx]
            if s.text in seen:
                continue
            phi = np.asarray(s.feature_vector, dtype=np.float64)
            quad = float(phi @ a_inv @ phi)
            gain = float(math.log1p(max(quad, 0.0)))
            novelty = float(1.0 - math.exp(-gain))

            dw = domain_weights.get(normalize_source(s.source), 1.0) ** strength_power
            q = s.quality_score * dw

            sel_score = float(max(q, EPS) ** alpha * max(novelty, EPS) ** beta)
            if sel_score > best_score:
                best_idx = idx
                best_score = sel_score
                best_gain = gain

        if best_idx < 0:
            break

        s = scored[best_idx]
        selected.append(s)
        seen.add(s.text)
        trace.append({
            "step": len(selected),
            "source": normalize_source(s.source),
            "quality_score": s.quality_score,
            "logdet_gain": best_gain,
            "selection_score": best_score,
        })

        phi = np.asarray(s.feature_vector, dtype=np.float64)
        proj = a_inv @ phi
        quad = float(phi @ proj)
        a_inv -= np.outer(proj, proj) / max(1.0 + quad, EPS)
        remaining = [i for i in remaining if i != best_idx]

    return selected, trace


def source_distribution(selected: list[SampleFeatures]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for s in selected:
        counts[normalize_source(s.source)] += 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))


def sweep_settings(
    scored: list[SampleFeatures],
    domain_weights: dict[str, float],
    select_size: int,
    priors: list[float],
    quality_exponents: list[float],
    strength_powers: list[float],
) -> list[dict[str, Any]]:
    results = []
    for prior in priors:
        for qe in quality_exponents:
            for sp in strength_powers:
                selected, _ = greedy_logdet_acs(
                    scored, select_size, domain_weights,
                    prior=prior, quality_exponent=qe, strength_power=sp,
                )
                dist = source_distribution(selected)
                top_src = max(dist, key=dist.get) if dist else "?"
                top_pct = dist[top_src] / select_size * 100 if dist else 0
                summary = summarize_feature_set(selected, prior=1.0)
                results.append({
                    "prior": prior,
                    "quality_exponent": qe,
                    "strength_power": sp,
                    "top_source": top_src,
                    "top_pct": f"{top_pct:.0f}%",
                    "source_dist": dist,
                    "logdet": summary["normalized_logdet"],
                    "mean_quality": summary["mean_quality"],
                    "src_entropy": summary["source_entropy"],
                })
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACS: Adaptive Calibration Selection (GPU-free).")
    p.add_argument("--candidate-cache", required=True)
    p.add_argument("--out-file", required=True)
    p.add_argument("--select-size", type=int, default=128)
    p.add_argument("--prior", type=float, default=2.0)
    p.add_argument("--quality-exponent", type=float, default=0.65)
    p.add_argument("--strength-power", type=float, default=1.0)
    p.add_argument("--sweep", action="store_true",
                    help="Sweep parameters and print results instead of selecting.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    scored = load_scored_cache(Path(args.candidate_cache))
    domain_weights = compute_domain_weights(scored)

    print("Domain weights (gradient strength):", flush=True)
    for d, w in sorted(domain_weights.items(), key=lambda x: -x[1]):
        print(f"  {d}: {w:.3f}", flush=True)

    if args.sweep:
        results = sweep_settings(
            scored, domain_weights, args.select_size,
            priors=[0.5, 1.0, 2.0, 5.0, 10.0],
            quality_exponents=[0.5, 0.6, 0.7, 0.8],
            strength_powers=[0.5, 1.0, 1.5],
        )
        print(f"\n{'prior':>6s} {'q_exp':>5s} {'s_pow':>5s} {'top':>12s} {'pct':>5s} "
              f"{'logdet':>8s} {'mean_Q':>8s} {'src_ent':>8s}")
        for r in results:
            print(f"{r['prior']:>6.1f} {r['quality_exponent']:>5.2f} "
                  f"{r['strength_power']:>5.1f} {r['top_source']:>12s} "
                  f"{r['top_pct']:>5s} {r['logdet']:>8.4f} "
                  f"{r['mean_quality']:>8.5f} {r['src_entropy']:>8.3f}")
        return

    # Final selection
    selected, trace = greedy_logdet_acs(
        scored, args.select_size, domain_weights,
        prior=args.prior,
        quality_exponent=args.quality_exponent,
        strength_power=args.strength_power,
    )
    print(f"\nSelected {len(selected)} samples.", flush=True)
    dist = source_distribution(selected)
    print("Source distribution:", flush=True)
    for src, cnt in dist.items():
        print(f"  {src}: {cnt} ({cnt / len(selected) * 100:.1f}%)", flush=True)

    out_path = Path(args.out_file)
    write_jsonl(out_path, ({
        "index": i, "text": s.text, "source": normalize_source(s.source),
        "candidate_id": s.candidate_id, "token_count": s.token_count,
        "quality_score": s.quality_score,
    } for i, s in enumerate(selected)))

    meta = {
        "method": "ACS",
        "prior": args.prior,
        "quality_exponent": args.quality_exponent,
        "strength_power": args.strength_power,
        "domain_weights": domain_weights,
        "source_distribution": dist,
        "select_size": len(selected),
        "trace": trace[:10],
    }
    Path(str(out_path) + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
