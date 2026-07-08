#!/usr/bin/env python3
"""
build_haac_set.py — Score candidate pool with HAAC per-layer gradient
directions and select with adversarial layer coverage optimisation.

Usage:
    python build_haac_set.py \
        --model /path/to/model \
        --candidate-cache ../data/candidates.jsonl \
        --select-size 128 --max-length 512 \
        --projection-dim 8 --position-bins 16 \
        --group-size 128 --bits 4 \
        --spectral-lambda 0.5 \
        --output-dir ../data/model_haac \
        --device cuda:0 --dtype bfloat16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from haac_utils import (
    HAACFeatures,
    build_layer_quant_weights,
    greedy_haac_select,
    greedy_logdet_select,
    load_candidates_from_cache,
    load_model_bundle,
    locate_decoder_layers,
    resolve_hidden_size,
    score_rows,
    summarize_feature_set,
    summarize_per_layer_coverage,
    write_jsonl,
)


def parse_args():
    p = argparse.ArgumentParser(description="HAAC calibration set builder")
    p.add_argument("--model", required=True)
    p.add_argument("--candidate-cache", required=True, help="JSONL with candidate texts")
    p.add_argument("--select-size", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--projection-dim", type=int, default=8)
    p.add_argument("--position-bins", type=int, default=16)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--layer-weight", type=float, default=1.0)
    p.add_argument("--response-weight", type=float, default=1.0)
    p.add_argument("--position-weight", type=float, default=0.5)
    p.add_argument("--scalar-weight", type=float, default=0.3)
    p.add_argument("--spectral-lambda", type=float, default=0.5)
    p.add_argument("--prior", type=float, default=0.01)
    p.add_argument("--source-prefix", type=str, nargs="*", default=[])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--also-pwrgc", action="store_true",
                   help="Also run standard PWRGC-style logdet selection for comparison")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    t0 = time.time()
    print(f"Loading model: {args.model}", flush=True)
    tok, model = load_model_bundle(args.model, dtype, args.device,
                                   args.trust_remote_code, args.transformers_src)

    print(f"Loading candidates from: {args.candidate_cache}", flush=True)
    rows = load_candidates_from_cache(Path(args.candidate_cache), args.source_prefix)
    print(f"  Loaded {len(rows)} candidates", flush=True)

    print("Scoring candidates with HAAC features...", flush=True)
    scored, prior_summary = score_rows(
        model, tok, rows,
        max_length=args.max_length,
        projection_dim=args.projection_dim,
        position_bins=args.position_bins,
        seed=args.seed,
        group_size=args.group_size,
        bits=args.bits,
        layer_weight=args.layer_weight,
        response_weight=args.response_weight,
        position_weight=args.position_weight,
        scalar_weight=args.scalar_weight,
    )
    print(f"  Scored {len(scored)} valid candidates", flush=True)

    # Write scored candidates
    scored_path = out / "scored.jsonl"
    write_jsonl(scored_path, [s.to_json() for s in scored])

    # Compute layer quantisation weights (gamma_l)
    dlayers = locate_decoder_layers(model)
    hs = resolve_hidden_size(model, dlayers)
    layer_gammas, _ = build_layer_quant_weights(dlayers, hs, args.group_size, args.bits)
    print(f"  Layer gammas: min={layer_gammas.min():.4f}, max={layer_gammas.max():.4f}, "
          f"ratio={layer_gammas.max()/max(layer_gammas.min(),1e-12):.1f}", flush=True)

    # --- HAAC selection -------------------------------------------------
    print(f"Running HAAC adversarial selection (K={args.select_size})...", flush=True)
    haac_sel, haac_trace = greedy_haac_select(
        scored, select_size=args.select_size, prior=args.prior,
        layer_gammas=layer_gammas, spectral_lambda=args.spectral_lambda,
    )
    haac_summary = summarize_feature_set(haac_sel, args.prior)
    haac_layer_cov = summarize_per_layer_coverage(haac_sel, args.prior)
    print(f"  HAAC: selected {len(haac_sel)}, "
          f"quality={haac_summary['mean_quality']:.4f}, "
          f"layer_logdet_var={haac_layer_cov.get('logdet_var', 0):.4f}", flush=True)

    write_jsonl(out / "haac_selected.jsonl", [s.to_json() for s in haac_sel])
    # packed version (text-only for quantization)
    write_jsonl(out / "haac_packed.jsonl",
                [{"index": i, "text": s.text} for i, s in enumerate(haac_sel)])

    # --- Optional PWRGC baseline for comparison -------------------------
    if args.also_pwrgc:
        print(f"Running PWRGC-style logdet selection (K={args.select_size})...", flush=True)
        pwrgc_sel, pwrgc_trace = greedy_logdet_select(scored, args.select_size, args.prior)
        pwrgc_summary = summarize_feature_set(pwrgc_sel, args.prior)
        pwrgc_layer_cov = summarize_per_layer_coverage(pwrgc_sel, args.prior)
        print(f"  PWRGC: selected {len(pwrgc_sel)}, "
              f"quality={pwrgc_summary['mean_quality']:.4f}, "
              f"layer_logdet_var={pwrgc_layer_cov.get('logdet_var', 0):.4f}", flush=True)
        write_jsonl(out / "pwrgc_selected.jsonl", [s.to_json() for s in pwrgc_sel])
        write_jsonl(out / "pwrgc_packed.jsonl",
                    [{"index": i, "text": s.text} for i, s in enumerate(pwrgc_sel)])
    else:
        pwrgc_summary = None
        pwrgc_layer_cov = None
        pwrgc_trace = None

    # --- Metadata -------------------------------------------------------
    elapsed = time.time() - t0
    meta = {
        "model": args.model,
        "candidate_cache": args.candidate_cache,
        "num_candidates": len(rows),
        "num_scored": len(scored),
        "select_size": args.select_size,
        "max_length": args.max_length,
        "projection_dim": args.projection_dim,
        "position_bins": args.position_bins,
        "group_size": args.group_size,
        "bits": args.bits,
        "spectral_lambda": args.spectral_lambda,
        "prior": args.prior,
        "seed": args.seed,
        "weights": {
            "layer": args.layer_weight, "response": args.response_weight,
            "position": args.position_weight, "scalar": args.scalar_weight,
        },
        "layer_gammas": layer_gammas.tolist(),
        "haac": {
            "summary": haac_summary,
            "layer_coverage": haac_layer_cov,
            "trace": haac_trace[:10],
        },
        "pwrgc": {
            "summary": pwrgc_summary,
            "layer_coverage": pwrgc_layer_cov,
            "trace": pwrgc_trace[:10] if pwrgc_trace else None,
        } if args.also_pwrgc else None,
        "elapsed_seconds": round(elapsed, 1),
    }
    with (out / "meta.json").open("w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\nDone in {elapsed:.0f}s.  Outputs in {out}/", flush=True)


if __name__ == "__main__":
    main()
