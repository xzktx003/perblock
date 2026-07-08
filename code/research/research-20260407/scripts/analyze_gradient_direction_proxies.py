#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from gradient_cover_utils import (
    compute_reference_stats,
    load_model_bundle,
    load_rows,
    score_rows,
    summarize_feature_set,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute gradient-direction proxy metrics for calibration datasets.")
    parser.add_argument("--model", required=True, help="Model path.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Datasets to score in name:path format.",
    )
    parser.add_argument(
        "--proxy-suite",
        required=True,
        help="Holdout proxy suite in name:path format. Typically proxy:proxy_suite.jsonl.",
    )
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--projection-dim", type=int, default=32)
    parser.add_argument("--position-bins", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--prior", type=float, default=1.0)
    parser.add_argument("--layer-weight", type=float, default=1.0)
    parser.add_argument("--hidden-weight", type=float, default=1.35)
    parser.add_argument("--position-weight", type=float, default=0.7)
    parser.add_argument("--scalar-weight", type=float, default=0.35)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()
    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_model_bundle(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    proxy_rows = load_rows([args.proxy_suite])
    proxy_scored = score_rows(
        model=model,
        tokenizer=tokenizer,
        rows=proxy_rows,
        max_length=args.max_length,
        projection_dim=args.projection_dim,
        position_bins=args.position_bins,
        seed=args.seed,
        layer_weight=args.layer_weight,
        hidden_weight=args.hidden_weight,
        position_weight=args.position_weight,
        scalar_weight=args.scalar_weight,
    )
    reference_stats = compute_reference_stats(proxy_scored)

    results: dict[str, object] = {
        "model": args.model,
        "proxy_suite": args.proxy_suite,
        "proxy_suite_summary": summarize_feature_set(proxy_scored, prior=args.prior),
        "datasets": {},
        "elapsed_seconds": None,
    }

    for spec in args.datasets:
        dataset_rows = load_rows([spec])
        dataset_scored = score_rows(
            model=model,
            tokenizer=tokenizer,
            rows=dataset_rows,
            max_length=args.max_length,
            projection_dim=args.projection_dim,
            position_bins=args.position_bins,
            seed=args.seed,
            layer_weight=args.layer_weight,
            hidden_weight=args.hidden_weight,
            position_weight=args.position_weight,
            scalar_weight=args.scalar_weight,
        )
        name = spec.split(":", 1)[0]
        results["datasets"][name] = summarize_feature_set(
            dataset_scored,
            prior=args.prior,
            reference_stats=reference_stats,
        )
        print(
            f"{name}: proxy={results['datasets'][name]['proxy_generalization_score']:.6f} "
            f"logdet={results['datasets'][name]['normalized_logdet']:.6f} "
            f"align={results['datasets'][name]['proxy_alignment_cosine']:.6f}",
            flush=True,
        )

    results["elapsed_seconds"] = time.time() - start_time
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved proxy metrics to {out_path}", flush=True)


if __name__ == "__main__":
    main()