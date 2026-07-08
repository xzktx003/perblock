#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from pwrgc_utils import (
    apply_logprob_regularization,
    greedy_logdet_select,
    load_candidates_from_cache,
    load_model_bundle,
    score_rows,
    summarize_feature_set,
    summarize_layer_priors,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a purely self-generated calibration set via Parameter-Weighted Response Gradient Coverage."
    )
    parser.add_argument("--model", required=True, help="Model path.")
    parser.add_argument("--candidate-cache", required=True, help="Existing scored JSONL cache containing self_pool rows.")
    parser.add_argument("--out-file", required=True, help="Output JSONL for the selected calibration set.")
    parser.add_argument("--score-cache", default=None, help="Optional JSONL path for the re-scored self pool.")
    parser.add_argument(
        "--allowed-source-prefixes",
        default="self_pool",
        help="Comma-separated source prefixes to keep from the candidate cache.",
    )
    parser.add_argument("--select-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--projection-dim", type=int, default=4)
    parser.add_argument("--position-bins", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument(
        "--min-token-count",
        type=int,
        default=0,
        help="Optional hard feasibility threshold on the re-tokenized sample length.",
    )
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--prior", type=float, default=1.0, help="Diagonal prior for greedy logdet selection.")
    parser.add_argument("--layer-weight", type=float, default=1.0)
    parser.add_argument("--response-weight", type=float, default=1.35)
    parser.add_argument("--position-weight", type=float, default=0.75)
    parser.add_argument("--scalar-weight", type=float, default=0.35)
    parser.add_argument("--logprob-beta", type=float, default=0.0)
    parser.add_argument("--logprob-center", choices=["median", "mean"], default="median")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()
    dtype = getattr(torch, args.dtype)

    allowed_prefixes = [item.strip() for item in args.allowed_source_prefixes.split(",") if item.strip()]
    rows = load_candidates_from_cache(Path(args.candidate_cache), allowed_prefixes)
    print(
        f"Loaded {len(rows)} self-generated candidates from {Path(args.candidate_cache).name} "
        f"using prefixes={allowed_prefixes}.",
        flush=True,
    )

    tokenizer, model = load_model_bundle(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    scored, layer_prior_summary = score_rows(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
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
    if args.min_token_count > 0:
        before = len(scored)
        scored = [sample for sample in scored if sample.token_count >= args.min_token_count]
        print(
            f"Applied min-token-count>={args.min_token_count}: kept {len(scored)}/{before} candidates.",
            flush=True,
        )
    density_summary = None
    if args.logprob_beta != 0.0:
        scored, density_summary = apply_logprob_regularization(
            scored=scored,
            beta=args.logprob_beta,
            center_mode=args.logprob_center,
        )
        print(
            "Applied logprob regularization: "
            f"beta={density_summary['beta']}, center={density_summary['center']:.4f}, "
            f"weight_mean={density_summary['weight_mean']:.4f}",
            flush=True,
        )
    print(f"Re-scored {len(scored)} candidates.", flush=True)

    selected, selection_trace = greedy_logdet_select(
        scored=scored,
        select_size=args.select_size,
        prior=args.prior,
    )
    print(f"Selected {len(selected)} candidates via PWRGC.", flush=True)

    out_path = Path(args.out_file)
    write_jsonl(
        out_path,
        (
            {
                "index": index,
                "text": sample.text,
                "source": sample.source,
                "candidate_id": sample.candidate_id,
                "token_count": sample.token_count,
                "length_utilization": sample.length_utilization,
                "mean_logprob": sample.mean_logprob,
                "loss": sample.loss,
                "total_strength": sample.total_strength,
                "log_strength": sample.log_strength,
                "layer_entropy_norm": sample.layer_entropy_norm,
                "token_entropy_norm": sample.token_entropy_norm,
                "quality_score": sample.quality_score,
            }
            for index, sample in enumerate(selected)
        ),
    )

    if args.score_cache:
        score_path = Path(args.score_cache)
    else:
        score_path = Path(str(out_path) + ".scored.jsonl")
    write_jsonl(score_path, (sample.to_json() for sample in scored))

    summary = {
        "method": "PWRGC",
        "model": args.model,
        "candidate_cache": args.candidate_cache,
        "allowed_source_prefixes": allowed_prefixes,
        "num_candidates": len(scored),
        "select_size": len(selected),
        "selection_prior": args.prior,
        "quantization_prior": {
            "group_size": args.group_size,
            "bits": args.bits,
            "min_token_count": args.min_token_count,
        },
        "feature_weights": {
            "layer": args.layer_weight,
            "response": args.response_weight,
            "position": args.position_weight,
            "scalar": args.scalar_weight,
        },
        "density_regularization": density_summary,
        "layer_prior_summary": summarize_layer_priors(layer_prior_summary),
        "candidate_summary": summarize_feature_set(scored, prior=args.prior),
        "selected_summary": summarize_feature_set(selected, prior=args.prior),
        "selection_trace": selection_trace,
        "elapsed_seconds": time.time() - start_time,
    }
    summary_path = Path(str(out_path) + ".meta.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary["selected_summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote selection to {out_path}", flush=True)
    print(f"Wrote score cache to {score_path}", flush=True)


if __name__ == "__main__":
    main()