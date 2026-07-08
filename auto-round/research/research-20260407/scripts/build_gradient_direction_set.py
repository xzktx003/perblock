#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from gradient_cover_utils import (
    greedy_logdet_select,
    load_model_bundle,
    load_rows,
    score_rows,
    summarize_feature_set,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a calibration set via gradient-direction coverage.")
    parser.add_argument("--model", required=True, help="Model path.")
    parser.add_argument(
        "--candidate-datasets",
        nargs="+",
        required=True,
        help="Candidate datasets in name:path format.",
    )
    parser.add_argument("--out-file", required=True, help="Output JSONL for the selected calibration set.")
    parser.add_argument("--score-cache", default=None, help="Optional JSONL path for all scored candidates.")
    parser.add_argument("--select-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--projection-dim", type=int, default=32)
    parser.add_argument("--position-bins", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--prior", type=float, default=1.0, help="Diagonal prior used in greedy logdet selection.")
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

    rows = load_rows(args.candidate_datasets)
    print(f"Loaded {len(rows)} unique candidates from {len(args.candidate_datasets)} sources.", flush=True)
    scored = score_rows(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        max_length=args.max_length,
        projection_dim=args.projection_dim,
        position_bins=args.position_bins,
        seed=args.seed,
        layer_weight=args.layer_weight,
        hidden_weight=args.hidden_weight,
        position_weight=args.position_weight,
        scalar_weight=args.scalar_weight,
    )
    print(f"Scored {len(scored)} candidates.", flush=True)

    selected, selection_trace = greedy_logdet_select(
        scored=scored,
        select_size=args.select_size,
        prior=args.prior,
    )
    print(f"Selected {len(selected)} candidates.", flush=True)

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
                "gep": sample.gep,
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
        "model": args.model,
        "candidate_datasets": args.candidate_datasets,
        "num_candidates": len(scored),
        "select_size": len(selected),
        "selection_prior": args.prior,
        "feature_weights": {
            "layer": args.layer_weight,
            "hidden": args.hidden_weight,
            "position": args.position_weight,
            "scalar": args.scalar_weight,
        },
        "candidate_summary": summarize_feature_set(scored, prior=args.prior),
        "selected_summary": summarize_feature_set(selected, prior=args.prior),
        "selection_trace": selection_trace,
        "elapsed_seconds": time.time() - start_time,
    }
    summary_path = Path(str(out_path) + ".meta.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary["selected_summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote selection to {out_path}", flush=True)
    print(f"Wrote candidate cache to {score_path}", flush=True)


if __name__ == "__main__":
    main()