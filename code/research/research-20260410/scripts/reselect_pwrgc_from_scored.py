#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pwrgc_utils import (
    apply_logprob_regularization,
    greedy_logdet_select,
    load_scored_rows,
    summarize_feature_set,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reselect a PWRGC calibration set from an existing scored cache without recomputing gradients."
    )
    parser.add_argument("--scored-file", required=True, help="JSONL scored cache emitted by build_pwrgc_set.py.")
    parser.add_argument("--out-file", required=True, help="Output JSONL for the reselected calibration set.")
    parser.add_argument("--select-size", type=int, default=128)
    parser.add_argument("--prior", type=float, default=1.0)
    parser.add_argument("--logprob-beta", type=float, default=0.0)
    parser.add_argument("--logprob-center", choices=["median", "mean"], default="median")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scored = load_scored_rows(Path(args.scored_file))
    adjusted, density_summary = apply_logprob_regularization(
        scored=scored,
        beta=args.logprob_beta,
        center_mode=args.logprob_center,
    )

    selected, selection_trace = greedy_logdet_select(
        scored=adjusted,
        select_size=args.select_size,
        prior=args.prior,
    )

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

    summary = {
        "method": "PWRGC-reselect",
        "scored_file": args.scored_file,
        "select_size": len(selected),
        "selection_prior": args.prior,
        "density_regularization": density_summary,
        "candidate_summary": summarize_feature_set(adjusted, prior=args.prior),
        "selected_summary": summarize_feature_set(selected, prior=args.prior),
        "selection_trace": selection_trace,
    }
    Path(str(out_path) + ".meta.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary["selected_summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote reselected set to {out_path}", flush=True)


if __name__ == "__main__":
    main()