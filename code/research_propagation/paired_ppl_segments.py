"""Paired bootstrap for equal-sequence-length PPL result JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compare(left: dict, right: dict, *, repeats: int, rng: np.random.Generator) -> dict:
    if left.get("dataset") != right.get("dataset"):
        raise ValueError("PPL datasets do not match")
    if left.get("seqlen") != 2048 or right.get("seqlen") != 2048:
        raise ValueError("repository protocol requires seqlen=2048")
    left_segments = left.get("segment_results")
    right_segments = right.get("segment_results")
    if not left_segments or len(left_segments) != len(right_segments):
        raise ValueError("PPL segment results are missing or have different lengths")

    differences = []
    for lhs, rhs in zip(left_segments, right_segments):
        if any(lhs.get(key) != rhs.get(key) for key in ("segment", "tokens", "input_sha256")):
            raise ValueError("PPL segment identities do not match")
        differences.append((lhs["nll_sum"] - rhs["nll_sum"]) / lhs["tokens"])

    values = np.asarray(differences, dtype=np.float64)
    samples = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(axis=1)
    return {
        "dataset": left["dataset"],
        "segments": len(values),
        "tokens_per_evaluation": int(left["tokens"]),
        "left_minus_right_mean_nll": float(values.mean()),
        "left_relative_ppl_change_percent": float(100 * np.expm1(values.mean())),
        "ci95_relative_ppl_percent": (100 * np.expm1(np.quantile(samples, [0.025, 0.975]))).tolist(),
        "bootstrap_repeats": repeats,
        "bootstrap_rng_seed": 20260907,
        "interpretation": "exploratory paired bootstrap over matched contiguous 2048-token segments; not an untouched test or a training-seed ablation",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10000)
    args = parser.parse_args()
    if args.repeats < 100:
        raise ValueError("at least 100 bootstrap repetitions are required")
    left = json.loads(args.left.read_text())
    right = json.loads(args.right.read_text())
    result = {
        "left": str(args.left.resolve()),
        "right": str(args.right.resolve()),
        "comparison": compare(left, right, repeats=args.repeats, rng=np.random.default_rng(20260907)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["comparison"], indent=2))


if __name__ == "__main__":
    main()
