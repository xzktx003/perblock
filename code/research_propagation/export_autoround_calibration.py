#!/usr/bin/env python3
"""Export AutoRound's exact sampled token windows for external baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from auto_round.calib_dataset import get_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    dataset = get_dataset(
        tokenizer,
        args.seqlen,
        dataset_name=args.dataset,
        seed=args.seed,
        nsamples=args.nsamples,
    )
    rows = []
    for example in dataset:
        token_ids = example["input_ids"][: args.seqlen]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        rows.append({"token_ids": [int(token) for token in token_ids]})
    if len(rows) != args.nsamples:
        raise RuntimeError(f"expected {args.nsamples} samples, exported {len(rows)}")

    payload = "".join(json.dumps(row) + "\n" for row in rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    metadata = {
        "model": args.model,
        "dataset": args.dataset,
        "seqlen": args.seqlen,
        "nsamples": args.nsamples,
        "seed": args.seed,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    output.with_suffix(output.suffix + ".meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
