#!/usr/bin/env python3
"""Measure independent per-block gains from an existing full candidate pool.

This is a post-generation diagnostic, never an acquisition input.  Each decoder
block is replaced in isolation on a fixed WikiText-2 validation window, then the
anchor is restored before the next measurement.  The output is intentionally
compatible with :mod:`evaluate_acquisition_prediction`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from research_propagation.select_counterfactual_blocks import (
    _decoder_layers,
    load_checkpoint,
    mean_nll,
)


def segment_window(input_ids: torch.Tensor, *, offset: int, count: int, seqlen: int) -> list[torch.Tensor]:
    if offset < 0 or count <= 0 or seqlen <= 0:
        raise ValueError("offset must be non-negative and count/seqlen must be positive")
    segments = [
        input_ids[:, index * seqlen : (index + 1) * seqlen]
        for index in range(offset, offset + count)
    ]
    if any(segment.shape[1] != seqlen for segment in segments):
        raise ValueError("insufficient tokens for requested oracle window")
    return segments


def oracle_row(block: int, anchor_nll: float, candidate_nll: float, elapsed_seconds: float) -> dict:
    values = (anchor_nll, candidate_nll, elapsed_seconds)
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("oracle measurements must be finite")
    return {
        "block": int(block),
        "oracle_gain": float(anchor_nll - candidate_nll),
        "anchor_mean_nll": float(anchor_nll),
        "single_block_mean_nll": float(candidate_nll),
        "elapsed_seconds": float(elapsed_seconds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--full-candidate", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument(
        "--segment-offset",
        type=int,
        default=32,
        help="Default 32 keeps the oracle outside CIRS screen 0:8 and heldout 8:32.",
    )
    parser.add_argument("--seqlen", type=int, default=2048)
    args = parser.parse_args()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible or "," in visible:
        raise ValueError("exactly one visible physical GPU is required")
    if args.seqlen != 2048:
        raise ValueError("repository PPL protocol requires seqlen=2048")
    if args.output.exists():
        raise FileExistsError(args.output)

    started = time.perf_counter()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    corpus = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    input_ids = tokenizer(
        "\n\n".join(corpus["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids
    segments = segment_window(
        input_ids,
        offset=args.segment_offset,
        count=args.segments,
        seqlen=args.seqlen,
    )

    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    candidate, _ = load_checkpoint(
        args.full_candidate,
        loader="transformers",
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        gptq_backend="torch",
    )
    anchor_layers = _decoder_layers(anchor)
    candidate_layers = _decoder_layers(candidate)
    if len(anchor_layers) != len(candidate_layers):
        raise ValueError("anchor and candidate decoder depths differ")

    torch.cuda.reset_peak_memory_stats()
    baseline = mean_nll(anchor, segments, device)
    rows = []
    for index in range(len(anchor_layers)):
        block_started = time.perf_counter()
        original = anchor_layers[index]
        proposal = candidate_layers[index].to(device)
        anchor_layers[index] = proposal
        proposed = mean_nll(anchor, segments, device)
        anchor_layers[index] = original
        proposal.to("cpu")
        rows.append(oracle_row(index, baseline, proposed, time.perf_counter() - block_started))
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "purpose": "post-generation independent single-block oracle diagnostic",
        "interpretation": "not available to the acquisition rule and not prospective cost evidence",
        "source": str(Path(args.source).resolve()),
        "anchor": str(Path(args.anchor).resolve()),
        "full_candidate": str(Path(args.full_candidate).resolve()),
        "dataset": "wikitext-2-raw-v1 validation",
        "seqlen": args.seqlen,
        "segment_offset": args.segment_offset,
        "segments": args.segments,
        "anchor_mean_nll": baseline,
        "blocks": rows,
        "physical_gpu": visible,
        "gpu_count": 1,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "blocks": len(rows),
        "positive_gain_blocks": sum(row["oracle_gain"] > 0 for row in rows),
        "best": max(rows, key=lambda row: row["oracle_gain"]),
        "elapsed_seconds": payload["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
