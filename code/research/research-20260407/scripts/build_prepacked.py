#!/usr/bin/env python3
"""Pre-packed calibration data builder.

For each model, builds exactly 128 pre-concatenated sequences of 512 tokens,
bypassing AutoRound's random shuffle+concat mechanism for full control over
which calibration windows are used.

Strategy: Load the best-domain data, tokenize, then greedily pack tokens
into 512-token windows. Optionally sort by gradient quality before packing
to ensure best text fragments come first.

Usage:
    python build_prepacked.py \
        --model /path/to/model \
        --data-files src1.jsonl src2.jsonl ... \
        --out-file prepacked_128x512.jsonl \
        --nwindows 128 --seqlen 512 \
        [--scored-cache scored.jsonl --sort-by quality_score]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Model path (for tokenizer)")
    p.add_argument("--data-files", nargs="+", required=True, help="Source JSONL files")
    p.add_argument("--out-file", required=True, help="Output JSONL with pre-packed sequences")
    p.add_argument("--nwindows", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--scored-cache", default=None, help="Scored cache for quality-based ordering")
    p.add_argument("--sort-by", default=None, choices=["quality_score", "loss", "total_strength", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def load_texts(files: list[str]) -> list[str]:
    texts = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                d = json.loads(line)
                texts.append(d["text"])
    return texts


def load_scored_texts(scored_cache: str, sort_key: str | None) -> list[str]:
    """Load texts from scored cache, optionally sorted by a metric."""
    items = []
    with open(scored_cache) as f:
        for line in f:
            items.append(json.loads(line))
    if sort_key and sort_key != "none":
        items.sort(key=lambda x: x.get(sort_key, 0), reverse=True)
    return [it["text"] for it in items]


def build_windows(tokenizer, texts: list[str], seqlen: int, nwindows: int) -> list[str]:
    """Tokenize all texts, concatenate tokens, and split into fixed-size windows.
    Returns decoded text for each window. Uses slightly longer windows (seqlen+32)
    to ensure >=seqlen tokens survive decode/re-encode round-trip."""
    # Tokenize all texts
    all_tokens = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_tokens.extend(ids)
    
    # Use wider windows to compensate for decode/re-encode token count changes
    pack_len = seqlen + 32
    total_tokens = len(all_tokens)
    max_windows = total_tokens // pack_len
    actual_windows = min(nwindows, max_windows)
    print(f"  Total tokens: {total_tokens}, max windows(pack_len={pack_len}): {max_windows}, using: {actual_windows}")
    
    if actual_windows < nwindows:
        print(f"  WARNING: Only {actual_windows} windows available, need {nwindows}")
    
    windows = []
    for i in range(actual_windows):
        start = i * pack_len
        window_ids = all_tokens[start:start + pack_len]
        # Decode back to text (AutoRound will re-tokenize and truncate to seqlen)
        text = tokenizer.decode(window_ids, skip_special_tokens=False)
        windows.append(text)
    
    return windows


def main():
    args = parse_args()
    print(f"Loading tokenizer from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    
    if args.scored_cache and args.sort_by:
        print(f"Loading scored texts from {args.scored_cache} (sort by {args.sort_by})...")
        texts = load_scored_texts(args.scored_cache, args.sort_by)
    else:
        print(f"Loading texts from {len(args.data_files)} files...")
        texts = load_texts(args.data_files)
        random.Random(args.seed).shuffle(texts)
    
    print(f"  Loaded {len(texts)} texts")
    
    windows = build_windows(tokenizer, texts, args.seqlen, args.nwindows)
    
    # Verify each window is exactly seqlen tokens
    ok = 0
    for w in windows:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) >= args.seqlen:
            ok += 1
    print(f"  {ok}/{len(windows)} windows have >= {args.seqlen} tokens")
    
    # Write output
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for w in windows:
            f.write(json.dumps({"text": w}, ensure_ascii=False) + "\n")
    print(f"Written {len(windows)} windows to {out_path}")


if __name__ == "__main__":
    main()
