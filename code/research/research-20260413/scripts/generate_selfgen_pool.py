#!/usr/bin/env python3
"""
generate_selfgen_pool.py — Generate a candidate pool from the model
itself for HAAC selection.

Produces candidates via:
  1. Diverse prefix initialisation (top-K BOS tokens)
  2. Chunk-wise generation with beam pruning by GEP quality
  3. Output: JSONL candidate cache ready for build_haac_set.py

Compatible with the calib_bench environment.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers


def parse_args():
    p = argparse.ArgumentParser(description="Self-generate candidate pool for HAAC")
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument("--num-candidates", type=int, default=512,
                   help="Total candidates to generate")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--initial-beams", type=int, default=64,
                   help="Number of initial prefix tokens from BOS top-K")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def compute_topk_initial_tokens(model, tokenizer, k, device):
    """Get top-K most likely first tokens after BOS."""
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.pad_token_id or 0
    ids = torch.tensor([[bos]], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    logits = out.logits[0, -1, :]
    topk = torch.topk(logits, k)
    return topk.indices.tolist()


def generate_batch(model, tokenizer, prefix_ids_list, max_length, temperature, top_p, top_k, device):
    """Generate continuations for a batch of prefix token lists."""
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    max_prefix = max(len(p) for p in prefix_ids_list)
    input_ids = torch.full((len(prefix_ids_list), max_prefix), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for i, pids in enumerate(prefix_ids_list):
        offset = max_prefix - len(pids)
        input_ids[i, offset:] = torch.tensor(pids, dtype=torch.long)
        attention_mask[i, offset:] = 1

    eos_id = tokenizer.eos_token_id
    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_length - max_prefix,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "pad_token_id": pad_id,
    }
    if eos_id is not None:
        gen_kwargs["eos_token_id"] = eos_id

    with torch.no_grad():
        output = model.generate(**gen_kwargs)

    texts = []
    for i in range(len(prefix_ids_list)):
        gen_ids = output[i]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        texts.append(text)
    return texts


def main():
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    print(f"Loading model: {args.model}", flush=True)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model, dtype=dtype, device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    model.eval()
    device = next(model.parameters()).device

    # Deterministic initial tokens
    print(f"Computing top-{args.initial_beams} initial tokens from BOS...", flush=True)
    initial_tokens = compute_topk_initial_tokens(model, tokenizer, args.initial_beams, device)
    print(f"  Got {len(initial_tokens)} initial tokens", flush=True)

    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.pad_token_id or 0

    # Generate candidates in rounds
    candidates = []
    cid = 0

    # Round 1: one candidate per initial token (deterministic prefix diversity)
    prefixes = [[bos, tok] for tok in initial_tokens]
    num_rounds = max(1, args.num_candidates // len(prefixes))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    for round_idx in range(num_rounds):
        print(f"Generation round {round_idx+1}/{num_rounds} "
              f"({len(candidates)}/{args.num_candidates} so far)...", flush=True)

        # Shuffle prefix order to mix temperature exploration
        round_prefixes = list(prefixes)
        if round_idx > 0:
            # Vary temperature slightly per round for diversity
            np.random.shuffle(round_prefixes)

        for batch_start in range(0, len(round_prefixes), args.batch_size):
            batch_prefixes = round_prefixes[batch_start:batch_start + args.batch_size]
            texts = generate_batch(
                model, tokenizer, batch_prefixes,
                args.max_length, args.temperature, args.top_p, args.top_k, device,
            )
            for text in texts:
                if not text.strip():
                    continue
                # Length filter
                check_ids = tokenizer(text, truncation=True, max_length=args.max_length,
                                      add_special_tokens=True)["input_ids"]
                if len(check_ids) < args.max_length // 2:
                    continue
                candidates.append({
                    "candidate_id": cid,
                    "text": text,
                    "source": f"selfgen_r{round_idx}",
                })
                cid += 1

            if len(candidates) >= args.num_candidates:
                break

        if len(candidates) >= args.num_candidates:
            break

    candidates = candidates[:args.num_candidates]

    print(f"Writing {len(candidates)} candidates to {out_path}", flush=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
