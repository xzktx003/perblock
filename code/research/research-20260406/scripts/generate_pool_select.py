#!/usr/bin/env python3
"""Fast pool-based calibration generation: generate many, score by GEP, select top-N.

Phase 1: Generate M sequences using normal sampling (fast, no gradient needed)
Phase 2: Score each by full-sequence GEP (one forward+backward per seq)
Phase 3: Select top-N by GEP score

This is much faster than chunk-wise guidance and still integrates GEP for selection.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from metric_utils import _locate_decoder_layers, compute_gep, compute_mean_logprob
from model_utils import enable_transformers_source, load_tokenizer_and_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out-file", required=True, help="Output JSONL for selected sequences.")
    p.add_argument("--pool-size", type=int, default=384,
                   help="Total candidates to generate.")
    p.add_argument("--select-size", type=int, default=128,
                   help="How many to keep (top by GEP).")
    p.add_argument("--target-length", type=int, default=512)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    p.add_argument("--no-repeat-ngram-size", type=int, default=6)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=20260406)
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--sort-by", default="gep",
                   choices=["gep", "logprob", "random"],
                   help="Selection criterion.")
    return p.parse_args()


@torch.no_grad()
def generate_full_sequence(model, tokenizer, target_length: int, args,
                           seed: int) -> torch.Tensor:
    """Generate a full sequence from BOS."""
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    prefix = torch.tensor([[bos]], dtype=torch.long, device=device)
    out = model.generate(
        input_ids=prefix,
        max_new_tokens=target_length,
        do_sample=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=None,  # don't stop early
    )
    return out[:, :target_length + 1]  # BOS + target_length tokens


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model, dtype=dtype, device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    decoder_layers = _locate_decoder_layers(model)
    model.eval()
    device = next(model.parameters()).device
    print(f"Model: {args.model} | {len(decoder_layers)} layers | device={device}", flush=True)

    # === Phase 1: Generate pool ===
    print(f"\n=== Phase 1: Generating {args.pool_size} sequences ===")
    candidates = []
    t0 = time.time()
    for i in range(args.pool_size):
        seq = generate_full_sequence(model, tokenizer, args.target_length, args,
                                     seed=args.seed + i)
        candidates.append(seq.cpu())  # move to CPU to save GPU memory
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"  Generated {i+1}/{args.pool_size} ({elapsed:.0f}s)", flush=True)
    gen_time = time.time() - t0
    print(f"  Generation done in {gen_time:.0f}s", flush=True)

    # === Phase 2: Score all by GEP ===
    print(f"\n=== Phase 2: Scoring {args.pool_size} sequences by GEP ===")
    records = []
    t1 = time.time()
    for i, seq in enumerate(candidates):
        seq_gpu = seq.to(device)  # move back to GPU for scoring
        model.train()
        gep, info = compute_gep(model, seq_gpu, decoder_layers)
        model.eval()
        mean_lp = compute_mean_logprob(model, seq_gpu)

        token_ids = seq[0].tolist()
        text = tokenizer.decode(token_ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
        records.append({
            "index": i,
            "text": text,
            "token_ids": token_ids,
            "num_tokens": len(token_ids),
            "gep": gep,
            "log_strength": info["log_strength"],
            "normalized_entropy": info["normalized_entropy"],
            "loss": info["loss"],
            "mean_logprob": mean_lp,
            "layer_strengths": info["layer_strengths"],
        })
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t1
            mean_gep = sum(r["gep"] for r in records) / len(records)
            print(f"  Scored {i+1}/{args.pool_size} mean_gep={mean_gep:.4f} ({elapsed:.0f}s)", flush=True)
    score_time = time.time() - t1
    print(f"  Scoring done in {score_time:.0f}s")

    # === Phase 3: Select top-N ===
    print(f"\n=== Phase 3: Selecting top-{args.select_size} by {args.sort_by} ===")
    if args.sort_by == "gep":
        records.sort(key=lambda r: r["gep"], reverse=True)
    elif args.sort_by == "logprob":
        records.sort(key=lambda r: r["mean_logprob"], reverse=True)
    else:  # random
        import random
        random.seed(args.seed)
        random.shuffle(records)

    selected = records[:args.select_size]
    rejected = records[args.select_size:]

    # Remove layer_strengths from output (too large)
    for r in selected:
        r.pop("layer_strengths", None)

    # Write selected
    with out_path.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Stats
    sel_gep = [r["gep"] for r in selected]
    rej_gep = [r["gep"] for r in rejected]
    sel_lp = [r["mean_logprob"] for r in selected]

    print(f"\nSelected {len(selected)}/{args.pool_size}:")
    print(f"  GEP:  mean={sum(sel_gep)/len(sel_gep):.4f}  "
          f"min={min(sel_gep):.4f}  max={max(sel_gep):.4f}")
    print(f"  LogP: mean={sum(sel_lp)/len(sel_lp):.4f}")
    if rejected:
        print(f"Rejected {len(rejected)}:")
        print(f"  GEP:  mean={sum(rej_gep)/len(rej_gep):.4f}")

    # Write metadata
    meta = {
        "model": args.model,
        "pool_size": args.pool_size,
        "select_size": args.select_size,
        "sort_by": args.sort_by,
        "seed": args.seed,
        "target_length": args.target_length,
        "selected_mean_gep": sum(sel_gep) / len(sel_gep),
        "selected_mean_logprob": sum(sel_lp) / len(sel_lp),
        "pool_mean_gep": sum(r["gep"] for r in records) / len(records),
        "generation_seconds": gen_time,
        "scoring_seconds": score_time,
        "total_seconds": time.time() - t0,
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
