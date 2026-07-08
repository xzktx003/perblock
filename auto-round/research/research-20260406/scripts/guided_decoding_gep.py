#!/usr/bin/env python3
"""GEP-guided online calibration data generation.

For each sequence:
  1. Start from BOS.
  2. For each chunk of C tokens, generate K candidates via sampling.
  3. Score each candidate by GEP(prefix+chunk).
  4. Keep the candidate with the highest GEP.
  5. Save the completed sequence.

Usage:
    python guided_decoding_gep.py \
        --model /path/to/model \
        --out-file data/qwen3_06b/gep_guided_128x512.jsonl \
        --num-sequences 128 --target-length 512 --chunk-size 32 \
        --max-attempts 3 --device cuda:0 --dtype bfloat16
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
    p.add_argument("--out-file", required=True)
    p.add_argument("--num-sequences", type=int, default=128)
    p.add_argument("--target-length", type=int, default=512)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--max-attempts", type=int, default=3,
                   help="Candidates per chunk (K). 1 = no guidance (random baseline).")
    p.add_argument("--coherence-threshold", type=float, default=-5.0,
                   help="Minimum mean-logprob to accept a chunk.")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    p.add_argument("--no-repeat-ngram-size", type=int, default=6)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=20260406)
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


@torch.no_grad()
def generate_chunk(model, tokenizer, prefix_ids: torch.Tensor,
                   chunk_size: int, args) -> torch.Tensor:
    """Sample *chunk_size* new tokens from *prefix_ids*."""
    out = model.generate(
        input_ids=prefix_ids,
        max_new_tokens=chunk_size,
        do_sample=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return out[:, prefix_ids.shape[1]:]  # new tokens only


def generate_one_sequence(
    model, tokenizer, decoder_layers, args, seq_idx: int,
) -> dict:
    """Generate a single GEP-guided sequence."""
    device = next(model.parameters()).device
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    prefix = torch.tensor([[bos]], dtype=torch.long, device=device)

    num_chunks = math.ceil(args.target_length / args.chunk_size)
    chunk_records = []

    for chunk_idx in range(num_chunks):
        remaining = args.target_length - (prefix.shape[1] - 1)
        if remaining <= 0:
            break
        cs = min(args.chunk_size, remaining)

        best_gep = -float("inf")
        best_candidate = None
        best_info = None

        for attempt in range(args.max_attempts):
            # Generate candidate chunk
            new_tokens = generate_chunk(model, tokenizer, prefix, cs, args)
            if new_tokens.numel() == 0:
                continue
            candidate = torch.cat([prefix, new_tokens], dim=1)

            # Compute GEP for full candidate
            model.train()  # enable grad computation through hooks
            gep, info = compute_gep(model, candidate, decoder_layers)
            model.eval()

            # Coherence check
            mean_lp = compute_mean_logprob(model, candidate, start=prefix.shape[1])
            info["mean_logprob_chunk"] = mean_lp

            if mean_lp < args.coherence_threshold:
                continue  # skip incoherent chunk

            if gep > best_gep:
                best_gep = gep
                best_candidate = candidate
                best_info = info

        if best_candidate is None:
            # Fallback: accept last candidate regardless
            new_tokens = generate_chunk(model, tokenizer, prefix, cs, args)
            best_candidate = torch.cat([prefix, new_tokens], dim=1)
            model.train()
            best_gep, best_info = compute_gep(model, best_candidate, decoder_layers)
            model.eval()
            best_info["fallback"] = True

        prefix = best_candidate
        chunk_records.append({
            "chunk_idx": chunk_idx,
            "chunk_size": cs,
            "gep": best_gep,
            **{k: v for k, v in best_info.items() if k != "layer_strengths"},
        })

    # Final sequence
    token_ids = prefix[0].tolist()
    text = tokenizer.decode(token_ids, skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)

    # Compute final full-sequence GEP
    model.train()
    final_gep, final_info = compute_gep(model, prefix, decoder_layers)
    model.eval()

    return {
        "index": seq_idx,
        "text": text,
        "token_ids": token_ids,
        "num_tokens": len(token_ids),
        "final_gep": final_gep,
        "final_log_strength": final_info["log_strength"],
        "final_normalized_entropy": final_info["normalized_entropy"],
        "final_loss": final_info["loss"],
        "chunk_records": chunk_records,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
    print(f"Model loaded: {args.model} | {len(decoder_layers)} layers | device={args.device}")

    all_records = []
    t0 = time.time()

    for seq_idx in range(args.num_sequences):
        torch.manual_seed(args.seed + seq_idx)
        rec = generate_one_sequence(model, tokenizer, decoder_layers, args, seq_idx)
        all_records.append(rec)
        elapsed = time.time() - t0
        rate = (seq_idx + 1) / elapsed
        eta = (args.num_sequences - seq_idx - 1) / rate if rate > 0 else 0
        print(f"[{seq_idx+1}/{args.num_sequences}] GEP={rec['final_gep']:.4f} "
              f"H_norm={rec['final_normalized_entropy']:.4f} "
              f"logS={rec['final_log_strength']:.2f} "
              f"elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    # Write JSONL
    with out_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Write metadata
    gep_scores = [r["final_gep"] for r in all_records]
    meta = {
        "model": args.model,
        "num_sequences": args.num_sequences,
        "target_length": args.target_length,
        "chunk_size": args.chunk_size,
        "max_attempts": args.max_attempts,
        "seed": args.seed,
        "mean_gep": sum(gep_scores) / len(gep_scores),
        "max_gep": max(gep_scores),
        "min_gep": min(gep_scores),
        "elapsed_seconds": time.time() - t0,
        "generation_params": {
            "top_k": args.top_k,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "coherence_threshold": args.coherence_threshold,
        },
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone. {len(all_records)} sequences written to {out_path}")
    print(f"Mean GEP: {meta['mean_gep']:.4f} | Range: [{meta['min_gep']:.4f}, {meta['max_gep']:.4f}]")


if __name__ == "__main__":
    main()
