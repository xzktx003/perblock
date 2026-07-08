#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from pwrgc_utils import load_model_bundle, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a purely self-sampled candidate pool.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--pool-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--target-length", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--source", default="self_pool_ext")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def generate_batch(model, tokenizer, batch_size: int, target_length: int, args, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    bos_token_id = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    prefix = torch.full(
        (batch_size, 1),
        fill_value=bos_token_id,
        dtype=torch.long,
        device=next(model.parameters()).device,
    )
    output = model.generate(
        input_ids=prefix,
        max_new_tokens=target_length,
        do_sample=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=None,
    )
    return output[:, : target_length + 1]


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_model_bundle(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    model.eval()

    records = []
    start = time.time()
    next_index = 0
    while next_index < args.pool_size:
        current_batch = min(args.batch_size, args.pool_size - next_index)
        batch = generate_batch(model, tokenizer, current_batch, args.target_length, args, args.seed + next_index)
        for row_offset in range(current_batch):
            token_ids = batch[row_offset].detach().cpu().tolist()
            text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            records.append(
                {
                    "index": next_index,
                    "candidate_id": next_index,
                    "source": args.source,
                    "text": text,
                }
            )
            next_index += 1
        if next_index % 20 == 0 or next_index == args.pool_size:
            elapsed = time.time() - start
            print(f"Generated {next_index}/{args.pool_size} candidates in {elapsed:.0f}s", flush=True)

    out_path = Path(args.out_file)
    write_jsonl(out_path, records)
    meta = {
        "model": args.model,
        "pool_size": args.pool_size,
        "batch_size": args.batch_size,
        "target_length": args.target_length,
        "seed": args.seed,
        "generation_params": {
            "top_k": args.top_k,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
        },
        "elapsed_seconds": time.time() - start,
    }
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote candidate pool to {out_path}", flush=True)


if __name__ == "__main__":
    main()