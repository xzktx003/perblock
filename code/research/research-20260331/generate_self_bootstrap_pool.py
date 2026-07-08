#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from intrinsic_metric_utils import block_token_ids, get_dtype, select_start_token


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a teacher-free self-bootstrap pool from the model itself.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--out-file", required=True, help="Output JSONL path.")
    parser.add_argument("--num-sequences", type=int, default=64, help="Number of warmup sequences.")
    parser.add_argument("--target-length", type=int, default=512, help="Exact number of generated tokens.")
    parser.add_argument("--batch-size", type=int, default=8, help="Sampling batch size.")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--repetition-penalty", type=float, default=1.08, help="Repetition penalty.")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6, help="Block repeated ngrams of this size.")
    parser.add_argument("--max-attempts", type=int, default=256, help="Maximum sampling batches.")
    parser.add_argument("--seed", type=int, default=20260331, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=get_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    start_token_id = select_start_token(tokenizer)
    blocked_token_ids = block_token_ids(tokenizer)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else start_token_id

    accepted: list[dict[str, object]] = []
    seen_sequences: set[tuple[int, ...]] = set()
    attempts = 0
    start_time = time.time()

    while len(accepted) < args.num_sequences and attempts < args.max_attempts:
        attempts += 1
        current_batch = min(args.batch_size, args.num_sequences - len(accepted))
        input_ids = torch.full((current_batch, 1), fill_value=start_token_id, device=args.device, dtype=torch.long)
        outputs = model.generate(
            input_ids=input_ids,
            do_sample=True,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            min_new_tokens=args.target_length,
            max_new_tokens=args.target_length,
            pad_token_id=pad_token_id,
            eos_token_id=None,
            bad_words_ids=[[token_id] for token_id in blocked_token_ids],
            use_cache=True,
        )

        for row in outputs.tolist():
            token_ids = [int(token_id) for token_id in row[1 : 1 + args.target_length]]
            if len(token_ids) != args.target_length:
                continue
            signature = tuple(token_ids)
            if signature in seen_sequences:
                continue
            seen_sequences.add(signature)
            accepted.append(
                {
                    "index": int(len(accepted)),
                    "token_ids": token_ids,
                    "num_tokens": int(len(token_ids)),
                    "text": tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                }
            )
            if len(accepted) >= args.num_sequences:
                break

    write_rows(out_file, accepted)
    meta = {
        "model": args.model,
        "strategy": "self_bootstrap_pool",
        "num_sequences": len(accepted),
        "target_length": args.target_length,
        "batch_size": args.batch_size,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "seed": args.seed,
        "attempts": attempts,
        "elapsed_seconds": float(time.time() - start_time),
    }
    out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()