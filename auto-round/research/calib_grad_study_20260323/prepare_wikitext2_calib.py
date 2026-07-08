#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local wikitext2 calibration jsonl with fixed token length.")
    parser.add_argument("--model", required=True, help="Tokenizer/model path used for token chunking.")
    parser.add_argument("--out-file", required=True, help="Output jsonl path.")
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"], help="Wiki split.")
    parser.add_argument("--num-samples", type=int, default=128, help="Number of fixed-length samples.")
    parser.add_argument("--seqlen", type=int, default=512, help="Target token length.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def load_wikitext_split(split: str) -> list[str]:
    dataset = None
    cache_roots = [
        Path.home() / ".cache" / "huggingface" / "datasets",
        Path("/data01/home/chenzx/.cache/huggingface/datasets"),
    ]
    for cache_root in cache_roots:
        local_arrow_pattern = cache_root / "wikitext" / "wikitext-2-raw-v1" / "0.0.0"
        if local_arrow_pattern.exists():
            arrow_files = sorted(local_arrow_pattern.glob(f"*/wikitext-{split}.arrow"))
            if arrow_files:
                dataset = Dataset.from_file(str(arrow_files[-1]))
                break
    if dataset is None:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split, keep_in_memory=True)
    return [text for text in dataset["text"] if text and text.strip()]


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    texts = load_wikitext_split(args.split)
    token_ids: list[int] = []
    for text in texts:
        token_ids.extend(tokenizer(text + "\n\n", add_special_tokens=False).input_ids)
        if len(token_ids) >= args.num_samples * args.seqlen:
            break

    chunks = []
    for chunk_idx in range(args.num_samples):
        start = chunk_idx * args.seqlen
        end = start + args.seqlen
        if end > len(token_ids):
            break
        chunk_ids = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        chunks.append({"text": chunk_text})

    with out_file.open("w", encoding="utf-8") as handle:
        for row in chunks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote {len(chunks)} samples to {out_file}")


if __name__ == "__main__":
    main()