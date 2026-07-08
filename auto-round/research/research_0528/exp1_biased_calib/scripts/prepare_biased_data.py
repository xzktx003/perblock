#!/usr/bin/env python3
"""Prepare biased calibration datasets for exp1.

Generates two heavily biased calibration sets:
1. GSM8K math-only: pure math reasoning text
2. Arabic: pure Arabic language text

Both are formatted as JSONL with {"text": ...} entries, compatible with AutoRound.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


def prepare_gsm8k_math(tokenizer, output_path: Path, nsamples: int = 256, seqlen: int = 512):
    """Build a math-only calibration set from GSM8K train split."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    texts = []
    for item in ds:
        question = item["question"]
        answer = item["answer"]
        full_text = f"Question: {question}\nAnswer: {answer}"
        texts.append(full_text)

    random.shuffle(texts)
    samples = []
    for text in texts:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) >= seqlen // 2:
            samples.append(text)
        if len(samples) >= nsamples:
            break

    if len(samples) < nsamples:
        combined = []
        buf = ""
        for text in texts:
            buf += text + "\n\n"
            tokens = tokenizer.encode(buf, add_special_tokens=False)
            if len(tokens) >= seqlen:
                combined.append(buf)
                buf = ""
                if len(combined) >= nsamples:
                    break
        samples = combined[:nsamples] if len(combined) >= nsamples else combined + samples

    samples = samples[:nsamples]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for text in samples:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    print(f"GSM8K math calib: {len(samples)} samples -> {output_path}")


def prepare_arabic(tokenizer, output_path: Path, nsamples: int = 256, seqlen: int = 512):
    """Build an Arabic-only calibration set from cc100 Arabic or OPUS."""
    texts = []

    # Try cc100 Arabic (streaming, reliable)
    sources = [
        ("cc100", {"lang": "ar", "split": "train", "streaming": True, "trust_remote_code": True}),
        ("Helsinki-NLP/opus-100", {"name": "ar-en", "split": "train", "streaming": True}),
    ]

    for ds_name, ds_kwargs in sources:
        if len(texts) >= nsamples:
            break
        try:
            print(f"Trying Arabic source: {ds_name}...", flush=True)
            ds = load_dataset(ds_name, **ds_kwargs)
            count = 0
            for item in ds:
                if "text" in item:
                    text = item["text"]
                elif "translation" in item and "ar" in item["translation"]:
                    text = item["translation"]["ar"]
                else:
                    text = str(next(iter(item.values())))

                if not text or len(text) < 50:
                    continue
                tokens = tokenizer.encode(text, add_special_tokens=False)
                if len(tokens) >= seqlen // 4:
                    texts.append(text)
                count += 1
                if len(texts) >= nsamples * 2 or count > 50000:
                    break
            print(f"  Got {len(texts)} samples from {ds_name}", flush=True)
        except Exception as e:
            print(f"  Failed: {e}", flush=True)
            continue

    if len(texts) < nsamples:
        print(f"Warning: only got {len(texts)} Arabic samples, concatenating to reach {nsamples}", flush=True)
        while len(texts) < nsamples and texts:
            combined = ""
            for t in random.sample(texts, min(3, len(texts))):
                combined += t + "\n"
            texts.append(combined)

    random.shuffle(texts)
    samples = texts[:nsamples]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for text in samples:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    print(f"Arabic calib: {len(samples)} samples -> {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model path for tokenizer")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nsamples", type=int, default=256)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    prepare_gsm8k_math(tokenizer, output_dir / "gsm8k_math_calib.jsonl", args.nsamples, args.seqlen)
    prepare_arabic(tokenizer, output_dir / "arabic_calib.jsonl", args.nsamples, args.seqlen)


if __name__ == "__main__":
    main()
