#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack selected calibration texts into fixed-length token windows.")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer/model path.")
    parser.add_argument("--input-file", required=True, help="Input JSONL with a text field.")
    parser.add_argument("--out-file", required=True, help="Output JSONL with packed fixed-length samples.")
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--margin", type=int, default=10)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def load_texts(path: Path) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            text = str(payload.get("text", "")).strip()
            if text:
                texts.append(text)
    return texts


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
    texts = load_texts(Path(args.input_file))
    all_ids: list[int] = []
    sep_id = tokenizer.eos_token_id
    for text in texts:
        token_ids = tokenizer(text, add_special_tokens=False).input_ids
        if not token_ids:
            continue
        all_ids.extend(int(token_id) for token_id in token_ids)
        if sep_id is not None:
            all_ids.append(int(sep_id))

    chunk_size = args.seqlen + args.margin
    stride = args.seqlen
    packed_texts: list[str] = []
    packed_lengths: list[int] = []
    for start in range(0, len(all_ids) - chunk_size + 1, stride):
        chunk_ids = all_ids[start : start + chunk_size]
        text = tokenizer.decode(chunk_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        retokenized = tokenizer(text, add_special_tokens=False).input_ids
        if len(retokenized) < args.seqlen:
            continue
        packed_texts.append(text)
        packed_lengths.append(len(retokenized))
        if len(packed_texts) >= args.nsamples:
            break

    if len(packed_texts) < args.nsamples:
        raise RuntimeError(
            f"Only packed {len(packed_texts)} samples from {args.input_file}; expected {args.nsamples}."
        )

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, text in enumerate(packed_texts[: args.nsamples]):
            handle.write(json.dumps({"index": index, "text": text}, ensure_ascii=False) + "\n")

    meta = {
        "tokenizer": args.tokenizer,
        "input_file": args.input_file,
        "num_input_texts": len(texts),
        "num_output_texts": args.nsamples,
        "seqlen": args.seqlen,
        "margin": args.margin,
        "min_retok_len": min(packed_lengths[: args.nsamples]),
        "max_retok_len": max(packed_lengths[: args.nsamples]),
        "mean_retok_len": sum(packed_lengths[: args.nsamples]) / args.nsamples,
    }
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()