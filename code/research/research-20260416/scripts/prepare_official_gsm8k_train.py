#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the official GSM8K split and export it as jsonl with a text field.")
    parser.add_argument("--dataset", default="gsm8k", help="HuggingFace dataset name.")
    parser.add_argument("--config", default="main", help="HuggingFace dataset config.")
    parser.add_argument("--split", default="train", help="Dataset split to export.")
    parser.add_argument("--output-path", required=True, help="Output jsonl path.")
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit; <=0 means all.")
    parser.add_argument("--force", action="store_true", help="Overwrite the output file if it already exists.")
    return parser.parse_args()


def build_text(question: str, answer: str) -> str:
    return f"{question.strip()}{answer.strip()}"


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.force:
        print(f"Reusing existing file: {output_path}")
        return

    from datasets import load_dataset

    split_spec = args.split if args.limit <= 0 else f"{args.split}[:{args.limit}]"
    dataset = load_dataset(args.dataset, args.config, split=split_spec)

    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for raw_index, row in enumerate(dataset):
            question = row.get("question")
            answer = row.get("answer")
            if not isinstance(question, str) or not isinstance(answer, str):
                continue
            question = question.strip()
            answer = answer.strip()
            if not question or not answer:
                continue
            record = {
                "text": build_text(question, answer),
                "question": question,
                "answer": answer,
                "raw_index": raw_index,
                "source_dataset": args.dataset,
                "source_config": args.config,
                "source_split": args.split,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} rows to {output_path}")


if __name__ == "__main__":
    main()