#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter a self-bootstrap warmup pool with teacher-free anti-collapse metrics.")
    parser.add_argument("--input-file", required=True, help="Input warmup JSONL.")
    parser.add_argument("--out-file", required=True, help="Filtered warmup JSONL.")
    parser.add_argument("--top-k", type=int, default=32, help="Number of warmup sequences to keep.")
    parser.add_argument("--rep-weight", type=float, default=1.0, help="Weight applied to lexical repetition ratio.")
    parser.add_argument("--punct-weight", type=float, default=0.5, help="Weight applied to punctuation ratio.")
    parser.add_argument("--run-weight", type=float, default=0.05, help="Weight applied to consecutive token run length.")
    return parser.parse_args()


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def repetition_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return float(1.0 - len(set(tokens)) / len(tokens))


def distinct2(tokens: list[str]) -> float:
    if len(tokens) < 2:
        return 0.0
    grams = [tuple(tokens[index : index + 2]) for index in range(len(tokens) - 1)]
    return float(len(set(grams)) / len(grams)) if grams else 0.0


def punctuation_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    punct_count = sum(1 for token in tokens if not token.isalnum())
    return float(punct_count / len(tokens))


def max_run_length(tokens: list[str]) -> int:
    if not tokens:
        return 0
    best = 1
    current = 1
    for index in range(1, len(tokens)):
        if tokens[index] == tokens[index - 1]:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def score_row(text: str, rep_weight: float, punct_weight: float, run_weight: float) -> dict[str, float]:
    tokens = tokenize(text)
    rep = repetition_ratio(tokens)
    d2 = distinct2(tokens)
    punct = punctuation_ratio(tokens)
    run = max_run_length(tokens)
    score = d2 - rep_weight * rep - punct_weight * punct - run_weight * math.log1p(run)
    return {
        "lexical_repetition_ratio": float(rep),
        "distinct2": float(d2),
        "punctuation_ratio": float(punct),
        "max_run_length": float(run),
        "anchor_quality_score": float(score),
    }


def main() -> None:
    args = parse_args()
    input_file = Path(args.input_file)
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl_rows(input_file)
    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        text = str(row.get("text", ""))
        metrics = score_row(
            text=text,
            rep_weight=args.rep_weight,
            punct_weight=args.punct_weight,
            run_weight=args.run_weight,
        )
        enriched = dict(row)
        enriched.update(metrics)
        scored_rows.append(enriched)

    scored_rows.sort(key=lambda row: row["anchor_quality_score"], reverse=True)
    selected_rows = scored_rows[: args.top_k]

    with out_file.open("w", encoding="utf-8") as handle:
        for row in selected_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "input_file": str(input_file),
        "top_k": len(selected_rows),
        "rep_weight": args.rep_weight,
        "punct_weight": args.punct_weight,
        "run_weight": args.run_weight,
        "mean_anchor_quality_score": sum(row["anchor_quality_score"] for row in selected_rows) / max(len(selected_rows), 1),
        "mean_repetition_ratio": sum(row["lexical_repetition_ratio"] for row in selected_rows) / max(len(selected_rows), 1),
        "mean_distinct2": sum(row["distinct2"] for row in selected_rows) / max(len(selected_rows), 1),
        "selected_preview": [
            {
                "index": int(row.get("index", idx)),
                "anchor_quality_score": float(row["anchor_quality_score"]),
                "lexical_repetition_ratio": float(row["lexical_repetition_ratio"]),
                "distinct2": float(row["distinct2"]),
                "text": str(row.get("text", ""))[:200],
            }
            for idx, row in enumerate(selected_rows[:8])
        ],
    }
    out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()