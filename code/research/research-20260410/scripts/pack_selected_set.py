#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import enable_transformers_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack selected calibration samples into fixed-length windows.")
    parser.add_argument("--model", required=True, help="Model path used to load the tokenizer.")
    parser.add_argument("--selected-file", required=True, help="Selected JSONL file from build_pwrgc_set.py.")
    parser.add_argument("--out-file", required=True, help="Output JSONL with packed windows.")
    parser.add_argument("--nwindows", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument(
        "--safety-margin",
        type=int,
        default=32,
        help="Extra tokens per packed window to survive decode/re-tokenize shrinkage.",
    )
    parser.add_argument("--sort-by", default="quality_score", choices=["quality_score", "length_utilization", "token_count", "none"])
    parser.add_argument(
        "--insert-eos-between-texts",
        action="store_true",
        help="Insert one EOS token between packed samples to preserve boundaries and recover a small token budget.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--search-order-seeds",
        type=int,
        default=0,
        help="Try shuffled text orders from seed=0..N-1 and keep the one with the highest AutoRound-valid window count.",
    )
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def load_selected_rows(path: Path, sort_key: str) -> list[dict]:
    rows = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    if sort_key != "none":
        rows.sort(key=lambda item: item.get(sort_key, 0), reverse=True)
    return rows


def build_windows(
    tokenizer,
    texts: list[str],
    seqlen: int,
    nwindows: int,
    safety_margin: int,
    insert_eos_between_texts: bool,
) -> list[str]:
    all_tokens: list[int] = []
    eos_token_id = tokenizer.eos_token_id
    for text in texts:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            continue
        all_tokens.extend(token_ids)
        if insert_eos_between_texts and eos_token_id is not None:
            all_tokens.append(int(eos_token_id))

    pack_len = seqlen + max(safety_margin, 0)
    total_tokens = len(all_tokens)
    max_windows = total_tokens // pack_len
    actual_windows = min(nwindows, max_windows)
    print(
        f"  Total tokens={total_tokens}, pack_len={pack_len}, max_windows={max_windows}, using={actual_windows}",
        flush=True,
    )
    if actual_windows < nwindows:
        print(f"  WARNING: only {actual_windows} windows available, requested {nwindows}", flush=True)

    windows: list[str] = []
    for index in range(actual_windows):
        start = index * pack_len
        window_ids = all_tokens[start:start + pack_len]
        windows.append(tokenizer.decode(window_ids, skip_special_tokens=False))
    return windows


def autoround_filter_passes(tokenizer, text: str, seqlen: int) -> bool:
    text = text.rstrip().rstrip("\n")
    example = tokenizer(text, truncation=True, max_length=seqlen)
    input_ids = example["input_ids"]
    if len(input_ids) < seqlen:
        return False
    input_ids = input_ids[:seqlen]
    if len(input_ids) > 1 and input_ids.count(input_ids[-1]) > seqlen // 2:
        return False
    return True


def count_autoround_valid_windows(tokenizer, windows: list[str], seqlen: int) -> int:
    return sum(1 for text in windows if autoround_filter_passes(tokenizer, text, seqlen))


def main() -> None:
    args = parse_args()
    enable_transformers_source(args.transformers_src)

    from transformers import AutoTokenizer

    print(f"Loading tokenizer from {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    rows = load_selected_rows(Path(args.selected_file), args.sort_by)
    if args.sort_by == "none":
        random.Random(args.seed).shuffle(rows)
    texts = [str(row["text"]) for row in rows]
    print(f"Loaded {len(texts)} selected texts.", flush=True)

    candidate_orders: list[tuple[str, list[str]]] = [("base", texts)]
    if args.search_order_seeds > 0:
        for seed in range(args.search_order_seeds):
            shuffled = list(texts)
            random.Random(seed).shuffle(shuffled)
            candidate_orders.append((f"seed={seed}", shuffled))

    best_label = "base"
    best_windows: list[str] = []
    best_valid = -1
    for label, candidate_texts in candidate_orders:
        windows = build_windows(
            tokenizer,
            candidate_texts,
            args.seqlen,
            args.nwindows,
            args.safety_margin,
            args.insert_eos_between_texts,
        )
        valid = count_autoround_valid_windows(tokenizer, windows, args.seqlen)
        print(f"  AutoRound proxy valid windows for {label}: {valid}/{len(windows)}", flush=True)
        if valid > best_valid:
            best_label = label
            best_windows = windows
            best_valid = valid
        if valid >= args.nwindows:
            break

    windows = best_windows
    print(f"Using order {best_label} with AutoRound proxy valid={best_valid}/{len(windows)}", flush=True)

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, text in enumerate(windows):
            handle.write(json.dumps({"index": index, "text": text}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(windows)} packed windows to {out_path}", flush=True)


if __name__ == "__main__":
    main()