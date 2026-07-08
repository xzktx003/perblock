#!/usr/bin/env python3
"""Prepare all calibration datasets needed for the experiment.

1. Re-filter 8B selfgen_gep from existing pool (min 512 tokens after text re-tokenization)
2. Prepare wikitext2 128x512 dataset
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = RESEARCH_ROOT.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from transformers import AutoTokenizer


def refilter_selfgen_gep(
    pool_files: list[str],
    tokenizer_path: str,
    out_file: str,
    min_tokens: int = 512,
    select_size: int = 128,
    sort_by: str = "gep",
):
    """Re-filter pool data: keep only samples with text re-tokenization >= min_tokens."""
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    all_recs = []
    for pf in pool_files:
        with open(pf) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec.setdefault("gep", rec.get("final_gep", 0))
                    rec["source_file"] = Path(pf).stem
                    all_recs.append(rec)

    # Compute text re-tokenization lengths
    valid = []
    for rec in all_recs:
        ids = tok(rec["text"], add_special_tokens=False).input_ids
        rec["retok_len"] = len(ids)
        if len(ids) >= min_tokens:
            valid.append(rec)

    print(f"Pool total: {len(all_recs)}, valid (>= {min_tokens} tokens): {len(valid)}")

    if len(valid) < select_size:
        print(f"WARNING: Only {len(valid)} valid samples, need {select_size}")

    # Sort and select
    if sort_by == "gep":
        valid.sort(key=lambda r: r["gep"], reverse=True)
    elif sort_by == "random":
        random.seed(42)
        random.shuffle(valid)

    selected = valid[:select_size]
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(selected):
            row = {
                "text": rec["text"],
                "gep": rec["gep"],
                "retok_len": rec["retok_len"],
                "source": rec.get("source_file", ""),
                "index": i,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    geps = [r["gep"] for r in selected]
    retoks = [r["retok_len"] for r in selected]
    print(f"Selected {len(selected)} samples:")
    print(f"  GEP: mean={sum(geps)/len(geps):.4f}, min={min(geps):.4f}, max={max(geps):.4f}")
    print(f"  Token len: mean={sum(retoks)/len(retoks):.0f}, min={min(retoks)}, max={max(retoks)}")
    return out_path


def prepare_wikitext2(out_file: str, nsamples: int = 128, min_tokens: int = 512, seed: int = 42):
    """Prepare wikitext2 calibration dataset: 128 segments of >= 512 tokens."""
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

    # Concatenate all text
    all_text = "\n".join([row["text"] for row in ds if row["text"].strip()])

    # Split into paragraphs by double newline
    paragraphs = [p.strip() for p in all_text.split("\n\n") if p.strip() and len(p.strip()) > 200]

    # Write as JSONL
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    random.shuffle(paragraphs)

    # Take enough paragraphs - for wikitext2, individual paragraphs may be short,
    # so we'll concatenate neighboring paragraphs to reach min_tokens
    # Actually, with --concat mode in AutoRound, we just need text content
    # Let's save all paragraphs and let AutoRound's concat handle segmentation
    selected = paragraphs[:nsamples * 4]  # take more than needed, concat will handle

    with out_path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(selected):
            row = {"text": text, "index": i}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wikitext2: wrote {len(selected)} paragraphs to {out_file}")
    return out_path


def main():
    data_root = RESEARCH_ROOT / "data"

    # 1. Re-filter 8B selfgen_gep
    print("=== Re-filtering 8B selfgen_gep ===")
    refilter_selfgen_gep(
        pool_files=[
            str(data_root / "qwen3_8b" / "pool_a_192x512.jsonl"),
            str(data_root / "qwen3_8b" / "pool_b_192x512.jsonl"),
        ],
        tokenizer_path="/data01/home/chenzx/model/Qwen3-8B",
        out_file=str(data_root / "qwen3_8b" / "selfgen_gep_filtered_128x512.jsonl"),
        min_tokens=512,
        select_size=128,
        sort_by="gep",
    )

    # 2. Prepare wikitext2
    print("\n=== Preparing wikitext2 ===")
    prepare_wikitext2(
        out_file=str(data_root / "wikitext2_128x512.jsonl"),
        nsamples=128,
    )


if __name__ == "__main__":
    main()
