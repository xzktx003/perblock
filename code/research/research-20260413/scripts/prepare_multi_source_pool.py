#!/usr/bin/env python3
"""
prepare_multi_source_pool.py — Merge self-generated candidates with
external calibration datasets (WikiText2, GPQA, GSM8K, HumanEval, MMLU)
into a unified candidate cache for HAAC selection.

Reuses preprocessed datasets from earlier experiments where available.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl_texts(path: Path, source_name: str, max_count: int = 256) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            text = d.get("text", "")
            if not text.strip():
                continue
            rows.append({"text": text.strip(), "source": source_name})
            if len(rows) >= max_count:
                break
    return rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selfgen", required=True, help="Self-generated pool JSONL")
    p.add_argument("--external-dir", required=True,
                   help="Directory with external dataset JSONLs (wikitext2.jsonl, gpqa.jsonl, etc.)")
    p.add_argument("--output", required=True, help="Combined candidate cache JSONL")
    p.add_argument("--max-external", type=int, default=256,
                   help="Max samples per external dataset")
    return p.parse_args()


EXTERNAL_NAMES = [
    "wikitext2",
    "gpqa",
    "gsm8k",
    "humaneval",
    "mmlu",
]


def main():
    args = parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext_dir = Path(args.external_dir)

    all_rows = []
    cid = 0

    # Load self-generated
    selfgen = load_jsonl_texts(Path(args.selfgen), "selfgen", max_count=999999)
    for r in selfgen:
        r["candidate_id"] = cid
        cid += 1
    all_rows.extend(selfgen)
    print(f"  selfgen: {len(selfgen)} candidates", flush=True)

    # Load external datasets
    for name in EXTERNAL_NAMES:
        # Try multiple naming conventions
        for suffix in [f"{name}.jsonl", f"{name}_128x512.jsonl", f"{name}_calib.jsonl"]:
            path = ext_dir / suffix
            if path.exists():
                rows = load_jsonl_texts(path, name, args.max_external)
                for r in rows:
                    r["candidate_id"] = cid
                    cid += 1
                all_rows.extend(rows)
                print(f"  {name}: {len(rows)} candidates from {path.name}", flush=True)
                break
        else:
            print(f"  {name}: NOT FOUND in {ext_dir}", flush=True)

    # Deduplicate by text
    seen = set()
    deduped = []
    for r in all_rows:
        if r["text"] not in seen:
            seen.add(r["text"])
            deduped.append(r)
    print(f"  Total: {len(deduped)} unique candidates (deduped from {len(all_rows)})", flush=True)

    with out.open("w", encoding="utf-8") as f:
        for r in deduped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Written to {out}", flush=True)


if __name__ == "__main__":
    main()
