#!/usr/bin/env python3
"""Merge multiple JSONL candidate files and select top-N by GEP score."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True, help="Input JSONL files")
    p.add_argument("--out-file", required=True, help="Output JSONL")
    p.add_argument("--select-size", type=int, default=128)
    p.add_argument("--sort-key", default="final_gep",
                   help="JSON key to sort by (final_gep or gep)")
    return p.parse_args()


def main():
    args = parse_args()
    all_records = []
    for path in args.inputs:
        p = Path(path)
        if not p.exists():
            print(f"WARNING: {path} not found, skipping")
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    all_records.append(rec)
        print(f"Loaded {len(all_records)} total from {path}")

    # Determine sort key
    sort_key = args.sort_key
    if all_records and sort_key not in all_records[0]:
        # Try alternative keys
        for alt in ["gep", "final_gep", "mean_gep"]:
            if alt in all_records[0]:
                sort_key = alt
                break

    print(f"Sorting {len(all_records)} records by '{sort_key}'")
    all_records.sort(key=lambda r: r.get(sort_key, 0), reverse=True)

    selected = all_records[:args.select_size]
    rejected = all_records[args.select_size:]

    # Write
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(selected):
            rec["index"] = i  # reindex
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sel_scores = [r.get(sort_key, 0) for r in selected]
    rej_scores = [r.get(sort_key, 0) for r in rejected] if rejected else [0]

    print(f"\nSelected {len(selected)} / {len(all_records)}")
    print(f"  Selected {sort_key}: mean={sum(sel_scores)/len(sel_scores):.4f} "
          f"min={min(sel_scores):.4f} max={max(sel_scores):.4f}")
    if rejected:
        print(f"  Rejected {sort_key}: mean={sum(rej_scores)/len(rej_scores):.4f}")

    # Write metadata
    meta = {
        "inputs": args.inputs,
        "total_candidates": len(all_records),
        "selected": len(selected),
        "sort_key": sort_key,
        "selected_mean": sum(sel_scores) / len(sel_scores),
        "selected_min": min(sel_scores),
        "selected_max": max(sel_scores),
        "pool_mean": sum(r.get(sort_key, 0) for r in all_records) / len(all_records),
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
