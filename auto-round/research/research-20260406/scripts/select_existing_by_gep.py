#!/usr/bin/env python3
"""Score existing calibration samples by GEP and select the best N.

Combines ALL existing calibration sources, scores each by GEP,
and selects the top-N as the calibration set.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from metric_utils import _locate_decoder_layers, compute_gep
from model_utils import load_tokenizer_and_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--input-files", nargs="+", required=True,
                   help="JSONL files with 'text' field")
    p.add_argument("--out-file", required=True)
    p.add_argument("--select-size", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def load_all_texts(paths: list[str]) -> list[dict]:
    texts = []
    for path in paths:
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    t = row.get("text", "")
                    source = row.get("source", p.stem)
                    if t:
                        texts.append({"text": t, "source": source})
    return texts


def main():
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model, dtype=dtype, device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    decoder_layers = _locate_decoder_layers(model)
    device = next(model.parameters()).device

    # Load all texts
    all_items = load_all_texts(args.input_files)
    print(f"Loaded {len(all_items)} texts from {len(args.input_files)} files", flush=True)

    # Score each by GEP
    scored = []
    t0 = time.time()
    for i, item in enumerate(all_items):
        enc = tokenizer(item["text"], return_tensors="pt", truncation=True,
                        max_length=args.max_length, add_special_tokens=True)
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] < 4:
            continue

        model.train()
        gep, info = compute_gep(model, input_ids, decoder_layers)
        model.eval()

        scored.append({
            "text": item["text"],
            "source": item["source"],
            "gep": gep,
            "log_strength": info["log_strength"],
            "normalized_entropy": info["normalized_entropy"],
            "loss": info["loss"],
        })

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            mean_gep = sum(r["gep"] for r in scored) / len(scored)
            print(f"  [{i+1}/{len(all_items)}] mean_gep={mean_gep:.4f} ({elapsed:.0f}s)", flush=True)

    # Select top-N by GEP
    scored.sort(key=lambda r: r["gep"], reverse=True)
    selected = scored[:args.select_size]

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(selected):
            rec["index"] = i
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sel_gep = [r["gep"] for r in selected]
    print(f"\nSelected {len(selected)}/{len(scored)}:")
    print(f"  GEP: mean={sum(sel_gep)/len(sel_gep):.4f} "
          f"min={min(sel_gep):.4f} max={max(sel_gep):.4f}", flush=True)

    # Source breakdown
    source_counts = {}
    for r in selected:
        src = r["source"]
        source_counts[src] = source_counts.get(src, 0) + 1
    print(f"  Sources: {source_counts}", flush=True)

    # Metadata
    meta = {
        "model": args.model,
        "total_scored": len(scored),
        "selected": len(selected),
        "selected_mean_gep": sum(sel_gep) / len(sel_gep),
        "source_counts": source_counts,
        "elapsed_seconds": time.time() - t0,
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
