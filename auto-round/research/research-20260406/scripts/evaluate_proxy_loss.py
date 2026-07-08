#!/usr/bin/env python3
"""Proxy validation: compare calibration datasets by GEP scores and effective rank.

Computes per-sample GEP on each calibration dataset and reports aggregate statistics.
This is a fast proxy to validate that GEP-guided data is superior BEFORE running
expensive quantization + benchmark experiments.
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
from model_utils import enable_transformers_source, load_tokenizer_and_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--datasets", required=True, nargs="+",
                   help="name:path pairs, e.g. existing_mix4:path/to/file.jsonl")
    p.add_argument("--out-file", required=True)
    p.add_argument("--max-samples", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def load_calibration_texts(path: str, max_samples: int) -> list[str]:
    """Load texts from JSONL or JSON file."""
    p = Path(path)
    texts = []
    if p.suffix == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    t = row.get("text", "")
                    if t:
                        texts.append(t)
                    if len(texts) >= max_samples:
                        break
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for row in data:
                t = row.get("text", "") if isinstance(row, dict) else str(row)
                if t:
                    texts.append(t)
                if len(texts) >= max_samples:
                    break
    return texts[:max_samples]


def evaluate_dataset_gep(
    model, tokenizer, decoder_layers, texts: list[str],
    max_length: int, device: torch.device,
) -> dict:
    """Compute GEP statistics for a set of texts."""
    import numpy as np

    gep_scores = []
    log_strengths = []
    entropies = []
    losses = []
    all_layer_strengths = []

    for i, text in enumerate(texts):
        enc = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=max_length, add_special_tokens=True)
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] < 4:
            continue

        model.train()
        gep, info = compute_gep(model, input_ids, decoder_layers)
        model.eval()

        gep_scores.append(gep)
        log_strengths.append(info["log_strength"])
        entropies.append(info["normalized_entropy"])
        losses.append(info["loss"])
        all_layer_strengths.append(info["layer_strengths"])

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(texts)}] mean_gep={sum(gep_scores)/len(gep_scores):.4f}")

    # Compute effective rank of layer-strength matrix
    S = np.array(all_layer_strengths)  # (N, L)
    if S.shape[0] > 1:
        # Normalize each row
        row_sums = S.sum(axis=1, keepdims=True)
        row_sums[row_sums < 1e-30] = 1.0
        P = S / row_sums
        # Average distribution
        mean_p = P.mean(axis=0)
        mean_p_safe = mean_p + 1e-30
        mean_p_safe = mean_p_safe / mean_p_safe.sum()
        coverage_entropy = float(-np.sum(mean_p_safe * np.log(mean_p_safe)))
        coverage_entropy_norm = coverage_entropy / np.log(S.shape[1])
        # Effective rank via SVD on the strength matrix
        U, sigma, Vt = np.linalg.svd(S, full_matrices=False)
        sigma_norm = sigma / (sigma.sum() + 1e-30)
        eff_rank_entropy = float(np.exp(-np.sum(sigma_norm * np.log(sigma_norm + 1e-30))))
    else:
        coverage_entropy_norm = 0.0
        eff_rank_entropy = 0.0

    return {
        "num_samples": len(gep_scores),
        "mean_gep": float(np.mean(gep_scores)),
        "std_gep": float(np.std(gep_scores)),
        "median_gep": float(np.median(gep_scores)),
        "min_gep": float(np.min(gep_scores)),
        "max_gep": float(np.max(gep_scores)),
        "mean_log_strength": float(np.mean(log_strengths)),
        "mean_normalized_entropy": float(np.mean(entropies)),
        "mean_loss": float(np.mean(losses)),
        "coverage_entropy_norm": coverage_entropy_norm,
        "effective_rank": eff_rank_entropy,
    }


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model, dtype=dtype, device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    decoder_layers = _locate_decoder_layers(model)
    model.eval()
    device = next(model.parameters()).device

    results = {"model": args.model, "datasets": {}}

    for ds_spec in args.datasets:
        name, path = ds_spec.split(":", 1)
        print(f"\n=== Evaluating {name}: {path} ===")
        t0 = time.time()
        texts = load_calibration_texts(path, args.max_samples)
        print(f"  Loaded {len(texts)} texts")
        stats = evaluate_dataset_gep(model, tokenizer, decoder_layers, texts,
                                     args.max_length, device)
        stats["elapsed_seconds"] = time.time() - t0
        stats["path"] = path
        results["datasets"][name] = stats
        print(f"  mean_gep={stats['mean_gep']:.4f} mean_H_norm={stats['mean_normalized_entropy']:.4f} "
              f"eff_rank={stats['effective_rank']:.2f}")

    # Summary comparison
    print("\n" + "=" * 60)
    print(f"{'Dataset':<25} {'mean_GEP':>10} {'mean_H':>10} {'eff_rank':>10}")
    print("-" * 60)
    for name, stats in results["datasets"].items():
        print(f"{name:<25} {stats['mean_gep']:>10.4f} {stats['mean_normalized_entropy']:>10.4f} "
              f"{stats['effective_rank']:>10.2f}")
    print("=" * 60)

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
