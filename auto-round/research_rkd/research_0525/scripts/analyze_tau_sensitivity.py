#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
PLOT_SCRIPT_DIR = WORKSPACE_ROOT / "research_rkd" / "research_0518" / "scripts"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))
if str(PLOT_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(PLOT_SCRIPT_DIR))


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires an argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source_from_argv() -> None:
    transformers_src = get_argv_value("--transformers-src")
    if not transformers_src:
        return
    from model_utils import enable_transformers_source

    enable_transformers_source(transformers_src)


maybe_enable_transformers_source_from_argv()

from model_utils import load_tokenizer_and_model  # noqa: E402
from plot_output_distributions import (  # noqa: E402
    load_prompts,
    next_token_distribution,
    parse_model_spec,
    unload_model,
)


def compute_overlap(ref_probs: torch.Tensor, cmp_probs: torch.Tensor, topk: int) -> float:
    fp_sorted_indices = torch.argsort(ref_probs, descending=True)
    metric_topk = min(topk, ref_probs.numel())
    fp_metric_indices = fp_sorted_indices[:metric_topk]
    ref_metric_curve = ref_probs[fp_metric_indices].numpy()
    cmp_metric_curve = cmp_probs[fp_metric_indices].numpy()
    ref_tail = float(ref_probs[fp_sorted_indices[metric_topk:]].sum().item()) if metric_topk < ref_probs.numel() else 0.0
    cmp_tail = float(cmp_probs[fp_sorted_indices[metric_topk:]].sum().item()) if metric_topk < cmp_probs.numel() else 0.0
    head_overlap = float(np.minimum(ref_metric_curve, cmp_metric_curve).sum())
    tail_overlap = float(min(ref_tail, cmp_tail))
    return head_overlap + tail_overlap


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep evaluation temperature for overlap metrics.")
    parser.add_argument("--reference-model", required=True)
    parser.add_argument("--compare-model", action="append", required=True)
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--figure-file", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperatures", default="0.25,0.35,0.5,0.65,0.8,1.0")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    args = parser.parse_args()

    prompts = load_prompts(args.prompts_file)
    temperatures = [float(item.strip()) for item in args.temperatures.split(",") if item.strip()]
    dtype = getattr(torch, args.dtype)
    reference_model = parse_model_spec(args.reference_model)
    compare_models = [parse_model_spec(spec) for spec in args.compare_model]

    ref_tokenizer, ref_model = load_tokenizer_and_model(
        model_path=reference_model["path"],
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    payload: dict[str, Any] = {
        "reference_model": reference_model,
        "compare_models": compare_models,
        "temperatures": temperatures,
        "topk": args.topk,
        "aggregate": {},
    }

    plt.figure(figsize=(8.5, 5.2))
    try:
        for model_spec in compare_models:
            overlaps_by_tau: list[float] = []
            tokenizer, model = load_tokenizer_and_model(
                model_path=model_spec["path"],
                dtype=dtype,
                device=args.device,
                trust_remote_code=args.trust_remote_code,
                transformers_src=args.transformers_src,
            )
            try:
                for temperature in temperatures:
                    prompt_overlaps = []
                    for prompt in prompts:
                        ref_probs, _, _ = next_token_distribution(ref_model, ref_tokenizer, prompt["prompt"], temperature)
                        cmp_probs, _, _ = next_token_distribution(model, tokenizer, prompt["prompt"], temperature)
                        prompt_overlaps.append(compute_overlap(ref_probs, cmp_probs, args.topk))
                    overlaps_by_tau.append(sum(prompt_overlaps) / len(prompt_overlaps))
            finally:
                unload_model(model)

            payload["aggregate"][model_spec["name"]] = {
                str(temperature): overlap for temperature, overlap in zip(temperatures, overlaps_by_tau)
            }
            plt.plot(temperatures, overlaps_by_tau, marker="o", linewidth=2.0, label=model_spec["name"])
    finally:
        unload_model(ref_model)

    plt.xlabel("Evaluation temperature tau")
    plt.ylabel("Mean overlap area (probe prompts)")
    plt.title("Overlap metric vs evaluation temperature")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_file = Path(args.out_file)
    figure_file = Path(args.figure_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    figure_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plt.savefig(figure_file, dpi=160)
    plt.close()
    print(f"wrote {out_file}", flush=True)
    print(f"wrote {figure_file}", flush=True)


if __name__ == "__main__":
    main()
