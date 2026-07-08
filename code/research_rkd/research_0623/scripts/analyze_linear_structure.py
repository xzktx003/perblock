#!/usr/bin/env python3
"""Analyze Qwen3.5 structure stats for CALS adaptive quantization."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

WORKSPACE = Path(__file__).resolve().parents[3]
TRANSFORMERS_SRC = WORKSPACE / "research" / "research-20260406" / "third_party" / "transformers_main"
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(WORKSPACE), str(TRANSFORMERS_SRC / "src"), str(SCRIPT_DIR)]

from linear_aware_adaptive import build_analysis, save_analysis  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data01/datasets/Qwen3.5-9B")
    parser.add_argument("--output", default=None)
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()

    import auto_round.autoround as am

    am.is_mllm_model = lambda *_, **__: False

    from transformers import AutoModelForCausalLM

    print(f"Loading {args.model} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True
    )

    analysis = build_analysis(args.model, model, beta=args.beta)
    out = Path(args.output) if args.output else Path(__file__).resolve().parents[1] / "results" / "linear_structure_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_analysis(out, analysis)

    cals_als = analysis["cals_als_selection"]
    print(f"Saved: {out}")
    print(f"Method: {analysis.get('method', 'CALS')}")
    print(
        f"CALS ALS: chain_exit={sum(1 for v in cals_als.values() if v['loss_type']=='chain_exit_norm_cos')}, "
        f"huber={sum(1 for v in cals_als.values() if v['loss_type']=='huber')}, "
        f"mse={sum(1 for v in cals_als.values() if v['loss_type']=='mse')}"
    )


if __name__ == "__main__":
    main()
