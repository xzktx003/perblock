#!/usr/bin/env python3
"""Quantize an unmodified upstream-style AutoRound reference checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from auto_round import AutoRound


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-gpu-mem-usage", action="store_true")
    parser.add_argument("--disable-opt-rtn", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--force-llm-mode",
        action="store_true",
        help="Treat multimodal checkpoints such as Qwen3.5 as text-only during calibration.",
    )
    parser.add_argument(
        "--format", choices=("auto_round", "auto_gptq"), default="auto_round"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iters == 0 and not args.disable_opt_rtn:
        raise ValueError("pure RTN diagnosis requires --disable-opt-rtn")
    if args.force_llm_mode:
        import auto_round.autoround as autoround_module

        autoround_module.is_mllm_model = lambda *_, **__: False
    args.output_dir.mkdir(parents=True, exist_ok=False)
    autoround = AutoRound(
        args.model,
        scheme=f"W{args.bits}A16",
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        dataset=args.dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.iters,
        batch_size=args.batch_size,
        device_map=args.device_map,
        seed=args.seed,
        low_gpu_mem_usage=args.low_gpu_mem_usage,
        disable_opt_rtn=args.disable_opt_rtn,
        trust_remote_code=args.trust_remote_code,
    )
    _, folders = autoround.quantize_and_save(
        output_dir=str(args.output_dir), format=args.format
    )
    resolved_folders = [str(path) for path in folders] if isinstance(folders, list) else [str(folders)]
    metadata = {
        "purpose": "unmodified upstream-style AutoRound reference",
        "model": args.model,
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": True,
        "dataset": args.dataset,
        "seqlen": args.seqlen,
        "nsamples": args.nsamples,
        "iters": args.iters,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "disable_opt_rtn": args.disable_opt_rtn,
        "low_gpu_mem_usage": args.low_gpu_mem_usage,
        "trust_remote_code": args.trust_remote_code,
        "force_llm_mode": args.force_llm_mode,
        "format": args.format,
        "output_folders": resolved_folders,
    }
    (args.output_dir / "reference_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
