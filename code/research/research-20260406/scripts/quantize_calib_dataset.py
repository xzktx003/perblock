#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires a path argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source_from_argv() -> None:
    from model_utils import enable_transformers_source, read_model_type

    transformers_src = get_argv_value("--transformers-src")
    model_path = get_argv_value("--model")

    if not transformers_src and model_path and read_model_type(model_path) == "qwen3_5":
        default_src = RESEARCH_ROOT / "third_party" / "transformers_main"
        if default_src.exists():
            transformers_src = str(default_src)

    enable_transformers_source(transformers_src)


maybe_enable_transformers_source_from_argv()

from auto_round import AutoRound


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a model with a specified local calibration dataset.")
    parser.add_argument("--model", required=True, help="Base model path.")
    parser.add_argument("--dataset", required=True, help="Calibration dataset path.")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    parser.add_argument("--scheme", default="W4A16", help="Quantization scheme.")
    parser.add_argument("--seqlen", type=int, default=512, help="Calibration sequence length.")
    parser.add_argument("--nsamples", type=int, default=128, help="Calibration sample count.")
    parser.add_argument("--iters", type=int, default=200, help="Optimization iterations.")
    parser.add_argument("--batch-size", type=int, default=8, help="Calibration batch size.")
    parser.add_argument("--device-map", default="0", help="Device map passed to AutoRound.")
    parser.add_argument(
        "--concat",
        action="store_true",
        help="Concatenate shorter local samples into fixed-length sequences before quantization.",
    )
    parser.add_argument(
        "--format",
        default="auto_round",
        help="Output format passed to AutoRound quantize_and_save.",
    )
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used when the installed version lacks model support.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for AutoRound (default: 42).")
    parser.add_argument("--enable-adam", action="store_true", help="Enable Adam optimizer.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 1.0/iters).")
    parser.add_argument("--gradient-accumulate-steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--nblocks", type=int, default=1, help="Number of blocks to quantize together.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = f"{args.dataset}:concat={'true' if args.concat else 'false'}"
    extra_kwargs = {}
    if args.lr is not None:
        extra_kwargs["lr"] = args.lr
    autoround = AutoRound(
        args.model,
        scheme=args.scheme,
        dataset=dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.iters,
        batch_size=args.batch_size,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
        enable_adam=args.enable_adam,
        gradient_accumulate_steps=args.gradient_accumulate_steps,
        nblocks=args.nblocks,
        **extra_kwargs,
    )
    autoround.quantize_and_save(output_dir=args.output_dir, format=args.format)


if __name__ == "__main__":
    main()