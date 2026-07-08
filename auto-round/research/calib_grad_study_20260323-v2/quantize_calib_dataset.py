#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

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
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = f"{args.dataset}:concat=True"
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
    )
    autoround.quantize_and_save(output_dir=args.output_dir, format="auto_round")


if __name__ == "__main__":
    main()