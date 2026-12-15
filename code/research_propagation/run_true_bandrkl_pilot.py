#!/usr/bin/env python3
"""Plan or run the true teacher-logit Band-RKL block-28 pilot.

The default commands are CPU-only and write provenance.  ``train`` and
``train-pair`` are the only commands that launch the heavy GPU quantizer path.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from typing import Literal

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.opqdq_pilot_utils import CONTROL_ARMS  # noqa: E402
from research_propagation.true_bandrkl_pilot_utils import (  # noqa: E402
    TrueBandRKLPilotConfig,
    arm_dataset,
    arm_output_dir,
    build_provenance,
    build_quantize_command,
    require_single_visible_gpu,
    validate_true_bandrkl_config,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("preflight", "write-manifest", "print-commands", "train", "train-pair"),
    )
    parser.add_argument("--source-model", default=TrueBandRKLPilotConfig.source_model)
    parser.add_argument("--opqdq-data-root", default=TrueBandRKLPilotConfig.opqdq_data_root)
    parser.add_argument("--output-root", default=TrueBandRKLPilotConfig.output_root)
    parser.add_argument("--block", type=int, default=28)
    parser.add_argument("--nsamples", type=int, default=16)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--lambda-fwd-kl", type=float, default=0.1)
    parser.add_argument("--lambda-margin", type=float, default=0.0)
    parser.add_argument("--num-positions", type=int, default=32)
    parser.add_argument("--export-format", default="auto_gptq")
    parser.add_argument("--arm", choices=CONTROL_ARMS, default="policy")
    parser.add_argument("--no-trust-remote-code", action="store_true")
    parser.add_argument("--no-low-gpu-mem-usage", action="store_true")
    parser.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="Only for protocol review before OPQDQ policy/static JSONL files exist.",
    )
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> TrueBandRKLPilotConfig:
    return TrueBandRKLPilotConfig(
        source_model=args.source_model,
        opqdq_data_root=args.opqdq_data_root,
        output_root=args.output_root,
        block=args.block,
        nsamples=args.nsamples,
        seqlen=args.seqlen,
        iters=args.iters,
        batch_size=args.batch_size,
        seed=args.seed,
        topk=args.topk,
        temperature=args.temperature,
        lambda_fwd_kl=args.lambda_fwd_kl,
        lambda_margin=args.lambda_margin,
        num_positions=args.num_positions,
        export_format=args.export_format,
        trust_remote_code=not args.no_trust_remote_code,
        low_gpu_mem_usage=not args.no_low_gpu_mem_usage,
    )


def preflight(config: TrueBandRKLPilotConfig, *, allow_missing_data: bool) -> dict[str, object]:
    validate_true_bandrkl_config(config)
    missing = [
        str(arm_dataset(config, arm))
        for arm in CONTROL_ARMS
        if not arm_dataset(config, arm).is_file()
    ]
    if missing and not allow_missing_data:
        raise FileNotFoundError(
            "missing policy/static OPQDQ data; run OPQDQ make-data or pass "
            f"--allow-missing-data for protocol review only: {missing}"
        )
    return {
        "status": "ok",
        "config": asdict(config),
        "missing_data": missing,
        "policy_command": build_quantize_command(config, "policy"),
        "static_command": build_quantize_command(config, "static"),
        "gradient_statement": build_provenance(
            config, "policy", visible_gpu=None
        )["gradient_statement"],
        "note": "preflight does not import AutoRound, load weights, or touch CUDA",
    }


def write_manifest(config: TrueBandRKLPilotConfig, *, visible_gpu: str | None = None) -> dict[str, object]:
    validate_true_bandrkl_config(config)
    payload = {
        "status": "planned",
        "policy": build_provenance(config, "policy", visible_gpu=visible_gpu),
        "static": build_provenance(config, "static", visible_gpu=visible_gpu),
    }
    target = Path(config.output_root) / "true_bandrkl_manifest.json"
    write_json(target, payload)
    return {"status": "ok", "manifest": str(target), "payload": payload}


def train_arm(config: TrueBandRKLPilotConfig, arm: Literal["policy", "static"]) -> dict[str, object]:
    visible_gpu = require_single_visible_gpu()
    command = build_quantize_command(config, arm)
    source_model = Path(config.source_model)
    if not source_model.is_dir():
        raise FileNotFoundError(
            f"source model directory does not exist: {source_model}; "
            "pass --source-model with the local model path"
        )
    if not arm_dataset(config, arm).is_file():
        raise FileNotFoundError(f"missing dataset for {arm}: {arm_dataset(config, arm)}")
    out_dir = arm_output_dir(config, arm)
    if out_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing {arm} checkpoint directory: {out_dir}"
        )
    write_json(
        Path(config.output_root) / f"{arm}_true_bandrkl_provenance.json",
        build_provenance(config, arm, visible_gpu=visible_gpu, command=command),
    )
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{arm} Band-RKL training failed with exit code {completed.returncode}")
    if not (out_dir / "config.json").is_file():
        raise RuntimeError(f"{arm} Band-RKL training produced no checkpoint config: {out_dir}")
    return {"status": "ok", "arm": arm, "output_dir": str(out_dir), "returncode": completed.returncode}


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    if args.command == "preflight":
        result = preflight(config, allow_missing_data=args.allow_missing_data)
    elif args.command == "write-manifest":
        result = write_manifest(config)
    elif args.command == "print-commands":
        result = {
            "policy": build_quantize_command(config, "policy"),
            "static": build_quantize_command(config, "static"),
        }
    elif args.command == "train":
        result = train_arm(config, args.arm)  # type: ignore[arg-type]
    else:
        results = []
        for arm in CONTROL_ARMS:
            results.append(train_arm(replace(config), arm))  # type: ignore[arg-type]
        result = {"status": "ok", "arms": results}
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
