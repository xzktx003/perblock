#!/usr/bin/env python3
"""Quantize a paired GPTQModel-v7 baseline from exported token windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--offload-dir",
        type=Path,
        default=None,
        help="Explicit checkpoint-backed temporary offload directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def load_calibration(path: Path) -> list[dict[str, list[int]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        token_ids = [int(token) for token in row["token_ids"]]
        rows.append(
            {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}
        )
    if not rows:
        raise RuntimeError("calibration file contains no token windows")
    return rows


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from gptqmodel import GPTQModel, QuantizeConfig, __version__
    from transformers import AutoTokenizer

    calibration_path = Path(args.calibration)
    calibration = load_calibration(calibration_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    offload_dir = args.offload_dir.resolve() if args.offload_dir is not None else None
    if offload_dir is not None:
        if offload_dir.exists() and any(offload_dir.iterdir()):
            raise FileExistsError(f"refusing non-empty offload directory: {offload_dir}")
        offload_dir.mkdir(parents=True, exist_ok=True)

    quantize_config_kwargs = {}
    if offload_dir is not None:
        quantize_config_kwargs.update(
            offload_to_disk=True,
            offload_to_disk_path=str(offload_dir),
        )
    quantize_config = QuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        desc_act=True,
        true_sequential=True,
        static_groups=args.group_size != -1,
        **quantize_config_kwargs,
    )
    model = GPTQModel.load(
        args.model,
        quantize_config=quantize_config,
        device_map={"": args.device},
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    quant_log = model.quantize(
        calibration=calibration,
        calibration_concat_size=None,
        calibration_sort=None,
        batch_size=args.batch_size,
        tokenizer=tokenizer,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(
        str(output_dir),
        meta_quantizer=f"research-propagation-gptqmodel:{__version__}",
    )
    offload_cleanup = None
    if offload_dir is not None and offload_dir.is_dir():
        removed_bytes = sum(
            path.stat().st_size for path in offload_dir.rglob("*") if path.is_file()
        )
        shutil.rmtree(offload_dir)
        offload_cleanup = {
            "path": str(offload_dir),
            "removed_bytes": removed_bytes,
            "recoverable": False,
            "reason": "packed checkpoint saved successfully",
        }
    metadata = {
        "model": args.model,
        "calibration": str(calibration_path),
        "calibration_metadata": json.loads(
            calibration_path.with_suffix(calibration_path.suffix + ".meta.json").read_text(
                encoding="utf-8"
            )
        ),
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": True,
        "desc_act": True,
        "true_sequential": True,
        "static_groups": args.group_size != -1,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
        "offload_to_disk": bool(quantize_config.offload_to_disk),
        "offload_dir": str(offload_dir) if offload_dir is not None else None,
        "offload_cleanup": offload_cleanup,
        "gptqmodel_version": __version__,
        "quant_log": quant_log,
    }
    (output_dir / "gptqmodel_v7_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
