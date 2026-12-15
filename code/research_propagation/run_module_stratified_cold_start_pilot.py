#!/usr/bin/env python3
"""Run the module-stratified SCST diagnostic on one visible GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch

from research_propagation import run_streaming_cold_start_pilot as scst
from research_propagation.module_stratified_streaming_transport import collect_module_stratified_proposals


PROTOCOL = "module_stratified_cold_start_pilot_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_cuda(max_cuda_memory_gib: float | None = None) -> str:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("pilot requires CUDA_VISIBLE_DEVICES=0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("pilot requires exactly one visible CUDA device")
    return str(scst.bcrse.require_single_cuda(max_cuda_memory_gib))


def _hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    hashes = scst.source_hashes()
    hashes.update(
        {
            "derivative_runner_sha256": _sha256(Path(__file__).resolve()),
            "module_stratified_core_sha256": _sha256(base / "module_stratified_streaming_transport.py"),
        }
    )
    return hashes


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = scst.PilotConfig(
        model_key="4b",
        anchor=args.anchor,
        source_manifest=args.source_manifest,
        input_manifest=args.input_manifest,
        construction_inputs=args.construction_inputs,
        calibration_inputs=args.calibration_inputs,
        reference_patch=args.reference_patch,
        reference_patch_receipt=args.reference_patch_receipt,
        output=args.output,
        max_cuda_memory_gib=args.max_cuda_memory_gib,
    )
    original_gate = scst.require_single_cuda_device
    original_hashes = scst.verify_protocol_and_core_hashes
    scst.require_single_cuda_device = _single_cuda
    scst.verify_protocol_and_core_hashes = _hashes
    try:
        hooks = scst.PilotHooks(collect_proposals=collect_module_stratified_proposals)
        result = scst.run_pilot(config, hooks)
    finally:
        scst.require_single_cuda_device = original_gate
        scst.verify_protocol_and_core_hashes = original_hashes

    result_path = args.output / "result.json"
    result["parent_protocol"] = result["protocol"]
    result["protocol"] = PROTOCOL
    result["diagnostic_change"] = "near-uniform bounded proposal heaps over seven projection families"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    receipt_path = args.output / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt.update({"protocol": PROTOCOL, "result_sha256": _sha256(result_path)})
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    summary_path = args.output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update({"protocol": PROTOCOL, "result_sha256": _sha256(result_path), "receipt_sha256": _sha256(receipt_path)})
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", required=True)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--construction-inputs", type=Path, required=True)
    p.add_argument("--calibration-inputs", type=Path, required=True)
    p.add_argument("--reference-patch", type=Path, required=True)
    p.add_argument("--reference-patch-receipt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-cuda-memory-gib", type=float, default=76.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    run(parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
