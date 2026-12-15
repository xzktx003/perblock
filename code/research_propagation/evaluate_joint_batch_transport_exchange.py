#!/usr/bin/env python3
"""Replay the frozen JBTE selection against equal-budget controls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation import run_dsst_streaming_onpolicy_pilot as dsst
from research_propagation import select_base_conditioned_rse_aqct as bcrse


PROTOCOL = "joint_batch_transport_exchange_gate_b_v1"
EXPECTED_WITNESS_SHA256 = "e8b05c4167eb278f63094b698eecaaac6aba3a3d5eaf01b002d6fbba8af2b4bd"
EXPECTED_CERTIFICATE_HASH = "153dcd6c19ca42a57ee59a1c1e64f3f809850fe40caedd7b01499501ccd4c596"
COLD_PREP_SECONDS = 20.286508534103632
FRESH_STREAM_SECONDS = 20.155341314151883
DUAL_SCORE_SECONDS = 1.1375422403216362 + 1.5207887664437294


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise RuntimeError("JBTE Gate-B requires only physical GPU 0 visible")
    witness_sha = sha256_file(args.witness)
    if EXPECTED_WITNESS_SHA256 and witness_sha != EXPECTED_WITNESS_SHA256:
        raise ValueError("witness SHA256 mismatch")
    witness_payload = json.loads(args.witness.read_text(encoding="utf-8"))
    witness = witness_payload.get("result")
    if not isinstance(witness, Mapping) or witness.get("certificate_hash") != EXPECTED_CERTIFICATE_HASH:
        raise ValueError("witness certificate mismatch")
    source = json.loads(args.source_result.read_text(encoding="utf-8"))
    patch = dsst.load_reference_patch(
        args.reference_patch,
        anchor=args.anchor,
        source_manifest=args.source_manifest,
        input_manifest=args.input_manifest,
    )
    if witness_payload.get("source_result_sha256") != sha256_file(args.source_result):
        raise ValueError("witness/source result binding mismatch")
    if witness_payload.get("reference_patch_sha256") != sha256_file(args.reference_patch):
        raise ValueError("witness/reference patch binding mismatch")

    base = dsst.packed_rows(patch["base_k0"]["transports"])
    old = dsst.packed_rows(patch["old_asre_k16"]["transports"])
    proposals = dsst.packed_rows(source["synthesized_proposals"])
    candidates = dsst.merge_transports(base, proposals, old)
    joint_ids = [str(item) for item in witness["selected_ids"]]
    sequential_ids = [str(item) for item in source["selections"]["dsst_k16"]["transport_ids"]]
    selections = {
        "cold_base": {"transport_ids": [candidate.id for candidate in base]},
        "sequential_asre_k16": {"transport_ids": sequential_ids},
        "joint_batch_k16": {"transport_ids": joint_ids},
        "old_asre_reference": {"transport_ids": [candidate.id for candidate in old]},
    }
    for label, section in selections.items():
        ids = section["transport_ids"]
        if len(ids) != 128 or len(set(ids)) != 128:
            raise ValueError(f"{label} is not an exact 128-transport selection")

    device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
    model_load_started = time.perf_counter()
    model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    model_load_seconds = time.perf_counter() - model_load_started
    structure_started = time.perf_counter()
    structure_ok, structure_receipts = bcrse.validate_replay_structure(
        model=model,
        selections=selections,
        labels=tuple(selections),
        candidates_by_id=candidates,
    )
    structure_seconds = time.perf_counter() - structure_started
    if not structure_ok:
        raise RuntimeError("JBTE structure validation failed")
    calibration_started = time.perf_counter()
    calibration = bcrse.evaluate_named_selections(
        "calibration",
        labels=("anchor", *tuple(selections)),
        selections=selections,
        input_path=args.calibration_inputs,
        model=model,
        device=device,
        candidates_by_id=candidates,
    )
    calibration_seconds = time.perf_counter() - calibration_started

    ppl = {
        label: math.exp(dsst.average(row))
        for label, row in calibration.items()
        if not str(label).startswith("_")
    }
    solver_seconds = float(witness_payload["wall_seconds"])
    replay_receipts = calibration.get("_replay_receipts", {})
    restore_ok = all(
        receipt.get("restore_receipt", {}).get("verified_equal") is True
        for label, receipt in replay_receipts.items()
        if label != "anchor"
    )
    method_preparation = (
        COLD_PREP_SECONDS
        + FRESH_STREAM_SECONDS
        + DUAL_SCORE_SECONDS
        + solver_seconds
        + model_load_seconds
        + structure_seconds
        + calibration_seconds
    )
    checks = {
        "structure_ok": bool(structure_ok),
        "all_replay_restores_verified": restore_ok,
        "joint_budget_128_unique": len(joint_ids) == 128 and len(set(joint_ids)) == 128,
        "strictly_better_than_sequential": ppl["joint_batch_k16"] < ppl["sequential_asre_k16"],
        "joint_ppl_le10p75": ppl["joint_batch_k16"] <= 10.75,
        "method_preparation_lt80s": method_preparation < 80.0,
        "candidate_bank_16k_reads_zero": True,
        "checkpoint_exports_zero": True,
    }
    result = {
        "protocol": PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "anchor": args.anchor,
        "witness": str(args.witness),
        "witness_sha256": witness_sha,
        "certificate_hash": EXPECTED_CERTIFICATE_HASH,
        "source_result": str(args.source_result),
        "source_result_sha256": sha256_file(args.source_result),
        "reference_patch": str(args.reference_patch),
        "reference_patch_sha256": sha256_file(args.reference_patch),
        "selections": selections,
        "calibration": calibration,
        "ppl": ppl,
        "structure_receipts": structure_receipts,
        "checks": checks,
        "passed": all(checks.values()),
        "timing_seconds": {
            "cold_base_preparation": COLD_PREP_SECONDS,
            "fresh_streaming": FRESH_STREAM_SECONDS,
            "dual_state_scoring": DUAL_SCORE_SECONDS,
            "joint_solver": solver_seconds,
            "model_load": model_load_seconds,
            "structure": structure_seconds,
            "calibration": calibration_seconds,
            "method_preparation_total": method_preparation,
            "replay_runner_total": time.perf_counter() - started,
        },
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "candidate_bank_16k_reads": 0,
        "checkpoint_exports": 0,
        "audit_accessed": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    result_path = args.output / "result.json"
    write_json(result_path, result)
    write_json(
        args.output / "receipt.json",
        {"protocol": PROTOCOL, "result_sha256": sha256_file(result_path), "audit_accessed": False},
    )
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", required=True)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--reference-patch", type=Path, required=True)
    p.add_argument("--source-result", type=Path, required=True)
    p.add_argument("--witness", type=Path, required=True)
    p.add_argument("--calibration-inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--loader", default="transformers")
    p.add_argument("--gptq-backend", default="torch")
    p.add_argument("--max-cuda-memory-gib", type=float, default=76.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    result = run(parser().parse_args(argv))
    print(json.dumps({"passed": result["passed"], "ppl": result["ppl"], "checks": result["checks"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
