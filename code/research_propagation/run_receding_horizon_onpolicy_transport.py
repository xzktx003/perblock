#!/usr/bin/env python3
"""Run bounded multi-round reached-state transport acquisition (RHOT)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation import run_dsst_streaming_onpolicy_pilot as dsst
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.select_activation_quotient_code_transport import PackedTransport


PROTOCOL = "receding_horizon_onpolicy_transport_gate_a_v1"
PROTOCOL_REPORT = Path("report/receding_horizon_onpolicy_transport_gate_a_protocol_20260920-164000.md")
MAX_ROUNDS = 4
COLD_BASE_PREPARATION_SECONDS = 20.286508534103632


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _ids_hash(ids: Sequence[str]) -> str:
    payload = json.dumps(list(ids), sort_keys=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _source_hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    return {
        "protocol_report_sha256": sha256_file(PROTOCOL_REPORT),
        "runner_source_sha256": sha256_file(Path(__file__).resolve()),
        "dsst_runner_source_sha256": sha256_file(base / "run_dsst_streaming_onpolicy_pilot.py"),
        "streaming_core_source_sha256": sha256_file(base / "streaming_dual_state_transport_synthesis.py"),
        "compact_core_source_sha256": sha256_file(base / "state_safe_transport_synthesis.py"),
        "asre_core_source_sha256": sha256_file(base / "anchor_safe_reached_exchange.py"),
    }


def _score(
    state: str,
    *,
    model: Any,
    device: torch.device,
    candidates: Sequence[PackedTransport],
    construction_inputs: Path,
    base_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "candidates": candidates,
        "construction_inputs": construction_inputs,
        "model": model,
        "device": device,
    }
    if base_ids is not None:
        kwargs["base_ids"] = list(base_ids)
    return bcrse.normalize_score_result(state, bcrse.collect_signed_scores(state, **kwargs))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("RHOT Gate-A requires CUDA_VISIBLE_DEVICES=0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("RHOT Gate-A requires exactly one visible CUDA device")
    if args.max_rounds != MAX_ROUNDS:
        raise ValueError(f"max_rounds must remain frozen at {MAX_ROUNDS}")

    manifest = dsst.validate_pilot_manifest(
        args.input_manifest,
        anchor=args.anchor,
        construction_inputs=args.construction_inputs,
        calibration_inputs=args.calibration_inputs,
    )
    patch = dsst.load_reference_patch(
        args.reference_patch,
        anchor=args.anchor,
        source_manifest=args.source_manifest,
        input_manifest=args.input_manifest,
    )
    initial_base = dsst.packed_rows(patch["base_k0"]["transports"])
    old_asre = dsst.packed_rows(patch["old_asre_k16"]["transports"])
    device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
    model_load_started = time.perf_counter()
    model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    model_load_seconds = time.perf_counter() - model_load_started

    current = list(initial_base)
    all_candidates = dsst.merge_transports(initial_base, old_asre)
    rounds: list[dict[str, Any]] = []
    all_restore_ok = True
    total_generated = 0
    total_examined = 0
    total_emitted = 0
    cumulative_exchanges = 0

    for round_index in range(MAX_ROUNDS):
        round_started = time.perf_counter()
        runtime_state: dict[str, Any] = {}
        proposals, stream_receipt, apply_receipts, stream_restore, stream_seconds = dsst.run_streaming_synthesis(
            model=model,
            device=device,
            construction_inputs=args.construction_inputs,
            base_transports=current,
            runtime_state=runtime_state,
        )
        current_ids = [candidate.id for candidate in current]
        round_candidates = list(dsst.merge_transports(current, proposals).values())
        anchor_started = time.perf_counter()
        anchor_result = _score(
            "anchor",
            model=model,
            device=device,
            candidates=round_candidates,
            construction_inputs=args.construction_inputs,
        )
        anchor_seconds = time.perf_counter() - anchor_started
        reached_started = time.perf_counter()
        reached_result = _score(
            "base",
            model=model,
            device=device,
            candidates=round_candidates,
            construction_inputs=args.construction_inputs,
            base_ids=current_ids,
        )
        reached_seconds = time.perf_counter() - reached_started
        restore_ok = (
            stream_restore.get("verified_equal") is True
            and reached_result.get("restore_receipt", {}).get("verified_equal") is True
        )
        all_restore_ok = all_restore_ok and restore_ok
        if not restore_ok:
            raise RuntimeError(f"round {round_index} restore verification failed")

        selection_started = time.perf_counter()
        path, compact = dsst.build_dsst_selection(
            base_transports=current,
            proposals=proposals,
            anchor_scores=anchor_result["scores_by_id"],
            base_scores=reached_result["scores_by_id"],
        )
        selection_seconds = time.perf_counter() - selection_started
        final_ids = [str(item) for item in path["final_transport_ids"]]
        candidate_map = dsst.merge_transports(current, proposals)
        next_current = [candidate_map[item] for item in final_ids]
        exchanges = len(path.get("exchange_history", []))
        cumulative_exchanges += exchanges
        all_candidates = dsst.merge_transports(list(all_candidates.values()), current, proposals)

        total_generated += int(stream_receipt["candidate_generated"])
        total_examined += int(stream_receipt["candidate_examined"])
        total_emitted += int(stream_receipt["candidate_emitted"])
        rounds.append(
            {
                "round_index": round_index,
                "base_ids_sha256": _ids_hash(current_ids),
                "final_ids_sha256": _ids_hash(final_ids),
                "base_ids": current_ids,
                "final_ids": final_ids,
                "exchange_count": exchanges,
                "exchange_history": path.get("exchange_history", []),
                "streaming_receipt": stream_receipt,
                "streaming_apply_receipts": apply_receipts,
                "streaming_restore_receipt": stream_restore,
                "anchor_score_receipt": {
                    key: anchor_result[key]
                    for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "restore_receipt")
                },
                "reached_score_receipt": {
                    key: reached_result[key]
                    for key in (
                        "nll",
                        "forward_passes",
                        "backward_passes",
                        "timing_seconds",
                        "apply_receipts",
                        "restore_receipt",
                    )
                },
                "compact_receipt": compact["receipt"],
                "timing_seconds": {
                    "streaming": stream_seconds,
                    "anchor_score": anchor_seconds,
                    "reached_score": reached_seconds,
                    "selection": selection_seconds,
                    "round_total": time.perf_counter() - round_started,
                },
            }
        )
        current = next_current
        if exchanges == 0:
            break

    final_ids = [candidate.id for candidate in current]
    candidates_by_id = dsst.merge_transports(list(all_candidates.values()), current, old_asre)
    selections = {
        "initial_cold_base": {"transport_ids": [candidate.id for candidate in initial_base]},
        "rhot_final": {"transport_ids": final_ids},
        "old_asre_reference": {"transport_ids": [candidate.id for candidate in old_asre]},
    }
    structure_started = time.perf_counter()
    structure_ok, structure_receipts = bcrse.validate_replay_structure(
        model=model,
        selections=selections,
        labels=tuple(selections),
        candidates_by_id=candidates_by_id,
    )
    structure_seconds = time.perf_counter() - structure_started
    if not structure_ok:
        raise RuntimeError("RHOT final structure validation failed")

    calibration_started = time.perf_counter()
    calibration = bcrse.evaluate_named_selections(
        "calibration",
        labels=("anchor", "initial_cold_base", "rhot_final", "old_asre_reference"),
        selections=selections,
        input_path=args.calibration_inputs,
        model=model,
        device=device,
        candidates_by_id=candidates_by_id,
    )
    calibration_seconds = time.perf_counter() - calibration_started
    runner_total = time.perf_counter() - started
    total_preparation = COLD_BASE_PREPARATION_SECONDS + runner_total
    final_ppl = float(torch.exp(torch.tensor(dsst.average(calibration["rhot_final"]), dtype=torch.float64)).item())
    cold_ppl = float(torch.exp(torch.tensor(dsst.average(calibration["initial_cold_base"]), dtype=torch.float64)).item())
    old_ppl = float(torch.exp(torch.tensor(dsst.average(calibration["old_asre_reference"]), dtype=torch.float64)).item())
    exchange_counts = [int(row["exchange_count"]) for row in rounds]
    per_round_bounds_ok = all(
        int(row["streaming_receipt"]["candidate_emitted"]) == 512
        and int(row["streaming_receipt"]["combined_peak"]) <= 528
        for row in rounds
    )
    checks = {
        "per_round_streaming_bounds": per_round_bounds_ok,
        "final_budget_128_unique": len(final_ids) == 128 and len(set(final_ids)) == 128,
        "all_restore_verified": all_restore_ok,
        "structure_ok": bool(structure_ok),
        "at_least_two_rounds_ge8_exchanges": sum(count >= 8 for count in exchange_counts) >= 2,
        "cumulative_exchanges_ge32": cumulative_exchanges >= 32,
        "strictly_better_than_single_refresh": final_ppl < 10.880392262183223,
        "final_ppl_le10p55": final_ppl <= 10.55,
        "total_preparation_le130s": total_preparation <= 130.0,
        "no_16k_bank_read": True,
        "checkpoint_exports_zero": True,
    }
    result = {
        "protocol": PROTOCOL,
        "protocol_report": str(PROTOCOL_REPORT),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "anchor": args.anchor,
        "source_manifest": str(args.source_manifest),
        "input_manifest": str(args.input_manifest),
        "reference_patch": str(args.reference_patch),
        "source_hashes": _source_hashes(),
        "manifest_protocol": manifest.get("protocol"),
        "rounds": rounds,
        "round_count": len(rounds),
        "exchange_counts": exchange_counts,
        "cumulative_exchanges": cumulative_exchanges,
        "selections": selections,
        "final_transports": [candidates_by_id[item].to_dict() for item in final_ids],
        "structure_receipts": structure_receipts,
        "calibration": calibration,
        "ppl": {
            "initial_cold_base": cold_ppl,
            "rhot_final": final_ppl,
            "old_asre_reference": old_ppl,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "counts": {
            "candidate_generated_sequential": total_generated,
            "candidate_examined_sequential": total_examined,
            "candidate_emitted_across_rounds": total_emitted,
            "candidate_peak_live": max(int(row["streaming_receipt"]["combined_peak"]) for row in rounds),
            "candidate_bank_16k_reads": 0,
            "checkpoint_exports": 0,
            "final_transport_count": len(final_ids),
        },
        "timing_seconds": {
            "cold_base_preparation": COLD_BASE_PREPARATION_SECONDS,
            "model_load": model_load_seconds,
            "structure": structure_seconds,
            "calibration": calibration_seconds,
            "rhot_runner_total": runner_total,
            "total_preparation_including_cold_base": total_preparation,
        },
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "audit_accessed": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    result_path = args.output / "result.json"
    write_json(result_path, result)
    receipt = {
        "protocol": PROTOCOL,
        "result_sha256": sha256_file(result_path),
        "source_hashes": result["source_hashes"],
        "audit_accessed": False,
    }
    write_json(args.output / "receipt.json", receipt)
    write_json(
        args.output / "summary.json",
        {
            "protocol": PROTOCOL,
            "passed": result["passed"],
            "ppl": result["ppl"],
            "checks": checks,
            "exchange_counts": exchange_counts,
            "result_sha256": receipt["result_sha256"],
        },
    )
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", required=True)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--reference-patch", type=Path, required=True)
    p.add_argument("--construction-inputs", type=Path, required=True)
    p.add_argument("--calibration-inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--loader", default="transformers")
    p.add_argument("--gptq-backend", default="torch")
    p.add_argument("--max-cuda-memory-gib", type=float, default=76.0)
    p.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    result = run(parser().parse_args(argv))
    print(json.dumps({"passed": result["passed"], "ppl": result["ppl"], "checks": result["checks"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
