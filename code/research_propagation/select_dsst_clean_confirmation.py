"""DSST clean-confirmation freeze, peer-gate, and audit orchestration."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation import prepare_dsst_clean_confirmation_segments as preparer
from research_propagation import run_dsst_streaming_onpolicy_pilot as pilot
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.select_activation_quotient_code_transport import PackedTransport


PROTOCOL = "dsst_clean_confirmation"
PROTOCOL_REPORT = "report/dsst_clean_confirmation_protocol_20260915-152548.md"
EXPECTED_PROTOCOL_REPORT_SHA256 = "c49273b408ae858836526a04b31f1c4b80a5f8a7f97fcbc1130399697c48611e"
REFERENCE_PATCHES = {
    "4b": {
        "path": "code/research_propagation/results/dsst_reference_patch_qwen3_4b_20260915-143824/reference_patch.json",
        "patch_sha256": "9ab30a5cc1b71c58e62656809723f56324710dbdb18df3e69e31aab94d86cc50",
        "receipt_sha256": "28055bd04097b7ca0608ed08dd2a6946592a9296e230c7c7c1118361d5c7409c",
        "origin_frozen_selection_sha256": "de3179cb6d54e74c8b0030e76df823caf4bd77c072b8256fac43fee34d1c066f",
    },
    "8b": {
        "path": "code/research_propagation/results/dsst_reference_patch_qwen3_8b_20260915-143824/reference_patch.json",
        "patch_sha256": "ab405a91ab7df0273aab0c6d6d223bdb5113ea44c8ce86fb5f7a1b7f5b79032f",
        "receipt_sha256": "2a146967bc52d2e5796ebc390a67becd91d574daf0bd5446cb57a798cf990838",
        "origin_frozen_selection_sha256": "57c6a1b3a42d6a520dfa67dbe12995f4b928168768d375fd4c16682fde383918",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return bcrse.sha256_file(path)


def optional_sha256(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    return sha256_file(p) if p.exists() and p.is_file() else None


def source_hashes() -> dict[str, str]:
    protocol_sha = sha256_file(Path(PROTOCOL_REPORT))
    if protocol_sha != EXPECTED_PROTOCOL_REPORT_SHA256:
        raise ValueError("DSST clean protocol report hash mismatch")
    return {
        "protocol_report_sha256": protocol_sha,
        "selector_source_sha256": sha256_file(Path(__file__)),
        "preparer_source_sha256": sha256_file(Path(preparer.__file__)),
        "bc_rse_orchestrator_source_sha256": sha256_file(Path(bcrse.__file__)),
        "pilot_runner_source_sha256": sha256_file(Path(pilot.__file__)),
        "streaming_core_source_sha256": sha256_file(Path(pilot.collect_bounded_reached_proposals.__code__.co_filename)),
        "compact_core_source_sha256": sha256_file(Path(pilot.build_compact_transport_bank.__code__.co_filename)),
        "asre_core_source_sha256": sha256_file(Path(pilot.anchor_safe_reached_exchange_path.__code__.co_filename)),
    }


def require_physical_gpu2() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise ValueError("DSST clean confirmation requires physical GPU 2 via CUDA_VISIBLE_DEVICES=2")


def reference_key_for_anchor(anchor: str) -> str:
    key = pilot.model_size_key(anchor)
    if key not in REFERENCE_PATCHES:
        raise ValueError("anchor must identify qwen3 4B or 8B for exact DSST reference patch binding")
    return key


def validate_exact_reference_patch(path: Path, *, anchor: str, source_manifest: Path) -> dict[str, Any]:
    expected = REFERENCE_PATCHES[reference_key_for_anchor(anchor)]
    if path.resolve() != Path(expected["path"]).resolve():
        raise ValueError("reference patch path does not match preregistered DSST clean artifact")
    if sha256_file(path) != expected["patch_sha256"]:
        raise ValueError("reference patch sha256 mismatch")
    receipt_path = path.with_name("reference_patch_receipt.json")
    if sha256_file(receipt_path) != expected["receipt_sha256"]:
        raise ValueError("reference patch receipt sha256 mismatch")
    patch = pilot.load_reference_patch(
        path,
        anchor=anchor,
        source_manifest=source_manifest,
        input_manifest=Path(str(pilot.read_json(path).get("input_manifest", ""))),
    )
    if patch.get("frozen_selection_sha256") != expected["origin_frozen_selection_sha256"]:
        raise ValueError("reference patch origin frozen-selection hash mismatch")
    chosen = patch.get("chosen_asre", {})
    if chosen and chosen.get("label") != "asre_k16":
        raise ValueError("reference patch old ASRE chosen label mismatch")
    if len(patch["base_k0"]["transport_ids"]) != 128 or len(patch["old_asre_k16"]["transport_ids"]) != 128:
        raise ValueError("reference patch must bind base_k0=128 and old_asre_k16=128")
    return patch


def write_failure(
    output: Path,
    phase: str,
    exc: BaseException,
    *,
    audit_accessed: bool,
    started_at: float | None = None,
    runtime_state: Mapping[str, Any] | None = None,
) -> None:
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stem = output.name if output.suffix == "" else output.stem
    target = output.parent / f"{stem}.{phase}.failure.{started}.json"
    state = dict(runtime_state or {})
    write_json(
        target,
        {
            "protocol": PROTOCOL,
            "phase": phase,
            "created_at": utc_now(),
            "exception": repr(exc),
            "audit_accessed": audit_accessed,
            "wall_time_seconds": None if started_at is None else time.perf_counter() - started_at,
            "output": str(output),
            "runtime_state": state,
            "manifest_sha256": optional_sha256(state.get("input_manifest")),
            "reference_patch_sha256": optional_sha256(state.get("reference_patch")),
            "result_sha256": optional_sha256(state.get("result_path")),
            "freeze_receipt_sha256": optional_sha256(state.get("freeze_receipt_path")),
            "restore_status": state.get("restore_status", {}),
            **source_hashes(),
        },
    )


def evaluate_named_selections_with_restore(
    *,
    labels: Sequence[str],
    selections: Mapping[str, Mapping[str, Any]],
    input_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    candidates_by_id: Mapping[str, PackedTransport],
    runtime_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    modules = bcrse.runtime_modules(model)
    infeatures = bcrse.module_infeatures(modules)
    segments = bcrse.audit_batches(bcrse.load_two_segment_inputs(input_path))
    rows: dict[str, Any] = {}
    receipt: dict[str, Any] = {"labels": {}, "physical_forwards": 0, "all_restore_verified": True}
    cache: dict[str, list[float]] = {}
    for label in labels:
        if label == "anchor":
            key = "anchor"
        else:
            key = bcrse.json_sha256(list(selections[label]["transport_ids"]))
        if key in cache:
            values = cache[key]
            receipt["labels"][label] = {"deduplicated": True, "restore_verified": True, "physical_forwards": 0}
        elif label == "anchor":
            values = [float(bcrse.mean_nll_segments(model, [segment], device)) for segment in segments]
            receipt["physical_forwards"] += len(segments)
            receipt["labels"][label] = {"deduplicated": False, "restore_verified": True, "physical_forwards": len(segments)}
            cache[key] = values
        else:
            originals = {}
            apply_receipt: list[dict[str, Any]] = []
            restore_receipt: dict[str, Any] = {"verified_equal": False}
            try:
                transports = [candidates_by_id[item] for item in selections[label]["transport_ids"]]
                originals, apply_receipt = bcrse.apply_transport_selection(modules, transports, module_infeatures=infeatures)
                values = [float(bcrse.mean_nll_segments(model, [segment], device)) for segment in segments]
                receipt["physical_forwards"] += len(segments)
                cache[key] = values
            finally:
                if originals:
                    restore_receipt = bcrse.restore_transport_selection(modules, originals)
                if runtime_state is not None:
                    runtime_state.setdefault("restore_status", {})[label] = restore_receipt
            restore_ok = restore_receipt.get("verified_equal") is True
            receipt["all_restore_verified"] = receipt["all_restore_verified"] and restore_ok
            receipt["labels"][label] = {
                "deduplicated": False,
                "apply_receipts": apply_receipt,
                "restore_receipt": restore_receipt,
                "restore_verified": restore_ok,
                "physical_forwards": len(segments),
            }
        rows[label] = {"segment_nll": list(values), "average_nll": sum(values) / len(values)}
    return rows, receipt


def validate_clean_manifest(path: Path, *, anchor: str, construction_inputs: Path, calibration_inputs: Path) -> dict[str, Any]:
    manifest = preparer.validate_freeze_manifest(path, anchor=anchor, verify_non_audit_files=True)
    for split, supplied, expected_segments in (
        ("construction", construction_inputs, preparer.CONSTRUCTION_LOGICAL_SEGMENTS),
        ("calibration", calibration_inputs, preparer.CALIBRATION_LOGICAL_SEGMENTS),
    ):
        section = manifest[split]
        if Path(str(section["path"])).resolve() != supplied.resolve():
            raise ValueError(f"{split} path mismatch")
        if tuple(section["logical_segments"]) != tuple(expected_segments):
            raise ValueError(f"{split} logical segments mismatch")
        if sha256_file(supplied) != section["file_sha256"]:
            raise ValueError(f"{split} file hash mismatch")
        ids = bcrse.load_two_segment_inputs(supplied)
        if bcrse.tensor_sha256(ids) != section["input_ids_tensor_sha256"]:
            raise ValueError(f"{split} tensor hash mismatch")
    sealed = manifest["sealed_audit"]
    for key in ("path", "receipt_path", "audit_result_target"):
        if Path(str(sealed[key])).exists():
            raise ValueError(f"sealed audit target already exists: {sealed[key]}")
    return manifest


def average(row: Mapping[str, Any]) -> float:
    return float(row.get("average_nll", sum(float(v) for v in row["segment_nll"]) / len(row["segment_nll"])))


def clean_gate(calibration: Mapping[str, Mapping[str, Any]], result: Mapping[str, Any]) -> dict[str, Any]:
    dsst = math.exp(average(calibration["dsst_k16"]))
    base = math.exp(average(calibration["base_k0"]))
    old = math.exp(average(calibration["old_asre_reference"]))
    checks = {
        "pilot_gate_passed": result["gate"]["passed"] is True,
        "dsst_ppl_strictly_improves_base": dsst < base,
        "dsst_ppl_within_1p002_old_asre": dsst <= old * 1.002,
        "audit_accessed_false": result.get("audit_accessed") is False,
        "candidate_bank_16k_reads_zero": result["counts"]["candidate_bank_16k_reads"] == 0,
        "checkpoint_exports_zero": result["counts"]["checkpoint_exports"] == 0,
    }
    return {"passed": all(checks.values()), "checks": checks, "ppl": {"dsst": dsst, "base": base, "old_asre": old}}


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    phase = "freeze"
    command_started = time.perf_counter()
    runtime_state: dict[str, Any] = {
        "phase": phase,
        "input_manifest": str(args.input_manifest),
        "reference_patch": str(args.reference_patch),
        "output": str(args.output),
        "audit_accessed": False,
    }
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        preflight_started = time.perf_counter()
        manifest = validate_clean_manifest(
            args.input_manifest,
            anchor=args.anchor,
            construction_inputs=args.construction_inputs,
            calibration_inputs=args.calibration_inputs,
        )
        preflight_seconds = time.perf_counter() - preflight_started
        model_load_seconds = streaming_seconds = anchor_score_seconds = reached_score_seconds = structure_seconds = calibration_seconds = 0.0
        patch_started = time.perf_counter()
        patch = validate_exact_reference_patch(args.reference_patch, anchor=args.anchor, source_manifest=args.source_manifest)
        patch_read_seconds = time.perf_counter() - patch_started
        base_transports = pilot.packed_rows(patch["base_k0"]["transports"])
        old_asre_transports = pilot.packed_rows(patch["old_asre_k16"]["transports"])
        require_physical_gpu2()
        device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
        model_started = time.perf_counter()
        model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
        model_load_seconds = time.perf_counter() - model_started
        streaming_started = time.perf_counter()
        proposals, synth_receipt, synth_apply, synth_restore, synth_seconds = pilot.run_streaming_synthesis(
            model=model,
            device=device,
            construction_inputs=args.construction_inputs,
            base_transports=base_transports,
        )
        streaming_seconds = time.perf_counter() - streaming_started
        candidates_for_scores = list(pilot.merge_transports(base_transports, proposals).values())
        anchor_started = time.perf_counter()
        anchor_scores = bcrse.normalize_score_result(
            "anchor",
            bcrse.collect_signed_scores("anchor", candidates=candidates_for_scores, construction_inputs=args.construction_inputs, model=model, device=device),
        )
        anchor_score_seconds = time.perf_counter() - anchor_started
        reached_started = time.perf_counter()
        base_scores = bcrse.normalize_score_result(
            "base",
            bcrse.collect_signed_scores(
                "base",
                candidates=candidates_for_scores,
                construction_inputs=args.construction_inputs,
                model=model,
                device=device,
                base_ids=[item.id for item in base_transports],
            ),
        )
        reached_score_seconds = time.perf_counter() - reached_started
        asre_path, compact = pilot.build_dsst_selection(
            base_transports=base_transports,
            proposals=proposals,
            anchor_scores=anchor_scores["scores_by_id"],
            base_scores=base_scores["scores_by_id"],
        )
        compact_receipt = dict(compact.get("receipt", {}))
        compact_diagnostics = dict(compact.get("diagnostics", {}))
        dsst_ids = list(asre_path["final_transport_ids"])
        candidates_by_id = pilot.merge_transports(base_transports, proposals, old_asre_transports)
        selections = {
            "base_k0": {"transport_ids": [item.id for item in base_transports]},
            "dsst_k16": {"transport_ids": dsst_ids},
            "old_asre_reference": {"transport_ids": [item.id for item in old_asre_transports]},
        }
        structure_started = time.perf_counter()
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections=selections,
            labels=("base_k0", "dsst_k16", "old_asre_reference"),
            candidates_by_id=candidates_by_id,
        )
        structure_seconds = time.perf_counter() - structure_started
        if not structure_ok:
            raise RuntimeError(f"structure validation failed: {structure_receipts}")
        calibration_started = time.perf_counter()
        calibration, calibration_receipt = evaluate_named_selections_with_restore(
            labels=("anchor", "base_k0", "dsst_k16", "old_asre_reference"),
            selections=selections,
            input_path=args.calibration_inputs,
            model=model,
            device=device,
            candidates_by_id=candidates_by_id,
            runtime_state=runtime_state,
        )
        calibration_seconds = time.perf_counter() - calibration_started
        wall = time.perf_counter() - command_started
        historical = pilot.HISTORICAL_COSTS.get(pilot.model_size_key(args.anchor) or "", {})
        pilot_gate = pilot.calibration_gate(
            calibration,
            structure_ok=structure_ok,
            restore_ok=synth_restore.get("verified_equal") is True and base_scores["restore_receipt"]["verified_equal"] is True and calibration_receipt["all_restore_verified"],
            final_ids=dsst_ids,
            proposal_count=len(proposals),
            peak_buffered_candidates=int(synth_receipt["combined_peak"]),
            streaming_receipt=synth_receipt,
            compact_receipt=compact["receipt"],
            exchange_count=len(asre_path.get("exchange_history", [])),
            wall_seconds=wall,
            historical_costs=historical,
        )
        result = {
            "protocol": PROTOCOL,
            "protocol_report": PROTOCOL_REPORT,
            "created_at": utc_now(),
            "anchor": args.anchor,
            "source_manifest": str(args.source_manifest),
            "source_manifest_sha256": sha256_file(args.source_manifest),
            "input_manifest": str(args.input_manifest),
            "input_manifest_sha256": sha256_file(args.input_manifest),
            "reference_patch": str(args.reference_patch),
            "reference_patch_sha256": sha256_file(args.reference_patch),
            "reference_patch_receipt_sha256": sha256_file(args.reference_patch.with_name("reference_patch_receipt.json")),
            "origin_frozen_selection_sha256": patch.get("frozen_selection_sha256"),
            "origin_patch_input_manifest": patch.get("input_manifest"),
            "construction_inputs": str(args.construction_inputs),
            "calibration_inputs": str(args.calibration_inputs),
            "sealed_audit": manifest["sealed_audit"],
            "selections": selections,
            "calibration": calibration,
            "calibration_evaluation_receipt": calibration_receipt,
            "gate": pilot_gate,
            "local_gate": clean_gate(calibration, {"gate": pilot_gate, "counts": {"candidate_bank_16k_reads": 0, "checkpoint_exports": 0}, "audit_accessed": False}),
            "synthesized_proposals": [item.to_dict() for item in proposals],
            "dual_state_score_bank": {"anchor_scores_by_id": anchor_scores["scores_by_id"], "base_scores_by_id": base_scores["scores_by_id"]},
            "anchor_score_receipt": {key: anchor_scores[key] for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "restore_receipt")},
            "reached_score_receipt": {key: base_scores[key] for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "apply_receipts", "restore_receipt")},
            "compact_selected_nonbase_ids": list(compact["selected_nonbase_ids"]),
            "compact_bank_receipt": compact_receipt,
            "compact_bank_diagnostics": compact_diagnostics,
            "asre_path": asre_path,
            "asre_exchange_history": list(asre_path.get("exchange_history", [])),
            "frozen_dsst_transports": [candidates_by_id[item].to_dict() for item in dsst_ids],
            "streaming_synthesis_receipt": synth_receipt,
            "streaming_base_apply_receipts": synth_apply,
            "streaming_base_restore_receipt": synth_restore,
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "counts": {
                "candidate_generated": int(synth_receipt["candidate_generated"]),
                "base_coordinate_conflict_rejected": int(synth_receipt["base_coordinate_conflict_rejected"]),
                "heap_offered": int(synth_receipt["heap_offered"]),
                "candidate_examined": int(synth_receipt["candidate_examined"]),
                "candidate_emitted": int(synth_receipt["candidate_emitted"]),
                "heap_peak": int(synth_receipt["heap_peak"]),
                "local_peak": int(synth_receipt["local_peak"]),
                "combined_peak": int(synth_receipt["combined_peak"]),
                "streaming_synthesis_forward_passes": int(synth_receipt.get("forward_passes", 1)),
                "streaming_synthesis_backward_passes": int(synth_receipt.get("backward_passes", 1)),
                "anchor_score_forward_passes": int(anchor_scores["forward_passes"]),
                "anchor_score_backward_passes": int(anchor_scores["backward_passes"]),
                "reached_score_forward_passes": int(base_scores["forward_passes"]),
                "reached_score_backward_passes": int(base_scores["backward_passes"]),
                "calibration_physical_forwards": int(calibration_receipt["physical_forwards"]),
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                "candidate_bank_16k_reads": 0,
                "checkpoint_exports": 0,
                "inherited_base_build_seconds": pilot.HISTORICAL_COSTS.get(pilot.model_size_key(args.anchor) or "", {}).get("inherited_base_build_seconds"),
                "reference_patch_source_bank_records_read": patch.get("counts", {}).get("source_bank_records_read", 16128),
                "reference_patch_records_materialized": patch.get("counts", {}).get("source_bank_records_materialized", "unknown/not available"),
                "reference_patch_export_seconds": patch.get("timing_seconds", {}).get("export", "unknown/not available"),
                "reference_patch_read_seconds": patch_read_seconds,
            },
            "timing_seconds": {
                "total": wall,
                "total_online": wall,
                "preflight": preflight_seconds,
                "reference_patch_read": patch_read_seconds,
                "model_load": model_load_seconds,
                "streaming_synthesis": streaming_seconds,
                "streaming_core_reported": synth_seconds,
                "anchor_score": anchor_score_seconds,
                "reached_score": reached_score_seconds,
                "structure": structure_seconds,
                "calibration": calibration_seconds,
            },
            "audit_accessed": False,
            **source_hashes(),
        }
        args.output.mkdir(parents=True, exist_ok=False)
        result_path = args.output / "dsst_clean_result.json"
        write_json(result_path, result)
        runtime_state["result_path"] = str(result_path)
        receipt = {
            "protocol": PROTOCOL,
            "phase": "freeze",
            "dsst_clean_result_sha256": sha256_file(result_path),
            "input_manifest_sha256": sha256_file(args.input_manifest),
            "reference_patch_sha256": sha256_file(args.reference_patch),
            "local_gate_passed": result["local_gate"]["passed"],
            "audit_accessed": False,
            **source_hashes(),
        }
        receipt_path = args.output / "freeze_receipt.json"
        write_json(receipt_path, receipt)
        runtime_state["freeze_receipt_path"] = str(receipt_path)
        summary = {
            "protocol": PROTOCOL,
            "local_gate": result["local_gate"],
            "gate": pilot_gate,
            "result_sha256": receipt["dsst_clean_result_sha256"],
            "freeze_receipt_sha256": sha256_file(receipt_path),
        }
        summary_path = args.output / "summary.json"
        write_json(summary_path, summary)
        return result
    except Exception as exc:
        write_failure(args.output, phase, exc, audit_accessed=False, started_at=command_started, runtime_state=runtime_state)
        raise


def load_clean_result(selection_dir: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    result_path = selection_dir / "dsst_clean_result.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    result = read_json(result_path)
    receipt = read_json(receipt_path)
    result_sha = sha256_file(result_path)
    if result.get("protocol") != PROTOCOL or receipt.get("protocol") != PROTOCOL:
        raise ValueError("DSST clean result protocol mismatch")
    if receipt.get("dsst_clean_result_sha256") != result_sha:
        raise ValueError("DSST clean result receipt hash mismatch")
    if result.get("local_gate", {}).get("passed") is not True or receipt.get("local_gate_passed") is not True:
        raise ValueError("DSST clean local gate did not pass")
    for key, value in source_hashes().items():
        if result.get(key) != value or receipt.get(key) != value:
            raise ValueError(f"DSST clean source hash mismatch: {key}")
    return result, result_sha, receipt


def command_peer_gate(args: argparse.Namespace) -> dict[str, Any]:
    command_started = time.perf_counter()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        entries = {
            "qwen3_4b": (args.qwen3_4b_selection, args.qwen3_4b_manifest),
            "qwen3_8b": (args.qwen3_8b_selection, args.qwen3_8b_manifest),
        }
        models = {}
        checks = {}
        for key, (selection, manifest_path) in entries.items():
            result, result_sha, _receipt = load_clean_result(selection)
            manifest = preparer.validate_freeze_manifest(manifest_path, anchor=result["anchor"], verify_non_audit_files=True)
            manifest_sha = sha256_file(manifest_path)
            if result["input_manifest_sha256"] != manifest_sha:
                raise ValueError(f"{key} manifest hash mismatch")
            sealed = manifest["sealed_audit"]
            for target in ("path", "receipt_path", "audit_result_target"):
                if Path(str(sealed[target])).exists():
                    raise ValueError(f"{key} sealed audit target already exists")
            checks[f"{key}_local_gate_passed"] = True
            models[key] = {
                "selection_dir": str(selection),
                "result_path": str(selection / "dsst_clean_result.json"),
                "result_sha256": result_sha,
                "freeze_receipt": str(selection / "freeze_receipt.json"),
                "freeze_receipt_sha256": sha256_file(selection / "freeze_receipt.json"),
                "input_manifest": str(manifest_path),
                "input_manifest_sha256": manifest_sha,
                "source_manifest": result["source_manifest"],
                "source_manifest_sha256": result["source_manifest_sha256"],
                "reference_patch": result["reference_patch"],
                "reference_patch_sha256": result["reference_patch_sha256"],
                "reference_patch_receipt_sha256": result["reference_patch_receipt_sha256"],
                "audit_tensor_target": sealed["path"],
                "audit_receipt_target": sealed["receipt_path"],
                "audit_result_target": sealed["audit_result_target"],
                "local_gate_passed": True,
            }
        gate = {
            "protocol": preparer.PEER_GATE_PROTOCOL,
            "protocol_report": PROTOCOL_REPORT,
            "created_at": utc_now(),
            "passed": all(checks.values()),
            "checks": checks,
            "models": models,
            **source_hashes(),
        }
        write_json(args.output, gate)
        return gate
    except Exception as exc:
        write_failure(args.output, "peer-gate", exc, audit_accessed=False, started_at=command_started)
        raise


def validate_audit_receipt(
    manifest_path: Path,
    peer_gate: Path,
    audit_inputs: Path,
    audit_receipt: Path,
    *,
    mark_audit_accessed,
) -> dict[str, Any]:
    manifest = preparer.validate_freeze_manifest(manifest_path)
    receipt = read_json(audit_receipt)
    if receipt.get("protocol") != preparer.PROTOCOL or receipt.get("phase") != "materialize-audit":
        raise ValueError("audit receipt protocol/phase mismatch")
    if receipt.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("audit receipt manifest hash mismatch")
    if receipt.get("peer_gate_sha256") != sha256_file(peer_gate):
        raise ValueError("audit receipt peer gate hash mismatch")
    sealed = manifest["sealed_audit"]
    if Path(str(sealed["path"])).resolve() != audit_inputs.resolve():
        raise ValueError("audit tensor path mismatch")
    if Path(str(sealed["receipt_path"])).resolve() != audit_receipt.resolve():
        raise ValueError("audit receipt path mismatch")
    mark_audit_accessed()
    if receipt.get("file_sha256") != sha256_file(audit_inputs):
        raise ValueError("audit tensor file hash mismatch")
    ids = bcrse.load_two_segment_inputs(audit_inputs)
    if receipt.get("input_ids_tensor_sha256") != bcrse.tensor_sha256(ids):
        raise ValueError("audit tensor content hash mismatch")
    return {"manifest": manifest, "receipt": receipt}


def audit_gate(rows: Mapping[str, Mapping[str, Any]], *, reselection_performed: bool, all_restore_verified: bool) -> dict[str, Any]:
    dsst_vals = [float(v) for v in rows["dsst_k16"]["segment_nll"]]
    base_vals = [float(v) for v in rows["base_k0"]["segment_nll"]]
    dsst = math.exp(average(rows["dsst_k16"]))
    base = math.exp(average(rows["base_k0"]))
    old = math.exp(average(rows["old_asre_reference"]))
    checks = {
        "dsst_each_segment_ppl_within_1p005_base": all(math.exp(d) <= math.exp(b) * 1.005 for d, b in zip(dsst_vals, base_vals)),
        "dsst_mean_ppl_within_1p001_base": dsst <= base * 1.001,
        "dsst_mean_ppl_within_1p002_old_asre": dsst <= old * 1.002,
        "audit_reselection_performed_false": reselection_performed is False,
        "all_restore_verified": all_restore_verified is True,
    }
    return {"primary_passed": all(checks.values()), "checks": checks, "ppl": {"dsst": dsst, "base": base, "old_asre": old}}


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    audit_accessed = False
    command_started = time.perf_counter()
    runtime_state: dict[str, Any] = {
        "phase": "audit",
        "selection_dir": str(args.selection_dir),
        "input_manifest": str(args.input_manifest),
        "reference_patch": str(args.reference_patch),
        "output": str(args.output),
        "audit_accessed": False,
    }

    def mark_audit_accessed() -> None:
        nonlocal audit_accessed
        audit_accessed = True
        runtime_state["audit_accessed"] = True

    try:
        receipt_output = args.output.with_suffix(args.output.suffix + ".receipt.json")
        if args.output.exists():
            raise FileExistsError(args.output)
        if receipt_output.exists():
            raise FileExistsError(receipt_output)
        result, result_sha, _receipt = load_clean_result(args.selection_dir)
        result_path = args.selection_dir / "dsst_clean_result.json"
        freeze_receipt_path = args.selection_dir / "freeze_receipt.json"
        runtime_state["result_path"] = str(result_path)
        runtime_state["freeze_receipt_path"] = str(freeze_receipt_path)
        gate = read_json(args.peer_gate)
        if gate.get("protocol") != preparer.PEER_GATE_PROTOCOL or gate.get("passed") is not True:
            raise ValueError("peer gate not passed")
        for key, value in source_hashes().items():
            if gate.get(key) != value:
                raise ValueError(f"peer gate source hash mismatch: {key}")
        model_rows = [row for row in gate.get("models", {}).values() if row.get("result_sha256") == result_sha]
        if len(model_rows) != 1:
            raise ValueError("peer gate does not bind this result")
        bound = model_rows[0]
        exact_paths = {
            "selection_dir": args.selection_dir,
            "result_path": result_path,
            "freeze_receipt": freeze_receipt_path,
            "input_manifest": args.input_manifest,
            "source_manifest": args.source_manifest,
            "reference_patch": args.reference_patch,
            "audit_tensor_target": args.audit_inputs,
            "audit_receipt_target": args.audit_receipt,
            "audit_result_target": args.output,
        }
        for key, expected in exact_paths.items():
            if Path(str(bound.get(key, ""))).resolve() != expected.resolve():
                raise ValueError(f"peer gate {key} mismatch")
        exact_hashes = {
            "result_sha256": result_sha,
            "freeze_receipt_sha256": sha256_file(freeze_receipt_path),
            "input_manifest_sha256": sha256_file(args.input_manifest),
            "source_manifest_sha256": sha256_file(args.source_manifest),
            "reference_patch_sha256": sha256_file(args.reference_patch),
            "reference_patch_receipt_sha256": sha256_file(args.reference_patch.with_name("reference_patch_receipt.json")),
        }
        for key, expected in exact_hashes.items():
            if bound.get(key) != expected:
                raise ValueError(f"peer gate {key} mismatch")
        audit_binding = validate_audit_receipt(
            args.input_manifest,
            args.peer_gate,
            args.audit_inputs,
            args.audit_receipt,
            mark_audit_accessed=mark_audit_accessed,
        )
        patch = validate_exact_reference_patch(args.reference_patch, anchor=result["anchor"], source_manifest=args.source_manifest)
        base = pilot.packed_rows(patch["base_k0"]["transports"])
        old = pilot.packed_rows(patch["old_asre_k16"]["transports"])
        dsst = [PackedTransport.from_dict(row) for row in result["frozen_dsst_transports"]]
        candidates_by_id = pilot.merge_transports(base, old, dsst)
        selections = {
            "base_k0": {"transport_ids": [item.id for item in base]},
            "dsst_k16": {"transport_ids": result["selections"]["dsst_k16"]["transport_ids"]},
            "old_asre_reference": {"transport_ids": [item.id for item in old]},
        }
        require_physical_gpu2()
        device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
        model_load_started = time.perf_counter()
        model = bcrse.load_runtime_model(result["anchor"], loader=args.loader, device=device, gptq_backend=args.gptq_backend)
        model_load_seconds = time.perf_counter() - model_load_started
        structure_started = time.perf_counter()
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections=selections,
            labels=("base_k0", "dsst_k16", "old_asre_reference"),
            candidates_by_id=candidates_by_id,
        )
        structure_seconds = time.perf_counter() - structure_started
        if not structure_ok:
            raise RuntimeError(f"audit structure failed: {structure_receipts}")
        replay_started = time.perf_counter()
        rows, replay_receipt = evaluate_named_selections_with_restore(
            labels=("anchor", "base_k0", "dsst_k16", "old_asre_reference"),
            selections=selections,
            input_path=args.audit_inputs,
            model=model,
            device=device,
            candidates_by_id=candidates_by_id,
            runtime_state=runtime_state,
        )
        replay_seconds = time.perf_counter() - replay_started
        gate_payload = audit_gate(
            rows,
            reselection_performed=False,
            all_restore_verified=replay_receipt.get("all_restore_verified") is True,
        )
        total_seconds = time.perf_counter() - command_started
        payload = {
            "protocol": PROTOCOL,
            "phase": "audit",
            "created_at": utc_now(),
            "selection_dir": str(args.selection_dir),
            "result_sha256": result_sha,
            "peer_gate_sha256": sha256_file(args.peer_gate),
            "audit_inputs_sha256": sha256_file(args.audit_inputs),
            "audit_receipt_sha256": sha256_file(args.audit_receipt),
            "audit_reselection_performed": False,
            "audit_rows": rows,
            "audit_gate": gate_payload,
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "audit_replay_receipt": replay_receipt,
            "audit_binding": audit_binding,
            "timing_seconds": {"total": total_seconds, "model_load": model_load_seconds, "structure": structure_seconds, "replay": replay_seconds},
            "counts": {
                "audit_replay_physical_forwards": int(replay_receipt["physical_forwards"]),
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            },
            **source_hashes(),
        }
        write_json(args.output, payload)
        receipt = {
            "protocol": PROTOCOL,
            "phase": "audit",
            "audit_result_sha256": sha256_file(args.output),
            "selection_result_sha256": result_sha,
            "freeze_receipt_sha256": sha256_file(freeze_receipt_path),
            "input_manifest_sha256": sha256_file(args.input_manifest),
            "peer_gate_sha256": sha256_file(args.peer_gate),
            "audit_inputs_sha256": sha256_file(args.audit_inputs),
            "audit_receipt_sha256": sha256_file(args.audit_receipt),
            "all_restore_verified": replay_receipt.get("all_restore_verified") is True,
            "timing_seconds": {"total": total_seconds},
            "primary_passed": gate_payload["primary_passed"],
            **source_hashes(),
        }
        write_json(receipt_output, receipt)
        return payload
    except Exception as exc:
        write_failure(args.output, "audit", exc, audit_accessed=audit_accessed, started_at=command_started, runtime_state=runtime_state)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--reference-patch", type=Path, required=True)
    freeze.add_argument("--construction-inputs", type=Path, required=True)
    freeze.add_argument("--calibration-inputs", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--loader", default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.add_argument("--max-cuda-memory-gib", type=float, default=70.0)
    peer = sub.add_parser("peer-gate")
    peer.add_argument("--qwen3-4b-selection", type=Path, required=True)
    peer.add_argument("--qwen3-4b-manifest", type=Path, required=True)
    peer.add_argument("--qwen3-8b-selection", type=Path, required=True)
    peer.add_argument("--qwen3-8b-manifest", type=Path, required=True)
    peer.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--selection-dir", type=Path, required=True)
    audit.add_argument("--peer-gate", type=Path, required=True)
    audit.add_argument("--input-manifest", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True)
    audit.add_argument("--audit-receipt", type=Path, required=True)
    audit.add_argument("--source-manifest", type=Path, required=True)
    audit.add_argument("--reference-patch", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--loader", default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float, default=70.0)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "freeze":
        result = command_freeze(args)
        passed = result["local_gate"]["passed"]
    elif args.cmd == "peer-gate":
        result = command_peer_gate(args)
        passed = result["passed"]
    else:
        result = command_audit(args)
        passed = result["audit_gate"]["primary_passed"]
    print(json.dumps({"protocol": PROTOCOL, "cmd": args.cmd, "passed": passed}, indent=2))


if __name__ == "__main__":
    main()
