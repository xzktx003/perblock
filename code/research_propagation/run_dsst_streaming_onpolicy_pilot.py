"""Run the DSST streaming on-policy pilot from a small reference patch.

The runner deliberately does not accept or read the original 16k/legacy
candidate banks.  It consumes only the exported 128+128 reference patch, asks
the streaming synthesis core for bounded on-policy proposals, scores
``base+proposals`` at anchor and reached/base states, compacts the proposal bank
with the DSST core, runs ASRE K16, and evaluates calibration controls.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation import prepare_asre_confirmation_segments as preparer
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation import select_anchor_safe_reached_confirmation_aqct as confirmation
from research_propagation.anchor_safe_reached_exchange import anchor_safe_reached_exchange_path
from research_propagation.freeze_dsst_reference_patch import PROTOCOL as PATCH_PROTOCOL
from research_propagation.freeze_dsst_reference_patch import source_hashes as patch_source_hashes
from research_propagation.root_lattice_code_transport import TransportCandidate
from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.state_safe_transport_synthesis import build_compact_transport_bank
from research_propagation.streaming_dual_state_transport_synthesis import collect_bounded_reached_proposals


PROTOCOL = "dsst_streaming_onpolicy_pilot"
PROTOCOL_REPORT = "report/dsst_streaming_onpolicy_pilot_protocol_20260915-141407.md"
ALLOWED_MODULE_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
)
ENDPOINTS_PER_SIGN = 4
PER_MODULE_PROPOSAL_CAP = 16
GLOBAL_PROPOSAL_CAP = 512
COMPACT_TOP_H = 128
MAX_EXCHANGES = 16
HISTORICAL_COSTS = {
    "4b": {"old_asre_clean_freeze_seconds": 248.640, "inherited_base_build_seconds": 238.126},
    "8b": {"old_asre_clean_freeze_seconds": 316.676, "inherited_base_build_seconds": 285.679},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return bcrse.sha256_file(path)


def source_hashes() -> dict[str, str]:
    base = Path(__file__).with_name
    hashes = {
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
        "runner_source_sha256": sha256_file(Path(__file__)),
        "patch_exporter_source_sha256": sha256_file(base("freeze_dsst_reference_patch.py")),
        "confirmation_selector_source_sha256": sha256_file(Path(confirmation.__file__)),
        "preparer_source_sha256": sha256_file(Path(preparer.__file__)),
        "bc_rse_orchestrator_source_sha256": sha256_file(Path(bcrse.__file__)),
        "asre_core_source_sha256": sha256_file(base("anchor_safe_reached_exchange.py")),
        "dsst_compact_core_source_sha256": sha256_file(base("state_safe_transport_synthesis.py")),
        "streaming_core_source_sha256": sha256_file(base("streaming_dual_state_transport_synthesis.py")),
    }
    return hashes


def model_size_key(anchor: str) -> str | None:
    lowered = anchor.lower()
    if "4b" in lowered:
        return "4b"
    if "8b" in lowered:
        return "8b"
    return None


def average(row: Mapping[str, Any]) -> float:
    if "average_nll" in row:
        return float(row["average_nll"])
    values = [float(item) for item in row["segment_nll"]]
    return sum(values) / len(values)


def load_reference_patch(path: Path, *, anchor: str, source_manifest: Path, input_manifest: Path) -> dict[str, Any]:
    patch = read_json(path)
    if patch.get("protocol") != PATCH_PROTOCOL:
        raise ValueError("reference patch protocol mismatch")
    receipt_path = path.with_name("reference_patch_receipt.json")
    if not receipt_path.is_file():
        raise FileNotFoundError(receipt_path)
    receipt = read_json(receipt_path)
    if receipt.get("protocol") != PATCH_PROTOCOL:
        raise ValueError("reference patch receipt protocol mismatch")
    if receipt.get("reference_patch_sha256") != sha256_file(path):
        raise ValueError("reference patch receipt hash mismatch")
    for key in ("frozen_selection_sha256", "base_candidates_sha256", "source_manifest_sha256", "input_manifest_sha256"):
        if key in patch and receipt.get(key) != patch.get(key):
            raise ValueError(f"reference patch receipt {key} mismatch")
    for key, value in patch_source_hashes().items():
        if receipt.get(key) != value:
            raise ValueError(f"reference patch receipt {key} mismatch")
    if patch.get("anchor") not in (None, anchor):
        raise ValueError("reference patch anchor mismatch")
    if patch.get("source_manifest") and Path(str(patch["source_manifest"])).resolve() != source_manifest.resolve():
        raise ValueError("reference patch source manifest path mismatch")
    if patch.get("source_manifest_sha256") and patch["source_manifest_sha256"] != sha256_file(source_manifest):
        raise ValueError("reference patch source manifest hash mismatch")
    if patch.get("input_manifest") and Path(str(patch["input_manifest"])).resolve() != input_manifest.resolve():
        raise ValueError("reference patch input manifest path mismatch")
    if patch.get("input_manifest_sha256") and patch["input_manifest_sha256"] != sha256_file(input_manifest):
        raise ValueError("reference patch input manifest hash mismatch")
    for key in ("base_k0", "old_asre_k16"):
        section = patch.get(key)
        if not isinstance(section, Mapping):
            raise ValueError(f"reference patch missing {key}")
        ids = [str(item) for item in section.get("transport_ids", [])]
        rows = section.get("transports", [])
        if len(ids) != 128 or len(set(ids)) != 128 or len(rows) != 128:
            raise ValueError(f"reference patch {key} must contain 128 unique transports")
        row_ids = [str(row["id"]) for row in rows]
        if row_ids != ids:
            raise ValueError(f"reference patch {key} transport order/id mismatch")
    return patch


def packed_rows(rows: Sequence[Mapping[str, Any]]) -> list[PackedTransport]:
    return [PackedTransport.from_dict(row) for row in rows]


def merge_transports(*groups: Sequence[PackedTransport]) -> dict[str, PackedTransport]:
    def replay_signature(candidate: PackedTransport) -> tuple[Any, ...]:
        return (
            candidate.module,
            candidate.row,
            candidate.group,
            candidate.receiver_col,
            candidate.supplier_col,
            candidate.receiver_direction,
            candidate.supplier_direction,
            candidate.receiver_delta_bf16,
            candidate.supplier_delta_bf16,
        )

    merged: dict[str, PackedTransport] = {}
    for group in groups:
        for candidate in group:
            existing = merged.get(candidate.id)
            if existing is None:
                merged[candidate.id] = candidate
            elif replay_signature(existing) != replay_signature(candidate):
                raise ValueError(f"transport id {candidate.id!r} has conflicting replay geometry")
    return merged


def normalize_streaming_payload(payload: Mapping[str, Any]) -> tuple[list[PackedTransport], dict[str, Any]]:
    required = {
        "proposals",
        "proposal_ids",
        "eligible_modules",
        "visited_modules",
        "candidate_generated",
        "base_coordinate_conflict_rejected",
        "heap_offered",
        "candidate_examined",
        "heap_peak",
        "local_peak",
        "combined_peak",
        "combined_peak_bound",
        "combined_peak_bound_satisfied",
        "global_cap",
        "per_module_cap",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"streaming core payload missing required fields: {missing}")
    rows = payload.get("proposals", payload.get("candidates", payload.get("transports")))
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("streaming core payload must include proposals/candidates/transports")
    proposals = [row if isinstance(row, PackedTransport) else PackedTransport.from_dict(row) for row in rows]
    proposal_ids = [proposal.id for proposal in proposals]
    if [str(item) for item in payload["proposal_ids"]] != proposal_ids:
        raise ValueError("streaming core proposal_ids do not match proposal records")
    if len(proposals) > GLOBAL_PROPOSAL_CAP:
        raise ValueError("streaming core emitted more than global proposal cap")
    if len({proposal.id for proposal in proposals}) != len(proposals):
        raise ValueError("streaming core emitted duplicate proposal ids")
    global_cap = int(payload["global_cap"])
    per_module_cap = int(payload["per_module_cap"])
    if global_cap != GLOBAL_PROPOSAL_CAP or per_module_cap != PER_MODULE_PROPOSAL_CAP:
        raise ValueError("streaming core cap receipt does not match frozen DSST constants")
    candidate_generated = int(payload["candidate_generated"])
    base_conflicts = int(payload["base_coordinate_conflict_rejected"])
    heap_offered = int(payload["heap_offered"])
    candidate_examined = int(payload["candidate_examined"])
    emitted = len(proposals)
    if "candidate_emitted" in payload and int(payload["candidate_emitted"]) != emitted:
        raise ValueError("streaming core candidate_emitted must equal emitted proposal records")
    if "candidate_emitted_count" in payload and int(payload["candidate_emitted_count"]) != emitted:
        raise ValueError("streaming core candidate_emitted_count must equal emitted proposal records")
    heap_peak = int(payload["heap_peak"])
    local_peak = int(payload["local_peak"])
    combined_peak = int(payload["combined_peak"])
    combined_bound = int(payload["combined_peak_bound"])
    if candidate_generated != base_conflicts + heap_offered:
        raise ValueError("streaming core candidate_generated must equal base conflicts plus heap_offered")
    if candidate_examined != heap_offered:
        raise ValueError("streaming core candidate_examined must equal heap_offered")
    if emitted > heap_offered:
        raise ValueError("streaming core emitted more proposals than heap_offered")
    if heap_peak > global_cap or local_peak > per_module_cap:
        raise ValueError("streaming core local/global peak exceeds cap")
    if combined_peak != heap_peak + local_peak:
        raise ValueError("streaming core combined_peak must equal heap_peak + local_peak")
    if combined_bound != global_cap + per_module_cap:
        raise ValueError("streaming core combined_peak_bound mismatch")
    if bool(payload["combined_peak_bound_satisfied"]) != (combined_peak <= combined_bound):
        raise ValueError("streaming core combined_peak_bound_satisfied mismatch")
    if not isinstance(payload["eligible_modules"], Sequence) or isinstance(payload["eligible_modules"], (str, bytes)):
        raise ValueError("streaming core eligible_modules must be a sequence")
    if not isinstance(payload["visited_modules"], Sequence) or isinstance(payload["visited_modules"], (str, bytes)):
        raise ValueError("streaming core visited_modules must be a sequence")
    receipt = dict(payload)
    receipt.pop("proposals", None)
    receipt["candidate_emitted"] = emitted
    receipt["candidate_emitted_count"] = emitted
    receipt["candidate_examined_count"] = candidate_examined
    receipt["bound"] = {
        "global_cap": global_cap,
        "per_module_cap": per_module_cap,
        "combined_peak_bound": combined_bound,
        "combined_peak_bound_satisfied": bool(payload["combined_peak_bound_satisfied"]),
    }
    return proposals, receipt


def run_streaming_synthesis(
    *,
    model: torch.nn.Module,
    device: torch.device,
    construction_inputs: Path,
    base_transports: Sequence[PackedTransport],
    runtime_state: dict[str, Any] | None = None,
) -> tuple[list[PackedTransport], dict[str, Any], list[dict[str, Any]], dict[str, Any], float]:
    started = time.perf_counter()
    modules = bcrse.runtime_modules(model)
    originals: dict[str, torch.Tensor] = {}
    apply_receipts: list[dict[str, Any]] = []
    restore_receipt: dict[str, Any] = {"verified_equal": True, "qweight_tensors_restored": 0}
    apply_completed = False
    try:
        originals, apply_receipts = bcrse.apply_transport_selection(
            modules,
            list(base_transports),
            module_infeatures=bcrse.module_infeatures(modules),
        )
        apply_completed = True
        input_ids = bcrse.load_two_segment_inputs(construction_inputs)
        payload = collect_bounded_reached_proposals(
            model=model,
            modules=modules,
            input_ids=input_ids,
            device=device,
            allowed_suffixes=ALLOWED_MODULE_SUFFIXES,
            endpoints=ENDPOINTS_PER_SIGN,
            per_module_cap=PER_MODULE_PROPOSAL_CAP,
            global_cap=GLOBAL_PROPOSAL_CAP,
            base_candidates=list(base_transports),
        )
        proposals, receipt = normalize_streaming_payload(payload)
    finally:
        if originals:
            restore_receipt = bcrse.restore_transport_selection(modules, originals)
        if runtime_state is not None:
            runtime_state["streaming_restore_verified"] = (
                restore_receipt.get("verified_equal") is True if apply_completed else None
            )
    if restore_receipt.get("verified_equal") is not True:
        raise RuntimeError("streaming synthesis base restore did not verify equal")
    return proposals, receipt, apply_receipts, restore_receipt, time.perf_counter() - started


def validate_pilot_manifest(
    path: Path,
    *,
    anchor: str,
    construction_inputs: Path,
    calibration_inputs: Path,
) -> dict[str, Any]:
    # The historical ASRE audit for this manifest has already been materialized.
    # Reusing its construction/calibration split must therefore validate only
    # those two files.  In particular, do not call the old freeze-time validator:
    # it probes audit-path existence and would both conflate prior materialization
    # with access by this pilot and make the development replay impossible.
    manifest = preparer.validate_freeze_manifest(path, anchor=anchor, verify_non_audit_files=True)
    expected = {
        "construction": (preparer.CONSTRUCTION_LOGICAL_SEGMENTS, construction_inputs),
        "calibration": (preparer.CALIBRATION_LOGICAL_SEGMENTS, calibration_inputs),
    }
    for split, (segments, supplied) in expected.items():
        section = manifest.get(split)
        if not isinstance(section, Mapping):
            raise ValueError(f"pilot input manifest missing {split}")
        if tuple(section.get("logical_segments", ())) != tuple(segments):
            raise ValueError(f"pilot input manifest {split} logical segments mismatch")
        if Path(str(section.get("path", ""))).resolve() != supplied.resolve():
            raise ValueError(f"supplied {split} path differs from pilot input manifest")
        if sha256_file(supplied) != section.get("file_sha256"):
            raise ValueError(f"supplied {split} file hash mismatch")
        tensor = bcrse.load_two_segment_inputs(supplied)
        if bcrse.tensor_sha256(tensor) != section.get("input_ids_tensor_sha256"):
            raise ValueError(f"supplied {split} tensor hash mismatch")
    sealed = manifest.get("sealed_audit")
    if not isinstance(sealed, Mapping):
        raise ValueError("pilot input manifest missing sealed_audit specification")
    if tuple(sealed.get("logical_segments", ())) != tuple(preparer.AUDIT_LOGICAL_SEGMENTS):
        raise ValueError("pilot input manifest audit logical segments mismatch")
    if {"file_sha256", "input_ids_tensor_sha256"}.intersection(sealed):
        raise ValueError("pilot manifest must not embed audit hashes")
    return manifest


def build_dsst_selection(
    *,
    base_transports: Sequence[PackedTransport],
    proposals: Sequence[PackedTransport],
    anchor_scores: Mapping[str, Sequence[float]],
    base_scores: Mapping[str, Sequence[float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    base_ids = [transport.id for transport in base_transports]
    candidate_map = merge_transports(base_transports, proposals)
    proposal_scores = {candidate_id: float(candidate.proposal_score) for candidate_id, candidate in candidate_map.items()}
    scored_root_candidates = []
    for candidate_id, candidate in candidate_map.items():
        folds = tuple(float(value) for value in anchor_scores[candidate_id])
        if len(folds) != 2:
            raise ValueError("DSST candidate must have exactly two measured anchor folds")
        scored_root_candidates.append(
            replace(
                candidate.to_root_candidate(),
                fold_linear=folds,
                fold_lowrank_features=tuple((0.0,) for _fold in folds),
            )
        )
    compact = build_compact_transport_bank(
        scored_root_candidates,
        anchor_scores_by_id=anchor_scores,
        base_scores_by_id=base_scores,
        base_ids=base_ids,
        top_h=COMPACT_TOP_H,
        policy="reached_first",
        proposal_scores_by_id=proposal_scores,
    )
    compact_candidates = [TransportCandidate.from_dict(row) for row in compact["compact_candidates"]]
    asre = anchor_safe_reached_exchange_path(
        compact_candidates,
        base_ids=base_ids,
        anchor_scores_by_id=anchor_scores,
        base_scores_by_id=base_scores,
        max_exchanges=MAX_EXCHANGES,
        prefix_radii=(0, 16),
    )
    return asre, compact


def calibration_gate(
    calibration: Mapping[str, Mapping[str, Any]],
    *,
    structure_ok: bool,
    restore_ok: bool,
    final_ids: Sequence[str],
    proposal_count: int,
    peak_buffered_candidates: int,
    streaming_receipt: Mapping[str, Any],
    compact_receipt: Mapping[str, Any],
    exchange_count: int,
    wall_seconds: float,
    historical_costs: Mapping[str, float] | None,
) -> dict[str, Any]:
    dsst_avg = average(calibration["dsst_k16"])
    base_avg = average(calibration["base_k0"])
    old_avg = average(calibration["old_asre_reference"])
    dsst_ppl = math.exp(dsst_avg)
    base_ppl = math.exp(base_avg)
    old_ppl = math.exp(old_avg)
    old_freeze = None if historical_costs is None else float(historical_costs["old_asre_clean_freeze_seconds"])
    eligible = list(streaming_receipt.get("eligible_modules", []))
    visited = list(streaming_receipt.get("visited_modules", []))
    budget_ok = len(final_ids) == 128 and len(set(final_ids)) == 128 and bool(structure_ok)
    checks = {
        "proposal_count_at_most_512": proposal_count <= GLOBAL_PROPOSAL_CAP,
        "compact_nonbase_at_most_128": int(compact_receipt.get("nonbase_selected_count", 9999)) <= COMPACT_TOP_H,
        "peak_buffer_at_most_528": int(peak_buffered_candidates) <= GLOBAL_PROPOSAL_CAP + PER_MODULE_PROPOSAL_CAP,
        "budget_128": budget_ok,
        "exchange_count_at_most_16": int(exchange_count) <= MAX_EXCHANGES,
        "structure_ok": bool(structure_ok),
        "restore_ok": bool(restore_ok),
        "dsst_ppl_not_worse_than_base": dsst_ppl <= base_ppl,
        "dsst_ppl_within_1p002_old_asre": dsst_ppl <= old_ppl * 1.002,
        "wall_time_below_old_asre_freeze": old_freeze is not None and wall_seconds < old_freeze,
        "meaningful_emitted_at_least_16": int(streaming_receipt["candidate_emitted"]) >= 16,
        "meaningful_eligible_modules_nonempty": len(eligible) > 0,
        "meaningful_each_eligible_module_visited_once": len(eligible) > 0 and sorted(visited) == sorted(eligible) and len(visited) == len(set(visited)),
        "meaningful_combined_peak_bound_satisfied": bool(streaming_receipt["combined_peak_bound_satisfied"]) is True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "averages": {
            "nll": {"dsst_k16": dsst_avg, "base_k0": base_avg, "old_asre_reference": old_avg},
            "ppl": {"dsst_k16": dsst_ppl, "base_k0": base_ppl, "old_asre_reference": old_ppl},
        },
        "historical_costs": dict(historical_costs or {}),
    }


def command_run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    runtime_state = getattr(args, "_runtime_state", None)
    if runtime_state is None:
        runtime_state = {"phase": "preflight", "streaming_restore_verified": None, "score_restore_verified": None}
        setattr(args, "_runtime_state", runtime_state)
    if args.output.exists():
        raise FileExistsError(args.output)
    runtime_state["phase"] = "validate_manifest"
    manifest = validate_pilot_manifest(
        args.input_manifest,
        anchor=args.anchor,
        construction_inputs=args.construction_inputs,
        calibration_inputs=args.calibration_inputs,
    )
    runtime_state["phase"] = "load_reference_patch"
    patch = load_reference_patch(
        args.reference_patch,
        anchor=args.anchor,
        source_manifest=args.source_manifest,
        input_manifest=args.input_manifest,
    )
    base_transports = packed_rows(patch["base_k0"]["transports"])
    old_asre_transports = packed_rows(patch["old_asre_k16"]["transports"])
    runtime_state["phase"] = "single_cuda_guard"
    device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
    runtime_state["phase"] = "model_load"
    model_started = time.perf_counter()
    model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    model_load_seconds = time.perf_counter() - model_started

    runtime_state["phase"] = "streaming_synthesis"
    proposals, synthesis_receipt, synthesis_apply_receipts, synthesis_restore, synthesis_seconds = run_streaming_synthesis(
        model=model,
        device=device,
        construction_inputs=args.construction_inputs,
        base_transports=base_transports,
        runtime_state=runtime_state,
    )
    candidates_for_scores = list(merge_transports(base_transports, proposals).values())
    anchor_score_started = time.perf_counter()
    runtime_state["phase"] = "anchor_signed_scores"
    anchor_result = bcrse.normalize_score_result(
        "anchor",
        bcrse.collect_signed_scores(
            "anchor",
            candidates=candidates_for_scores,
            construction_inputs=args.construction_inputs,
            model=model,
            device=device,
        ),
    )
    anchor_score_seconds = time.perf_counter() - anchor_score_started
    base_score_started = time.perf_counter()
    runtime_state["phase"] = "base_signed_scores"
    base_result = bcrse.normalize_score_result(
        "base",
        bcrse.collect_signed_scores(
            "base",
            candidates=candidates_for_scores,
            construction_inputs=args.construction_inputs,
            model=model,
            device=device,
            base_ids=[transport.id for transport in base_transports],
        ),
    )
    base_score_seconds = time.perf_counter() - base_score_started
    if base_result.get("restore_receipt", {}).get("verified_equal") is not True:
        raise RuntimeError("base signed-score restore did not verify equal")
    runtime_state["score_restore_verified"] = True
    runtime_state["phase"] = "dsst_selection"
    cpu_started = time.perf_counter()
    asre_path, compact = build_dsst_selection(
        base_transports=base_transports,
        proposals=proposals,
        anchor_scores=anchor_result["scores_by_id"],
        base_scores=base_result["scores_by_id"],
    )
    cpu_seconds = time.perf_counter() - cpu_started
    dsst_ids = list(asre_path["final_transport_ids"])
    candidates_by_id = merge_transports(base_transports, proposals, old_asre_transports)
    selections = {
        "base_k0": {"transport_ids": [transport.id for transport in base_transports]},
        "dsst_k16": {"transport_ids": dsst_ids},
        "old_asre_reference": {"transport_ids": [transport.id for transport in old_asre_transports]},
    }
    structure_started = time.perf_counter()
    runtime_state["phase"] = "structure_validation"
    structure_ok, structure_receipts = bcrse.validate_replay_structure(
        model=model,
        selections=selections,
        labels=("base_k0", "dsst_k16", "old_asre_reference"),
        candidates_by_id=candidates_by_id,
    )
    structure_seconds = time.perf_counter() - structure_started
    if not structure_ok:
        raise RuntimeError(f"DSST structure validation failed: {structure_receipts}")
    calibration_started = time.perf_counter()
    runtime_state["phase"] = "calibration"
    calibration = bcrse.evaluate_named_selections(
        "calibration",
        labels=("anchor", "base_k0", "dsst_k16", "old_asre_reference"),
        selections=selections,
        input_path=args.calibration_inputs,
        model=model,
        device=device,
        candidates_by_id=candidates_by_id,
    )
    calibration_seconds = time.perf_counter() - calibration_started
    wall_seconds = time.perf_counter() - started
    size_key = model_size_key(args.anchor)
    historical = None if size_key is None else HISTORICAL_COSTS[size_key]
    gate = calibration_gate(
        calibration,
        structure_ok=structure_ok,
        restore_ok=synthesis_restore.get("verified_equal") is True and base_result.get("restore_receipt", {}).get("verified_equal") is True,
        final_ids=dsst_ids,
        proposal_count=len(proposals),
        peak_buffered_candidates=int(synthesis_receipt["combined_peak"]),
        streaming_receipt=synthesis_receipt,
        compact_receipt=compact["receipt"],
        exchange_count=len(asre_path.get("exchange_history", [])),
        wall_seconds=wall_seconds,
        historical_costs=historical,
    )
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    payload = {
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
        "construction_inputs": str(args.construction_inputs),
        "calibration_inputs": str(args.calibration_inputs),
        "manifest_protocol": manifest.get("protocol"),
        "source_hashes": source_hashes(),
        "patch_source_hashes": patch_source_hashes(),
        "hyperparameters": {
            "allowed_module_suffixes": list(ALLOWED_MODULE_SUFFIXES),
            "endpoints_per_sign": ENDPOINTS_PER_SIGN,
            "per_module_proposal_cap": PER_MODULE_PROPOSAL_CAP,
            "global_proposal_cap": GLOBAL_PROPOSAL_CAP,
            "compact_top_h": COMPACT_TOP_H,
            "max_exchanges": MAX_EXCHANGES,
        },
        "selections": selections,
        "calibration": calibration,
        "gate": gate,
        "streaming_synthesis_receipt": synthesis_receipt,
        "synthesized_proposals": [proposal.to_dict() for proposal in proposals],
        "streaming_base_apply_receipts": synthesis_apply_receipts,
        "streaming_base_restore_receipt": synthesis_restore,
        "base_proposal_score_bank": {
            "anchor_scores_by_id": anchor_result["scores_by_id"],
            "base_scores_by_id": base_result["scores_by_id"],
            "anchor_score_receipt": {
                key: anchor_result[key]
                for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "restore_receipt")
            },
            "base_score_receipt": {
                key: base_result[key]
                for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "apply_receipts", "restore_receipt")
            },
        },
        "compact_bank_receipt": compact["receipt"],
        "compact_bank_diagnostics": compact.get("diagnostics", {}),
        "compact_selected_nonbase_ids": list(compact["selected_nonbase_ids"]),
        "frozen_dsst_transports": [candidates_by_id[transport_id].to_dict() for transport_id in dsst_ids],
        "asre_path": asre_path,
        "structure_ok": structure_ok,
        "structure_receipts": structure_receipts,
        "counts": {
            "candidate_generated": int(synthesis_receipt["candidate_generated"]),
            "base_coordinate_conflict_rejected": int(synthesis_receipt["base_coordinate_conflict_rejected"]),
            "heap_offered": int(synthesis_receipt["heap_offered"]),
            "candidate_examined": int(synthesis_receipt["candidate_examined"]),
            "candidate_emitted": int(synthesis_receipt["candidate_emitted"]),
            "heap_peak": int(synthesis_receipt["heap_peak"]),
            "local_peak": int(synthesis_receipt["local_peak"]),
            "combined_peak": int(synthesis_receipt["combined_peak"]),
            "combined_peak_bound": int(synthesis_receipt["combined_peak_bound"]),
            "compact_nonbase_selected": int(compact["receipt"].get("nonbase_selected_count", 0)),
            "asre_exchange_count": len(asre_path.get("exchange_history", [])),
            "anchor_signed_score_forward_passes": int(anchor_result["forward_passes"]),
            "anchor_signed_score_backward_passes": int(anchor_result["backward_passes"]),
            "base_signed_score_forward_passes": int(base_result["forward_passes"]),
            "base_signed_score_backward_passes": int(base_result["backward_passes"]),
            "checkpoint_exports": 0,
            "candidate_bank_16k_reads": 0,
        },
        "timing_seconds": {
            "total": wall_seconds,
            "model_load": model_load_seconds,
            "streaming_synthesis": synthesis_seconds,
            "anchor_signed_scores": anchor_score_seconds,
            "base_signed_scores": base_score_seconds,
            "cpu_dsst_path": cpu_seconds,
            "structure": structure_seconds,
            "calibration": calibration_seconds,
        },
        "peak_cuda_memory_bytes": peak_memory,
        "audit_accessed": False,
    }
    runtime_state["phase"] = "freeze_result"
    args.output.mkdir(parents=True, exist_ok=False)
    result_path = args.output / "dsst_pilot_result.json"
    write_json(result_path, payload)
    result_sha = sha256_file(result_path)
    receipt = {
        "protocol": PROTOCOL,
        "phase": "result",
        "created_at": utc_now(),
        "dsst_pilot_result_sha256": result_sha,
        "reference_patch_sha256": payload["reference_patch_sha256"],
        "input_manifest_sha256": payload["input_manifest_sha256"],
        "source_manifest_sha256": payload["source_manifest_sha256"],
        **source_hashes(),
    }
    write_json(args.output / "result_receipt.json", receipt)
    write_json(
        args.output / "summary.json",
        {
            "protocol": PROTOCOL,
            "dsst_pilot_result_sha256": result_sha,
            "result_receipt_sha256": sha256_file(args.output / "result_receipt.json"),
            "gate": gate,
            "counts": payload["counts"],
            "timing_seconds": payload["timing_seconds"],
        },
    )
    runtime_state["phase"] = "complete"
    return payload


def write_failure_artifact(args: argparse.Namespace, exception: BaseException) -> Path:
    """Persist a bounded failure receipt without touching any audit artifact."""

    args.output.mkdir(parents=True, exist_ok=True)
    runtime_state = dict(getattr(args, "_runtime_state", {}))

    def existing_hash(path: Path) -> str | None:
        return sha256_file(path) if path.is_file() else None

    payload = {
        "protocol": PROTOCOL,
        "phase": runtime_state.get("phase", "unknown"),
        "created_at": utc_now(),
        "exception_type": type(exception).__name__,
        "exception": str(exception),
        "runtime_state": runtime_state,
        "anchor": args.anchor,
        "reference_patch": str(args.reference_patch),
        "reference_patch_sha256": existing_hash(args.reference_patch),
        "input_manifest": str(args.input_manifest),
        "input_manifest_sha256": existing_hash(args.input_manifest),
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": existing_hash(args.source_manifest),
        "source_hashes": source_hashes(),
        "audit_accessed": False,
    }
    failure_path = args.output / "failure.json"
    write_json(failure_path, payload)
    return failure_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--reference-patch", type=Path, required=True)
    parser.add_argument("--construction-inputs", type=Path, required=True)
    parser.add_argument("--calibration-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--max-cuda-memory-gib", type=float, default=70.0)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        payload = command_run(args)
    except Exception as exc:
        if isinstance(exc, FileExistsError):
            raise
        write_failure_artifact(args, exc)
        raise
    print(json.dumps({"output": str(args.output), "gate": payload["gate"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
