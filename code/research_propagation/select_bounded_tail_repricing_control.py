"""Bounded exact-tail repricing control for frozen SCR-AQCT selections.

This control is intentionally narrower than the SCR selector.  It keeps the
frozen SCR reliability prefix fixed for 120 transports, then reprices only the
last eight greedy steps against real calibration-segment NLL.  Freeze never
opens audit9/10; audit is a separate replay-only command.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from research_propagation.prepare_rc_aqct_segments import sha256_file, tensor_sha256
from research_propagation.root_lattice_code_transport import TransportCandidate, conditional_marginal
from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_BUDGET_TRANSPORTS,
    PackedTransport,
    apply_transport_selection,
    audit_batches,
    audit_packed_replay_structure,
    load_audit_inputs,
    load_checkpoint,
    mean_nll_segments,
    module_metadata_hash,
    restore_transport_selection,
    validate_selection_structure,
)
from research_propagation.select_risk_calibrated_code_transport import (
    PRIMARY_POLICY,
    build_policy_layout,
    load_v1_candidates,
    validate_rc_input_manifest,
)
from research_propagation.standalone_code_selection import canonical_layout_sha256


PROTOCOL = "bounded_exact_tail_repricing_control"
PROTOCOL_REPORT = "report/bounded_exact_tail_repricing_protocol_20260914-213825.md"
CONTROL_LABEL = "bounded_exact_tail_repricing"
SCR_LABEL = PRIMARY_POLICY
EXPECTED_SCR_FROZEN_SELECTION_SHA256 = "3df7a62d980a1ed903ce036df03a2a46cd95ec95bee6a432fd669cbf4838341d"
PREFIX_TRANSPORTS = 120
TAIL_STEPS = 8
TAIL_TOP_K = 8
MAX_CANDIDATE_STATES = TAIL_STEPS * TAIL_TOP_K
MAX_CANDIDATE_FORWARD_PASSES = 128
MAX_CUDA_MEMORY_GIB = 70.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_sha256(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def sha256_bytes(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


def require_single_cuda(max_cuda_memory_gib: float | None = MAX_CUDA_MEMORY_GIB) -> torch.device:
    """Enforce the preregistered single-card execution gate and memory cap."""

    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("bounded tail repricing requires exactly one visible CUDA device")
    device = torch.device("cuda:0")
    cap = MAX_CUDA_MEMORY_GIB if max_cuda_memory_gib is None else min(float(max_cuda_memory_gib), MAX_CUDA_MEMORY_GIB)
    total = int(torch.cuda.get_device_properties(device).total_memory)
    fraction = cap * 1024**3 / total
    if not 0.0 < fraction <= 1.0:
        raise ValueError("invalid CUDA memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    return device


def modules_with_qweight(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_scr_freeze(scr_selection: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    frozen_path = scr_selection / "frozen_selection.json"
    receipt_path = scr_selection / "freeze_receipt.json"
    frozen = load_json(frozen_path)
    receipt = load_json(receipt_path)
    frozen_hash = sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("SCR frozen selection receipt hash mismatch")
    if frozen_hash != EXPECTED_SCR_FROZEN_SELECTION_SHA256:
        raise ValueError("SCR frozen selection does not match the protocol-pinned hash")
    if receipt.get("audit_inputs_loaded") is not False:
        raise ValueError("SCR receipt does not prove pre-audit freezing")
    if frozen.get("primary_policy") != PRIMARY_POLICY or PRIMARY_POLICY not in frozen.get("selections", {}):
        raise ValueError("SCR frozen selection lacks reliability primary policy")
    return frozen, receipt, {"scr_frozen_selection_sha256": frozen_hash, "scr_freeze_receipt_sha256": sha256_file(receipt_path)}


def candidate_by_id(candidates: Sequence[PackedTransport]) -> dict[str, PackedTransport]:
    result = {candidate.id: candidate for candidate in candidates}
    if len(result) != len(candidates):
        raise ValueError("duplicate V1 candidate ids")
    return result


def reliability_ids_from_scr(scr_frozen: Mapping[str, Any]) -> list[str]:
    ids = [str(value) for value in scr_frozen["selections"][PRIMARY_POLICY]["transport_ids"]]
    if len(ids) < DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError("SCR reliability selection must contain at least 128 transports")
    return ids[:DEFAULT_BUDGET_TRANSPORTS]


def _selected_state(selected: Sequence[TransportCandidate]) -> tuple[set[str], set[tuple[str, int, int, int]], set[tuple[str, int]]]:
    conflict_keys: set[str] = set()
    coordinates: set[tuple[str, int, int, int]] = set()
    rows: set[tuple[str, int]] = set()
    for item in selected:
        conflict_keys.update(item.conflict_keys)
        coordinates.update((item.coord_a, item.coord_b))
        rows.add((item.coord_a[0], item.coord_a[1]))
    return conflict_keys, coordinates, rows


def is_feasible_tail_candidate(selected: Sequence[TransportCandidate], candidate: TransportCandidate) -> bool:
    conflict_keys, coordinates, rows = _selected_state(selected)
    if set(candidate.conflict_keys).intersection(conflict_keys):
        return False
    if candidate.coord_a in coordinates or candidate.coord_b in coordinates:
        return False
    return (candidate.coord_a[0], candidate.coord_a[1]) not in rows


def predicted_robust_marginal(selected: Sequence[TransportCandidate], candidate: PackedTransport) -> float:
    return max(conditional_marginal(selected, candidate.to_root_candidate(), mode="reliability"))


def rank_reliability_tail_topk(
    candidates: Sequence[PackedTransport],
    selected_ids: Sequence[str],
    *,
    top_k: int = TAIL_TOP_K,
) -> list[dict[str, Any]]:
    by_id = candidate_by_id(candidates)
    selected = [by_id[str(item)].to_root_candidate() for item in selected_ids]
    scored: list[tuple[float, str, PackedTransport]] = []
    for candidate in candidates:
        if candidate.id in set(selected_ids):
            continue
        core = candidate.to_root_candidate()
        if is_feasible_tail_candidate(selected, core):
            scored.append((predicted_robust_marginal(selected, candidate), candidate.id, candidate))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [
        {"transport_id": candidate.id, "predicted_robust_marginal": float(score)}
        for score, _id, candidate in scored[:top_k]
    ]


def bounded_tail_repricing(
    candidates: Sequence[PackedTransport],
    reliability_transport_ids: Sequence[str],
    evaluate_ids: Callable[[Sequence[str]], float],
    *,
    prefix_transports: int = PREFIX_TRANSPORTS,
    tail_steps: int = TAIL_STEPS,
    top_k: int = TAIL_TOP_K,
) -> dict[str, Any]:
    """Freeze SCR prefix and choose each tail transport by exact calibration NLL."""

    if prefix_transports + tail_steps > len(reliability_transport_ids):
        raise ValueError("SCR reliability ids do not cover requested prefix+tail")
    by_id = candidate_by_id(candidates)
    selected_ids = [str(item) for item in reliability_transport_ids[:prefix_transports]]
    missing = [item for item in selected_ids if item not in by_id]
    if missing:
        raise ValueError(f"SCR prefix references unknown V1 candidates: {missing[:3]}")
    steps = []
    candidate_states = 0
    for step_index in range(tail_steps):
        ranked = rank_reliability_tail_topk(candidates, selected_ids, top_k=top_k)
        if not ranked:
            raise ValueError("no feasible tail candidates remain")
        evaluated = []
        for rank, row in enumerate(ranked):
            trial_ids = [*selected_ids, str(row["transport_id"])]
            nll = float(evaluate_ids(trial_ids))
            evaluated.append(
                {
                    "rank": rank,
                    "transport_id": str(row["transport_id"]),
                    "predicted_robust_marginal": float(row["predicted_robust_marginal"]),
                    "calibration_average_nll": nll,
                }
            )
        candidate_states += len(evaluated)
        if candidate_states > MAX_CANDIDATE_STATES:
            raise ValueError("bounded tail repricing exceeded candidate-state budget")
        chosen = min(evaluated, key=lambda item: (item["calibration_average_nll"], item["transport_id"]))
        selected_ids.append(str(chosen["transport_id"]))
        steps.append(
            {
                "step": step_index,
                "selected_prefix_length_before_step": prefix_transports + step_index,
                "ranked_top_k": ranked,
                "evaluated": evaluated,
                "chosen": chosen,
            }
        )
    return {
        "transport_ids": selected_ids,
        "fixed_prefix_transport_ids": [str(item) for item in reliability_transport_ids[:prefix_transports]],
        "steps": steps,
        "candidate_states": candidate_states,
        "candidate_forward_passes": candidate_states * 2,
        "top_k": top_k,
        "tail_steps": tail_steps,
        "prefix_transports": prefix_transports,
    }


def evaluate_transports_nll(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    transports: Sequence[PackedTransport],
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
    originals: dict[str, torch.Tensor] = {}
    apply_receipts: list[dict[str, Any]] = []
    restore_receipt: dict[str, Any] = {}
    try:
        originals, apply_receipts = apply_transport_selection(modules, transports, module_infeatures=module_infeatures)
        nll = mean_nll_segments(model, segments, device)
    finally:
        restore_receipt = restore_transport_selection(modules, originals)
    return nll, {"apply_receipts": apply_receipts, "restore_receipt": restore_receipt}


def expected_audit_hashes_from_manifest(input_manifest: Mapping[str, Any]) -> dict[str, str]:
    audit = input_manifest["audit"]
    return {
        "expected_audit_inputs_sha256": str(audit["file_sha256"]),
        "expected_audit_input_ids_tensor_sha256": str(audit["input_ids_tensor_sha256"]),
    }


def validate_scr_binding(
    *,
    scr_selection: Path,
    scr_frozen: Mapping[str, Any],
    scr_hashes: Mapping[str, str],
    v1_candidates: Path,
    source_manifest: Path,
    input_manifest: Path,
    checked_input_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    if scr_frozen.get("v1_candidates_sha256") != sha256_file(v1_candidates):
        raise ValueError("SCR frozen selection does not bind supplied V1 candidates")
    if scr_frozen.get("manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("SCR source manifest hash mismatch")
    if scr_frozen.get("input_manifest_sha256") != sha256_file(input_manifest):
        raise ValueError("SCR input manifest hash mismatch")
    if scr_frozen.get("calibration_inputs_sha256") != checked_input_manifest["calibration"]["file_sha256"]:
        raise ValueError("SCR calibration file hash differs from input manifest")
    if scr_frozen.get("expected_audit_inputs_sha256") != checked_input_manifest["audit"]["file_sha256"]:
        raise ValueError("SCR expected audit hash differs from input manifest")
    return {
        **dict(scr_hashes),
        "scr_selection": str(scr_selection),
        "scr_selection_dir_listing_sha256": json_sha256(sorted(path.name for path in scr_selection.iterdir())),
    }


def write_frozen_control(
    *,
    output: Path,
    anchor: str,
    v1_candidates_path: Path,
    scr_selection: Path,
    source_manifest: Path,
    input_manifest_path: Path,
    checked_input_manifest: Mapping[str, Any],
    scr_binding: Mapping[str, Any],
    candidates: Sequence[PackedTransport],
    selected: Mapping[str, Any],
    scr_reliability_ids: Sequence[str],
    calibration_inputs: Path,
    calibration_anchor_nll: float,
    calibration_selected_nll: float,
    module_infeatures: Mapping[str, int],
    module_metadata_hashes: Mapping[str, str],
    timing: Mapping[str, float],
    counts: Mapping[str, Any],
    prefix_transports: int = PREFIX_TRANSPORTS,
    tail_steps: int = TAIL_STEPS,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    by_id = candidate_by_id(candidates)
    policies = {
        CONTROL_LABEL: {"transport_ids": list(selected["transport_ids"]), "alpha": None},
        SCR_LABEL: {"transport_ids": list(scr_reliability_ids[: DEFAULT_BUDGET_TRANSPORTS]), "alpha": None},
    }
    layout, selections, code_counts = build_policy_layout(policies, by_id, module_infeatures)
    structure = validate_selection_structure(
        selections={CONTROL_LABEL: selections[CONTROL_LABEL], SCR_LABEL: selections[SCR_LABEL]},
        candidate_by_id=by_id,
        module_infeatures=module_infeatures,
        budget_transports=DEFAULT_BUDGET_TRANSPORTS,
    )
    audit_hashes = expected_audit_hashes_from_manifest(checked_input_manifest)
    frozen = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": utc_now(),
        "anchor": anchor,
        "source_manifest": str(source_manifest),
        "manifest_sha256": sha256_file(source_manifest),
        "input_manifest": str(input_manifest_path),
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "v1_candidates": str(v1_candidates_path),
        "v1_candidates_sha256": sha256_file(v1_candidates_path),
        "scr_selection": str(scr_selection),
        "scr_binding": dict(scr_binding),
        "calibration_inputs": str(calibration_inputs),
        "calibration_inputs_sha256": sha256_file(calibration_inputs),
        **audit_hashes,
        "primary_control": CONTROL_LABEL,
        "baseline_control": SCR_LABEL,
        "budget": DEFAULT_BUDGET_TRANSPORTS * 2,
        "transport_budget": DEFAULT_BUDGET_TRANSPORTS,
        "prefix_transports": prefix_transports,
        "tail_steps": tail_steps,
        "atom_count": sum(int(entry["stop"]) - int(entry["start"]) for entry in layout),
        "actual_code_counts": code_counts,
        "layout": layout,
        "layout_sha256": canonical_layout_sha256(layout),
        "selections": selections,
        "bounded_tail": dict(selected),
        "calibration": {
            "anchor_average_nll": float(calibration_anchor_nll),
            "bounded_tail_average_nll": float(calibration_selected_nll),
            "anchor_referenced_delta": float(calibration_selected_nll - calibration_anchor_nll),
        },
        "structure_receipts": structure,
        "module_metadata_hashes": dict(sorted(module_metadata_hashes.items())),
        "orchestrator_source_sha256": sha256_file(Path(__file__)),
        "core_source_sha256": sha256_file(Path(__file__).with_name("root_lattice_code_transport.py")),
        "timing_seconds": dict(timing),
        "counts": dict(counts),
        "audit_data_accessed_before_freeze_sha": False,
        "checkpoint_exports": 0,
        "selection_frozen_at_unix": time.time(),
    }
    frozen_path = output / "frozen_selection.json"
    write_json(frozen_path, frozen)
    receipt = {
        "scope": "bounded exact-tail repricing immutable freeze receipt; audit9/10 not accessed",
        "created_at": utc_now(),
        "frozen_selection_sha256": sha256_file(frozen_path),
        "expected_audit_inputs_sha256": audit_hashes["expected_audit_inputs_sha256"],
        "audit_inputs_loaded": False,
        "candidate_states": int(selected["candidate_states"]),
        "candidate_forward_passes": int(selected["candidate_forward_passes"]),
        "checkpoint_exports": 0,
    }
    write_json(output / "freeze_receipt.json", receipt)
    write_json(
        output / "summary.json",
        {
            "primary_control": CONTROL_LABEL,
            "frozen_selection_sha256": receipt["frozen_selection_sha256"],
            "candidate_states": int(selected["candidate_states"]),
            "candidate_forward_passes": int(selected["candidate_forward_passes"]),
        },
    )
    return frozen


def verify_frozen_before_audit(
    selection: Path,
    *,
    audit_inputs: Path | None = None,
    verify_audit_hash: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    frozen_path = selection / "frozen_selection.json"
    receipt_path = selection / "freeze_receipt.json"
    frozen = load_json(frozen_path)
    receipt = load_json(receipt_path)
    frozen_hash = sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("bounded-tail freeze receipt hash mismatch")
    if receipt.get("audit_inputs_loaded") is not False:
        raise ValueError("bounded-tail receipt does not prove audit isolation")
    if frozen.get("orchestrator_source_sha256") != sha256_file(Path(__file__)):
        raise ValueError("bounded-tail orchestrator source hash changed")
    if frozen.get("core_source_sha256") != sha256_file(Path(__file__).with_name("root_lattice_code_transport.py")):
        raise ValueError("root lattice core source hash changed")
    if frozen.get("manifest_sha256") != sha256_file(Path(frozen["source_manifest"])):
        raise ValueError("source manifest hash changed")
    if frozen.get("input_manifest_sha256") != sha256_file(Path(frozen["input_manifest"])):
        raise ValueError("input manifest hash changed")
    if frozen.get("v1_candidates_sha256") != sha256_file(Path(frozen["v1_candidates"])):
        raise ValueError("V1 candidates hash changed")
    scr_frozen, _scr_receipt, scr_hashes = load_scr_freeze(Path(frozen["scr_selection"]))
    if scr_hashes["scr_frozen_selection_sha256"] != frozen["scr_binding"]["scr_frozen_selection_sha256"]:
        raise ValueError("SCR frozen selection changed")
    if scr_hashes["scr_freeze_receipt_sha256"] != frozen["scr_binding"]["scr_freeze_receipt_sha256"]:
        raise ValueError("SCR freeze receipt changed")
    if scr_frozen.get("v1_candidates_sha256") != frozen.get("v1_candidates_sha256"):
        raise ValueError("SCR/V1 candidate binding changed")
    if audit_inputs is not None and verify_audit_hash and sha256_file(audit_inputs) != frozen["expected_audit_inputs_sha256"]:
        raise ValueError("audit9/10 file hash does not match frozen commitment")
    return frozen, receipt, frozen_hash


def ensure_audit_output(target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    audit_path = target / "audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    return audit_path


def write_failure_artifact(output: Path, *, stage: str, error: BaseException) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / f"failure_{stage}_{int(time.time() * 1_000_000)}.json",
        {"stage": stage, "error": repr(error), "created_at": utc_now(), "full_evaluation_allowed": False},
    )


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    try:
        checked_input = validate_rc_input_manifest(
            args.input_manifest,
            anchor=args.anchor,
            calibration_inputs=args.calibration_inputs,
            audit_inputs=None,
            hash_supplied_files=True,
        )
        scr_frozen, _scr_receipt, scr_hashes = load_scr_freeze(args.scr_selection)
        scr_binding = validate_scr_binding(
            scr_selection=args.scr_selection,
            scr_frozen=scr_frozen,
            scr_hashes=scr_hashes,
            v1_candidates=args.v1_candidates,
            source_manifest=args.source_manifest,
            input_manifest=args.input_manifest,
            checked_input_manifest=checked_input,
        )
        candidates = load_v1_candidates(args.v1_candidates)
        by_id = candidate_by_id(candidates)
        scr_reliability_ids = reliability_ids_from_scr(scr_frozen)
        device = require_single_cuda(args.max_cuda_memory_gib)
        model, _ = load_checkpoint(args.anchor, loader=args.loader, dtype=torch.bfloat16, device=device, gptq_backend=args.gptq_backend)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = modules_with_qweight(model)
        module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
        metadata_hashes = {name: module_metadata_hash(module) for name, module in modules.items()}
        calibration_ids = load_audit_inputs(args.calibration_inputs)
        calibration_segments = audit_batches(calibration_ids)
        calibration_anchor_nll = mean_nll_segments(model, calibration_segments, device)
        evaluation_receipts: list[dict[str, Any]] = []

        def evaluate_ids(ids: Sequence[str]) -> float:
            transports = [by_id[str(item)] for item in ids]
            nll, receipt = evaluate_transports_nll(model, modules, transports, calibration_segments, device)
            evaluation_receipts.append({"transport_count": len(ids), "nll": nll, "receipt": receipt})
            return nll

        repricing_started = time.perf_counter()
        selected = bounded_tail_repricing(candidates, scr_reliability_ids, evaluate_ids)
        repricing_seconds = time.perf_counter() - repricing_started
        if selected["candidate_forward_passes"] > MAX_CANDIDATE_FORWARD_PASSES:
            raise ValueError("bounded tail repricing exceeded candidate forward-pass budget")
        calibration_selected_nll = float(selected["steps"][-1]["chosen"]["calibration_average_nll"])
        timing = {
            "tail_repricing": repricing_seconds,
            "total_to_freeze": time.perf_counter() - started,
        }
        counts = {
            "candidate_count": len(candidates),
            "candidate_states": int(selected["candidate_states"]),
            "candidate_forward_passes": int(selected["candidate_forward_passes"]),
            "anchor_forward_passes": len(calibration_segments),
            "final_selection_forward_passes": 0,
            "checkpoint_exports": 0,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        frozen = write_frozen_control(
            output=args.output,
            anchor=args.anchor,
            v1_candidates_path=args.v1_candidates,
            scr_selection=args.scr_selection,
            source_manifest=args.source_manifest,
            input_manifest_path=args.input_manifest,
            checked_input_manifest=checked_input,
            scr_binding=scr_binding,
            candidates=candidates,
            selected={**selected, "step_evaluation_receipts": evaluation_receipts},
            scr_reliability_ids=scr_reliability_ids,
            calibration_inputs=args.calibration_inputs,
            calibration_anchor_nll=calibration_anchor_nll,
            calibration_selected_nll=calibration_selected_nll,
            module_infeatures=module_infeatures,
            module_metadata_hashes=metadata_hashes,
            timing=timing,
            counts=counts,
        )
        print(json.dumps({"control": CONTROL_LABEL, "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json")}, indent=2))
        return {"full_frozen": frozen}
    except Exception as exc:
        write_failure_artifact(args.output, stage="freeze", error=exc)
        raise


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    target = args.output if args.output is not None else args.selection
    audit_path = ensure_audit_output(target)
    started = time.perf_counter()
    try:
        frozen, receipt, frozen_hash = verify_frozen_before_audit(args.selection, audit_inputs=args.audit_inputs, verify_audit_hash=False)
        device = require_single_cuda(args.max_cuda_memory_gib)
        model, _ = load_checkpoint(
            frozen["anchor"],
            loader=args.loader,
            dtype=torch.bfloat16,
            device=device,
            gptq_backend=args.gptq_backend,
        )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = modules_with_qweight(model)
        expected_metadata = frozen.get("module_metadata_hashes", {})
        if expected_metadata:
            current_metadata = {name: module_metadata_hash(modules[name]) for name in expected_metadata}
            if current_metadata != expected_metadata:
                raise ValueError("loaded model metadata differs from bounded-tail freeze")
        audit_access_started_at_unix = time.time()
        audit_inputs_sha256 = sha256_file(args.audit_inputs)
        if audit_inputs_sha256 != frozen["expected_audit_inputs_sha256"]:
            raise ValueError("audit9/10 file hash does not match frozen commitment")
        audit_ids = load_audit_inputs(args.audit_inputs)
        audit_tensor_sha = tensor_sha256(audit_ids)
        if audit_tensor_sha != frozen["expected_audit_input_ids_tensor_sha256"]:
            raise ValueError("audit9/10 tensor hash does not match frozen commitment")
        audit_segments = audit_batches(audit_ids)
        candidates = load_v1_candidates(Path(frozen["v1_candidates"]))
        by_id = candidate_by_id(candidates)
        policies = {
            CONTROL_LABEL: [by_id[str(item)] for item in frozen["selections"][CONTROL_LABEL]["transport_ids"]],
            SCR_LABEL: [by_id[str(item)] for item in frozen["selections"][SCR_LABEL]["transport_ids"]],
        }
        structure = {label: audit_packed_replay_structure(modules, transports) for label, transports in policies.items()}
        anchor_nll = mean_nll_segments(model, audit_segments, device)
        rows = {}
        for label, transports in policies.items():
            segment_nll = []
            receipts = []
            for segment in audit_segments:
                nll, replay_receipt = evaluate_transports_nll(model, modules, transports, [segment], device)
                segment_nll.append(nll)
                receipts.append(replay_receipt)
            rows[label] = {
                "segment_nll": segment_nll,
                "average_nll": float(sum(segment_nll) / len(segment_nll)),
                "anchor_average_nll": anchor_nll,
                "anchor_referenced_delta": float(sum(segment_nll) / len(segment_nll) - anchor_nll),
                "replay_receipts": receipts,
            }
        payload = {
            "scope": "bounded exact-tail repricing audit9/10; frozen replay only, no reselection",
            "created_at": utc_now(),
            "frozen_selection_sha256": frozen_hash,
            "freeze_receipt_sha256": sha256_file(args.selection / "freeze_receipt.json"),
            "receipt_seen": receipt,
            "audit_inputs_sha256": audit_inputs_sha256,
            "audit_input_ids_tensor_sha256": audit_tensor_sha,
            "audit_data_access_started_at_unix": audit_access_started_at_unix,
            "frozen_before_audit_data_access": float(frozen["selection_frozen_at_unix"]) <= audit_access_started_at_unix,
            "anchor_average_nll": anchor_nll,
            "audit": rows,
            "structure_receipts": structure,
            "counts": {
                "anchor_forward_passes": len(audit_segments),
                "policy_forward_passes": len(policies) * len(audit_segments),
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
            "timing_seconds": {"total_audit": time.perf_counter() - started},
        }
        write_json(audit_path, payload)
        print(json.dumps({"control": CONTROL_LABEL, "audit_json": str(audit_path)}, indent=2))
        return payload
    except Exception as exc:
        write_failure_artifact(target, stage="audit", error=exc)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--v1-candidates", type=Path, required=True)
    freeze.add_argument("--scr-selection", type=Path, required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--calibration-inputs", type=Path, required=True, help="physically separate exact [2,2048] segment7/8 file")
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--max-cuda-memory-gib", type=float, default=MAX_CUDA_MEMORY_GIB)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.set_defaults(func=command_freeze)
    audit = sub.add_parser("audit")
    audit.add_argument("--selection", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True, help="physically separate exact [2,2048] segment9/10 file")
    audit.add_argument("--output", type=Path)
    audit.add_argument("--max-cuda-memory-gib", type=float, default=MAX_CUDA_MEMORY_GIB)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.set_defaults(func=command_audit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
