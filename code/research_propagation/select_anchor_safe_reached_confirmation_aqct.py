"""ASRE clean-confirmation AQCT selector orchestration.

The module implements the confirmation protocol in
``report/anchor_safe_reached_exchange_confirmation_protocol_20260915-091602.md``.
Freeze uses only construction26/27 and calibration28/29.  Audit30/31 is
accepted only after local freeze and cross-model peer gate receipts are sealed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation import prepare_asre_confirmation_segments as preparer
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.anchor_safe_reached_exchange import anchor_safe_reached_exchange_path
from research_propagation.reached_state_exchange import reached_state_exchange_path
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates
from research_propagation.state_hull_exchange import state_hull_exchange_path


PROTOCOL = "anchor_safe_reached_exchange_confirmation"
PROTOCOL_REPORT = "report/anchor_safe_reached_exchange_confirmation_protocol_20260915-091602.md"
K_GRID = (0, 1, 2, 4, 8, 16)
CONSTRUCTION_SEGMENTS = (26, 27)
CALIBRATION_SEGMENTS = (28, 29)
AUDIT_SEGMENTS = (30, 31)
FRESH_METHODS = ("asre", "fresh_bc", "fresh_stale", "fresh_shre")
CONTROL_ORACLE_LABELS = (
    "fresh_bc",
    "fresh_stale",
    "fresh_shre",
    "legacy_bc_rse_frozen",
    "legacy_rse_frozen",
    "singleton",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return bcrse.read_json(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bcrse.write_json(path, payload)


def average(row: Mapping[str, Any]) -> float:
    if "average_nll" in row:
        return float(row["average_nll"])
    values = [float(value) for value in row["segment_nll"]]
    return sum(values) / len(values)


def source_hashes() -> dict[str, str]:
    base = Path(__file__).with_name
    return {
        "protocol_report_hash": bcrse.sha256_file(Path(PROTOCOL_REPORT)),
        "selector_source_hash": bcrse.sha256_file(Path(__file__)),
        "preparer_source_hash": bcrse.sha256_file(Path(preparer.__file__)),
        "asre_core_source_hash": bcrse.sha256_file(base("anchor_safe_reached_exchange.py")),
        "shre_core_source_hash": bcrse.sha256_file(base("state_hull_exchange.py")),
        "rse_core_source_hash": bcrse.sha256_file(base("reached_state_exchange.py")),
        "bc_rse_orchestrator_source_hash": bcrse.sha256_file(Path(bcrse.__file__)),
    }


def split_spec() -> dict[str, list[int]]:
    return {"construction": list(CONSTRUCTION_SEGMENTS), "calibration": list(CALIBRATION_SEGMENTS), "audit": list(AUDIT_SEGMENTS)}


def preparer_split_spec() -> dict[str, list[int]]:
    return {
        "construction": list(preparer.CONSTRUCTION_LOGICAL_SEGMENTS),
        "calibration": list(preparer.CALIBRATION_LOGICAL_SEGMENTS),
        "audit": list(preparer.AUDIT_LOGICAL_SEGMENTS),
    }


def _path_matches(left: Any, right: Path) -> bool:
    try:
        return Path(str(left)).resolve() == right.resolve()
    except OSError:
        return False


def validate_confirmation_manifest_freeze(
    path: Path,
    *,
    anchor: str,
    construction_inputs: Path,
    calibration_inputs: Path,
) -> dict[str, Any]:
    manifest = read_json(path)
    manifest = preparer.validate_freeze_manifest(path, anchor=anchor, verify_non_audit_files=True)
    expected = {
        "construction": (preparer.CONSTRUCTION_LOGICAL_SEGMENTS, construction_inputs),
        "calibration": (preparer.CALIBRATION_LOGICAL_SEGMENTS, calibration_inputs),
    }
    for split, (segments, supplied) in expected.items():
        section = manifest.get(split)
        if not isinstance(section, Mapping):
            raise ValueError(f"confirmation input manifest missing {split}")
        if tuple(section.get("logical_segments", ())) != tuple(segments):
            raise ValueError(f"confirmation input manifest {split} logical segments mismatch")
        if Path(str(section.get("path", ""))).resolve() != supplied.resolve():
            raise ValueError(f"supplied {split} path differs from input manifest")
        if bcrse.sha256_file(supplied) != section.get("file_sha256"):
            raise ValueError(f"supplied {split} file hash mismatch")
        tensor = bcrse.load_two_segment_inputs(supplied)
        if bcrse.tensor_sha256(tensor) != section.get("input_ids_tensor_sha256"):
            raise ValueError(f"supplied {split} tensor hash mismatch")
    sealed = manifest.get("sealed_audit")
    if not isinstance(sealed, Mapping):
        raise ValueError("confirmation input manifest missing sealed_audit spec")
    if tuple(sealed.get("logical_segments", ())) != tuple(AUDIT_SEGMENTS):
        raise ValueError("confirmation input manifest audit logical segments mismatch")
    forbidden = {"file_sha256", "input_ids_tensor_sha256"}
    if forbidden.intersection(sealed):
        raise ValueError("freeze manifest sealed_audit must not contain audit hashes")
    for key in ("path", "receipt_path", "audit_result_target"):
        if key not in sealed:
            raise ValueError(f"sealed_audit missing {key}")
        if Path(str(sealed[key])).exists():
            raise ValueError(f"sealed_audit {key} already exists")
    return manifest


def validate_audit_manifest_and_receipt(
    manifest_path: Path,
    *,
    anchor: str,
    audit_inputs: Path,
    audit_receipt: Path,
    peer_gate: Path,
) -> dict[str, Any]:
    manifest = preparer.validate_freeze_manifest(manifest_path, anchor=anchor, verify_non_audit_files=False)
    if manifest.get("anchor_tokenizer") not in (None, anchor):
        raise ValueError("confirmation input manifest anchor/tokenizer mismatch")
    receipt = read_json(audit_receipt)
    if receipt.get("protocol") != preparer.PROTOCOL or receipt.get("phase") != "materialize-audit":
        raise ValueError("audit receipt protocol/phase mismatch")
    if receipt.get("manifest_sha256") != bcrse.sha256_file(manifest_path):
        raise ValueError("audit receipt manifest hash mismatch")
    if receipt.get("peer_gate_sha256") != bcrse.sha256_file(peer_gate):
        raise ValueError("audit receipt peer gate hash mismatch")
    sealed = manifest["sealed_audit"]
    preparer_hashes = preparer.source_hashes()
    for key in ("preparer_source_sha256", "selector_source_sha256"):
        if key in receipt and receipt[key] != preparer_hashes[key]:
            raise ValueError(f"audit receipt {key} mismatch")
    if "sealed_audit_spec_sha256" in receipt and receipt["sealed_audit_spec_sha256"] != preparer.json_sha256(sealed):
        raise ValueError("audit receipt sealed_audit_spec_sha256 mismatch")
    if Path(str(receipt.get("audit_path", ""))).resolve() != audit_inputs.resolve():
        raise ValueError("audit receipt path mismatch")
    if Path(str(sealed["path"])).resolve() != audit_inputs.resolve():
        raise ValueError("audit tensor path differs from sealed manifest")
    if Path(str(sealed["receipt_path"])).resolve() != audit_receipt.resolve():
        raise ValueError("audit receipt path differs from sealed manifest")
    if tuple(receipt.get("logical_segments", ())) != tuple(AUDIT_SEGMENTS):
        raise ValueError("audit receipt logical segments mismatch")
    if list(receipt.get("shape", [])) != [2, preparer.SEQLEN]:
        raise ValueError("audit receipt shape mismatch")
    file_sha = bcrse.sha256_file(audit_inputs)
    if receipt.get("file_sha256") != file_sha:
        raise ValueError("audit tensor file hash mismatch")
    tensor = bcrse.load_two_segment_inputs(audit_inputs)
    tensor_sha = bcrse.tensor_sha256(tensor)
    if receipt.get("input_ids_tensor_sha256") != tensor_sha:
        raise ValueError("audit tensor content hash mismatch")
    return {"manifest": manifest, "receipt": receipt, "audit_inputs_sha256": file_sha, "audit_input_ids_tensor_sha256": tensor_sha}


def split_file_receipt(manifest: Mapping[str, Any], split: str, path: Path) -> dict[str, str]:
    section = manifest[split]
    if Path(str(section["path"])).resolve() != path.resolve():
        raise ValueError(f"{split} path differs from manifest")
    file_sha = bcrse.sha256_file(path)
    if file_sha != section["file_sha256"]:
        raise ValueError(f"{split} file hash mismatch")
    tensor = bcrse.load_two_segment_inputs(path)
    tensor_sha = bcrse.tensor_sha256(tensor)
    if tensor_sha != section["input_ids_tensor_sha256"]:
        raise ValueError(f"{split} tensor hash mismatch")
    return {f"{split}_inputs_sha256": file_sha, f"{split}_input_ids_tensor_sha256": tensor_sha}


def prefix_selections(path: Mapping[str, Any], prefix: str) -> dict[str, dict[str, Any]]:
    return {
        f"{prefix}_k{k}": {
            "transport_ids": list(path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_k": int(k),
            "applied_exchanges": int(path["prefix_selections"][str(k)].get("applied_exchanges", min(k, len(path.get("exchange_history", []))))),
        }
        for k in K_GRID
    }


def choose_method_k(calibration: Mapping[str, Mapping[str, Any]], method: str) -> dict[str, Any]:
    rows = []
    for k in K_GRID:
        label = f"{method}_k{k}"
        rows.append((average(calibration[label]), k, label))
    avg, k, label = min(rows, key=lambda item: (item[0], item[1]))
    return {"label": label, "k": int(k), "average_nll": float(avg)}


def load_legacy_bc_selection(path: Path) -> dict[str, Any]:
    frozen_path = path / "frozen_selection.json"
    receipt_path = path / "freeze_receipt.json"
    frozen = read_json(frozen_path)
    receipt = read_json(receipt_path)
    frozen_sha = bcrse.sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_sha:
        raise ValueError("legacy BC-RSE receipt hash mismatch")
    label = str(frozen.get("chosen_bc", {}).get("label", ""))
    if label not in frozen.get("selections", {}):
        raise ValueError("legacy BC-RSE frozen lacks chosen_bc selection")
    ids = bcrse.transport_ids_from_selection(frozen["selections"][label])
    if len(ids) != bcrse.DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError("legacy BC-RSE chosen selection must contain 128 transports")
    return {
        "label": label,
        "transport_ids": ids,
        "frozen_sha256": frozen_sha,
        "receipt_sha256": bcrse.sha256_file(receipt_path),
        "path": str(path),
    }


def load_replay_candidate_union(base_candidates: Sequence[Any], legacy_rse_selection: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    legacy_candidates = bcrse.load_prior_rse_candidates(legacy_rse_selection)
    merged = bcrse.merge_candidate_banks(base_candidates, legacy_candidates)
    candidates_path = legacy_rse_selection / "candidates.json"
    return merged, {"legacy_rse_candidates": str(candidates_path), "legacy_rse_candidates_sha256": bcrse.sha256_file(candidates_path)}


def build_fresh_paths(
    root_candidates: Sequence[Any],
    *,
    base_ids: Sequence[str],
    anchor_scores: Mapping[str, Sequence[float]],
    base_scores: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    return {
        "asre": anchor_safe_reached_exchange_path(
            root_candidates,
            base_ids=base_ids,
            anchor_scores_by_id=anchor_scores,
            base_scores_by_id=base_scores,
            prefix_radii=K_GRID,
        ),
        "fresh_bc": reached_state_exchange_path(
            root_candidates,
            base_ids=base_ids,
            reached_scores_by_id=base_scores,
            anchor_scores_by_id=anchor_scores,
            prefix_radii=K_GRID,
        ),
        "fresh_stale": reached_state_exchange_path(
            root_candidates,
            base_ids=base_ids,
            reached_scores_by_id=anchor_scores,
            anchor_scores_by_id=anchor_scores,
            prefix_radii=K_GRID,
        ),
        "fresh_shre": state_hull_exchange_path(
            root_candidates,
            base_ids=base_ids,
            anchor_scores_by_id=anchor_scores,
            base_scores_by_id=base_scores,
            prefix_radii=K_GRID,
        ),
    }


def local_gate(
    calibration: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[str, Any]],
    chosen: Mapping[str, Mapping[str, Any]],
    *,
    structure_ok: bool,
) -> dict[str, Any]:
    asre_choice = chosen["asre"]
    asre_row = calibration[asre_choice["label"]]
    asre_avg = average(asre_row)
    base = calibration["base_k0"]
    anchor = calibration["anchor"]
    fresh_bc = calibration[chosen["fresh_bc"]["label"]]
    fresh_stale = calibration[chosen["fresh_stale"]["label"]]
    fresh_shre = calibration[chosen["fresh_shre"]["label"]]
    controls = [fresh_bc, fresh_stale, fresh_shre, calibration["legacy_bc_rse_frozen"], calibration["legacy_rse_frozen"], calibration["singleton"]]
    checks = {
        "asre_k_positive": int(asre_choice["k"]) > 0,
        "asre_differs_from_base": set(selections[asre_choice["label"]]["transport_ids"]) != set(selections["base_k0"]["transport_ids"]),
        "asre_beats_base_average": asre_avg < average(base),
        "asre_each_segment_within_base_1p001": all(float(v) <= float(b) * 1.001 for v, b in zip(asre_row["segment_nll"], base["segment_nll"])),
        "asre_beats_anchor_average": asre_avg < average(anchor),
        "asre_beats_fresh_stale_average": asre_avg < average(fresh_stale),
        "asre_beats_fresh_shre_average": asre_avg < average(fresh_shre),
        "asre_within_1p001_fresh_bc": asre_avg <= average(fresh_bc) * 1.001,
        "asre_within_1p001_control_oracle": asre_avg <= min(average(row) for row in controls) * 1.001,
        "structure_hash_restore_output_checks": bool(structure_ok),
    }
    return {"passed": all(checks.values()), "checks": checks, "asre_average_nll": asre_avg}


def audit_gate(
    audit: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[str, Any]],
    chosen: Mapping[str, Mapping[str, Any]],
    *,
    structure_ok: bool,
) -> dict[str, Any]:
    asre_label = chosen["asre"]["label"]
    asre_row = audit[asre_label]
    asre_avg = average(asre_row)
    base = audit["base_k0"]
    fresh_bc = audit[chosen["fresh_bc"]["label"]]
    fresh_stale = audit[chosen["fresh_stale"]["label"]]
    fresh_shre = audit[chosen["fresh_shre"]["label"]]
    controls = [fresh_bc, fresh_stale, fresh_shre, audit["legacy_bc_rse_frozen"], audit["legacy_rse_frozen"], audit["singleton"]]
    checks = {
        "asre_beats_base_average": asre_avg < average(base),
        "asre_each_segment_within_base_1p001": all(float(v) <= float(b) * 1.001 for v, b in zip(asre_row["segment_nll"], base["segment_nll"])),
        "asre_beats_anchor_average": asre_avg < average(audit["anchor"]),
        "asre_beats_fresh_stale_average": asre_avg < average(fresh_stale),
        "asre_beats_fresh_shre_average": asre_avg < average(fresh_shre),
        "asre_within_1p001_fresh_bc": asre_avg <= average(fresh_bc) * 1.001,
        "asre_within_1p001_control_oracle": asre_avg <= min(average(row) for row in controls) * 1.001,
        "asre_k_frozen_nonbase_no_reselection": int(chosen["asre"]["k"]) > 0 and set(selections[asre_label]["transport_ids"]) != set(selections["base_k0"]["transport_ids"]),
        "structure_hash_restore_output_checks": bool(structure_ok),
    }
    strong_bc = asre_avg < average(fresh_bc)
    return {"primary_passed": all(checks.values()), "checks": checks, "asre_average_nll": asre_avg, "strong_bc_component_gain": strong_bc}


def failure_payload(phase: str, exc: BaseException, *, output: Path, audit_accessed: bool) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "phase": phase,
        "created_at": utc_now(),
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        "output_target": str(output),
        "audit_accessed": bool(audit_accessed),
        **source_hashes(),
    }


def write_failure(path: Path, payload: Mapping[str, Any]) -> None:
    if path.suffix:
        target = path.with_name(path.stem + ".failure.json")
    else:
        target = path / "failure.json"
    write_json(target, payload)


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    phase = "freeze"
    audit_accessed = False
    started = time.perf_counter()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        manifest = validate_confirmation_manifest_freeze(
            args.input_manifest,
            anchor=args.anchor,
            construction_inputs=args.construction_inputs,
            calibration_inputs=args.calibration_inputs,
        )
        device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
        pre_model_seconds = time.perf_counter() - started
        inherited = bcrse.load_inherited_base_selection(args.base_selection, anchor=args.anchor)
        bcrse.validate_base_candidate_binding(inherited, args.base_candidates)
        aqct_cost = bcrse.parse_aqct_summary_costs(args.base_aqct_summary, inherited=inherited, base_candidates=args.base_candidates)
        pex_cost = bcrse.parse_pex_summary_costs(args.base_pex_summary, base_selection=args.base_selection, inherited=inherited)
        legacy_bc = load_legacy_bc_selection(args.legacy_bc_rse_selection)
        legacy_rse = bcrse.load_prior_rse_control(args.legacy_rse_selection)
        singleton_commitment = bcrse.validate_and_commit_singleton_baseline(
            responses_dir=args.singleton_responses,
            selection_dir=args.singleton_selection,
            source_manifest=args.source_manifest,
        )
        candidates = load_v1_candidates(args.base_candidates)
        root_candidates = [candidate.to_root_candidate() for candidate in candidates]
        candidates_by_id, replay_hashes = load_replay_candidate_union(candidates, args.legacy_rse_selection)
        model_started = time.perf_counter()
        model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
        model_load_seconds = time.perf_counter() - model_started
        anchor_score_started = time.perf_counter()
        anchor_result = bcrse.normalize_score_result(
            "anchor",
            bcrse.collect_signed_scores("anchor", candidates=candidates, construction_inputs=args.construction_inputs, model=model, device=device),
        )
        anchor_score_seconds = time.perf_counter() - anchor_score_started
        base_score_started = time.perf_counter()
        base_result = bcrse.normalize_score_result(
            "base",
            bcrse.collect_signed_scores(
                "base",
                candidates=candidates,
                construction_inputs=args.construction_inputs,
                model=model,
                device=device,
                base_ids=inherited["transport_ids"],
            ),
        )
        if not base_result.get("apply_receipts") or base_result.get("restore_receipt", {}).get("verified_equal") is not True:
            raise ValueError("base apply/restore receipt did not verify")
        base_score_seconds = time.perf_counter() - base_score_started
        clean_score_forward_passes = int(anchor_result["forward_passes"]) + int(base_result["forward_passes"])
        clean_score_backward_passes = int(anchor_result["backward_passes"]) + int(base_result["backward_passes"])
        fresh_shared_score_passes = {"forward": clean_score_forward_passes, "backward": clean_score_backward_passes}
        if fresh_shared_score_passes != {"forward": 4, "backward": 4}:
            raise ValueError(f"fresh shared score pass count mismatch: {fresh_shared_score_passes}")
        cpu_started = time.perf_counter()
        paths = build_fresh_paths(
            root_candidates,
            base_ids=inherited["transport_ids"],
            anchor_scores=anchor_result["scores_by_id"],
            base_scores=base_result["scores_by_id"],
        )
        cpu_path_seconds = time.perf_counter() - cpu_started
        selections: dict[str, dict[str, Any]] = {"base_k0": {"transport_ids": list(inherited["transport_ids"])}}
        for method, path in paths.items():
            selections.update(prefix_selections(path, method))
        selections["legacy_bc_rse_frozen"] = {"transport_ids": legacy_bc["transport_ids"], "legacy_label": legacy_bc["label"]}
        selections["legacy_rse_frozen"] = {"transport_ids": legacy_rse["transport_ids"], "legacy_label": legacy_rse["label"]}
        singleton_bank, singleton_receipt = bcrse.load_committed_singleton_bank(
            {"singleton_baseline_commitment": singleton_commitment},
            source_manifest=args.source_manifest,
        )
        structure_started = time.perf_counter()
        structure_labels = [label for label in selections if label != "anchor"]
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections=selections,
            labels=structure_labels,
            candidates_by_id=candidates_by_id,
        )
        if not structure_ok:
            raise RuntimeError(f"freeze structure validation failed: {structure_receipts}")
        structure_seconds = time.perf_counter() - structure_started
        calibration_labels = [
            "anchor",
            "base_k0",
            *(f"{method}_k{k}" for method in FRESH_METHODS for k in K_GRID),
            "legacy_bc_rse_frozen",
            "legacy_rse_frozen",
            "singleton",
        ]
        calibration_started = time.perf_counter()
        calibration = bcrse.evaluate_named_selections(
            "calibration",
            labels=calibration_labels,
            selections=selections,
            input_path=args.calibration_inputs,
            model=model,
            device=device,
            candidates_by_id=candidates_by_id,
            singleton_bank=singleton_bank,
        )
        calibration_seconds = time.perf_counter() - calibration_started
        chosen = {method: choose_method_k(calibration, method) for method in FRESH_METHODS}
        gate = local_gate(calibration, selections, chosen, structure_ok=structure_ok)
        score_bank = {
            "protocol": PROTOCOL,
            "anchor_scores_by_id": anchor_result["scores_by_id"],
            "base_scores_by_id": base_result["scores_by_id"],
            "anchor_score_receipt": {key: anchor_result[key] for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "restore_receipt")},
            "base_score_receipt": {key: base_result[key] for key in ("nll", "forward_passes", "backward_passes", "timing_seconds", "apply_receipts", "restore_receipt")},
        }
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "score_bank.json", score_bank)
        frozen = {
            "protocol": PROTOCOL,
            "protocol_report": PROTOCOL_REPORT,
            "created_at": utc_now(),
            "anchor": args.anchor,
            "input_manifest": str(args.input_manifest),
            "input_manifest_sha256": bcrse.sha256_file(args.input_manifest),
            "source_manifest": str(args.source_manifest),
            "source_manifest_sha256": bcrse.sha256_file(args.source_manifest),
            "construction_inputs": str(args.construction_inputs),
            "construction_inputs_sha256": bcrse.sha256_file(args.construction_inputs),
            "calibration_inputs": str(args.calibration_inputs),
            "calibration_inputs_sha256": bcrse.sha256_file(args.calibration_inputs),
            **split_file_receipt(manifest, "construction", args.construction_inputs),
            **split_file_receipt(manifest, "calibration", args.calibration_inputs),
            "sealed_audit": manifest["sealed_audit"],
            "base_candidates": str(args.base_candidates),
            "base_candidates_sha256": bcrse.sha256_file(args.base_candidates),
            "base_selection": str(args.base_selection),
            "base_selection_frozen_sha256": inherited["frozen_sha256"],
            "base_selection_receipt_sha256": inherited["receipt_sha256"],
            "base_aqct_summary": str(args.base_aqct_summary),
            "base_aqct_summary_sha256": bcrse.sha256_file(args.base_aqct_summary),
            "base_pex_summary": str(args.base_pex_summary),
            "base_pex_summary_sha256": bcrse.sha256_file(args.base_pex_summary),
            "legacy_bc_rse_selection": str(args.legacy_bc_rse_selection),
            "legacy_bc_rse_frozen_sha256": legacy_bc["frozen_sha256"],
            "legacy_bc_rse_receipt_sha256": legacy_bc["receipt_sha256"],
            "legacy_rse_selection": str(args.legacy_rse_selection),
            "legacy_rse_frozen_sha256": legacy_rse["frozen_sha256"],
            "legacy_rse_receipt_sha256": legacy_rse["receipt_sha256"],
            "singleton_responses": str(args.singleton_responses),
            "singleton_selection": str(args.singleton_selection),
            "singleton_baseline_commitment": dict(singleton_commitment),
            "singleton_receipt": dict(singleton_receipt),
            **replay_hashes,
            **source_hashes(),
            "k_grid": list(K_GRID),
            "splits": split_spec(),
            "fresh_paths": paths,
            "selections": selections,
            "chosen": chosen,
            "calibration": calibration,
            "local_gate": gate,
            "status": "local_gate_passed" if gate["passed"] else "negative_result",
            "negative_result": not gate["passed"],
            "score_bank_sha256": bcrse.sha256_file(args.output / "score_bank.json"),
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "costs": {
                "historical_aqct": aqct_cost,
                "historical_pex": pex_cost,
                "historical_total_to_freeze_seconds": bcrse.historical_total_to_freeze(aqct_cost, pex_cost),
                "legacy_bc_rse": {"path": str(args.legacy_bc_rse_selection), "frozen_sha256": legacy_bc["frozen_sha256"], "receipt_sha256": legacy_bc["receipt_sha256"]},
                "legacy_rse": {"path": str(args.legacy_rse_selection), "frozen_sha256": legacy_rse["frozen_sha256"], "receipt_sha256": legacy_rse["receipt_sha256"]},
                "clean_score_forward_passes": clean_score_forward_passes,
                "clean_score_backward_passes": clean_score_backward_passes,
                "fresh_shared_score_passes": fresh_shared_score_passes,
                "calibration_forwards": bcrse.dedup_physical_forwards(calibration_labels, selections),
                "candidate_materializations": 0,
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
            "timing_seconds": {
                "pre_model": pre_model_seconds,
                "model_load": model_load_seconds,
                "anchor_score": anchor_score_seconds,
                "base_score": base_score_seconds,
                "anchor_base_scores": anchor_score_seconds + base_score_seconds,
                "cpu_paths": cpu_path_seconds,
                "structure": structure_seconds,
                "calibration": calibration_seconds,
                "total_freeze": time.perf_counter() - started,
            },
            "audit_accessed": False,
            "audit_accessed_before_freeze": False,
        }
        frozen_path = args.output / "frozen_selection.json"
        write_json(frozen_path, frozen)
        receipt = {
            "protocol": PROTOCOL,
            "frozen_selection_sha256": bcrse.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": gate["passed"],
            "audit_accessed": False,
            **source_hashes(),
        }
        write_json(args.output / "freeze_receipt.json", receipt)
        write_json(args.output / "summary.json", {"protocol": PROTOCOL, "status": frozen["status"], "negative_result": frozen["negative_result"], "local_gate": gate, "chosen": chosen, "counts": frozen["costs"], "timing_seconds": frozen["timing_seconds"]})
        return frozen
    except Exception as exc:
        write_failure(args.output, failure_payload(phase, exc, output=args.output, audit_accessed=audit_accessed))
        raise


def load_confirmation_frozen(selection_dir: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    frozen_path = selection_dir / "frozen_selection.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    frozen = read_json(frozen_path)
    receipt = read_json(receipt_path)
    frozen_sha = bcrse.sha256_file(frozen_path)
    if frozen.get("protocol") != PROTOCOL or receipt.get("protocol") != PROTOCOL:
        raise ValueError("ASRE confirmation protocol mismatch")
    if receipt.get("frozen_selection_sha256") != frozen_sha:
        raise ValueError("ASRE confirmation freeze receipt hash mismatch")
    if frozen.get("audit_accessed") is not False:
        raise ValueError("ASRE confirmation freeze did not prove audit isolation")
    if frozen.get("local_gate", {}).get("passed") is not True:
        raise ValueError("ASRE confirmation local gate did not pass")
    for key, value in source_hashes().items():
        if frozen.get(key) != value:
            raise ValueError(f"ASRE confirmation frozen {key} mismatch")
        if receipt.get(key) != value:
            raise ValueError(f"ASRE confirmation receipt {key} mismatch")
    if receipt.get("score_bank_sha256") != frozen.get("score_bank_sha256"):
        raise ValueError("ASRE confirmation receipt score bank hash mismatch")
    score_bank_path = selection_dir / "score_bank.json"
    if score_bank_path.exists() and frozen.get("score_bank_sha256") != bcrse.sha256_file(score_bank_path):
        raise ValueError("ASRE confirmation score bank file hash mismatch")
    if receipt.get("local_gate_passed") != frozen.get("local_gate", {}).get("passed"):
        raise ValueError("ASRE confirmation receipt local gate mismatch")
    if receipt.get("audit_accessed") != frozen.get("audit_accessed"):
        raise ValueError("ASRE confirmation receipt audit_accessed mismatch")
    return frozen, frozen_sha, receipt


def command_pair_gate(args: argparse.Namespace) -> dict[str, Any]:
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        raw_entries = {
            "qwen3_4b": (args.qwen3_4b_selection, args.qwen3_4b_input_manifest, args.qwen3_4b_audit_tensor_target, args.qwen3_4b_audit_receipt_target, args.qwen3_4b_audit_result_target),
            "qwen3_8b": (args.qwen3_8b_selection, args.qwen3_8b_input_manifest, args.qwen3_8b_audit_tensor_target, args.qwen3_8b_audit_receipt_target, args.qwen3_8b_audit_result_target),
        }
        models: dict[str, Any] = {}
        checks: dict[str, bool] = {
            "protocol_report_hash_bound": True,
            "selector_source_hash_bound": True,
            "preparer_source_hash_bound": True,
            "k_grid_matches_preparer": list(K_GRID) == list(preparer.K_GRID),
            "splits_match_preparer": split_spec() == preparer_split_spec(),
        }
        for key, (selection_dir, input_manifest, audit_tensor, audit_receipt, audit_result) in raw_entries.items():
            frozen, frozen_sha, _receipt = load_confirmation_frozen(selection_dir)
            manifest = preparer.validate_freeze_manifest(input_manifest)
            manifest_sha = bcrse.sha256_file(input_manifest)
            if frozen.get("input_manifest_sha256") != manifest_sha:
                raise ValueError(f"{key} input manifest hash mismatch")
            if not _path_matches(frozen.get("input_manifest"), input_manifest):
                raise ValueError(f"{key} input manifest path mismatch")
            sealed = manifest["sealed_audit"]
            expected_targets = {
                "audit_tensor_target": Path(str(sealed["path"])),
                "audit_receipt_target": Path(str(sealed["receipt_path"])),
                "audit_result_target": Path(str(sealed["audit_result_target"])),
            }
            supplied_targets = {
                "audit_tensor_target": Path(audit_tensor),
                "audit_receipt_target": Path(audit_receipt),
                "audit_result_target": Path(audit_result),
            }
            for target_name, expected_path in expected_targets.items():
                supplied_path = supplied_targets[target_name]
                if supplied_path.resolve() != expected_path.resolve():
                    raise ValueError(f"{key} {target_name} differs from sealed manifest")
                if supplied_path.exists():
                    raise ValueError(f"{key} {target_name} already exists")
            asre = frozen["chosen"]["asre"]["label"]
            checks[f"{key}_local_pass"] = frozen["local_gate"]["passed"] is True
            checks[f"{key}_audit_unmaterialized"] = all(not path.exists() for path in supplied_targets.values())
            checks[f"{key}_asre_beats_fresh_stale_calibration"] = average(frozen["calibration"][asre]) < average(frozen["calibration"][frozen["chosen"]["fresh_stale"]["label"]])
            checks[f"{key}_asre_beats_fresh_shre_calibration"] = average(frozen["calibration"][asre]) < average(frozen["calibration"][frozen["chosen"]["fresh_shre"]["label"]])
            models[key] = {
                "frozen_selection": str(selection_dir / "frozen_selection.json"),
                "frozen_selection_sha256": frozen_sha,
                "input_manifest": str(input_manifest),
                "input_manifest_sha256": manifest_sha,
                "audit_tensor_target": str(audit_tensor),
                "audit_receipt_target": str(audit_receipt),
                "audit_result_target": str(audit_result),
                "local_gate_passed": True,
            }
        payload = {
            "protocol": preparer.PEER_GATE_PROTOCOL,
            "protocol_report": PROTOCOL_REPORT,
            "protocol_report_sha256": bcrse.sha256_file(Path(PROTOCOL_REPORT)),
            "selector_source_sha256": bcrse.sha256_file(Path(__file__)),
            "preparer_source_sha256": bcrse.sha256_file(Path(preparer.__file__)),
            "created_at": utc_now(),
            "passed": all(checks.values()),
            "checks": checks,
            "control_oracle_labels": list(CONTROL_ORACLE_LABELS),
            "k_grid": list(K_GRID),
            "splits": split_spec(),
            "models": models,
        }
        write_json(args.output, payload)
        return payload
    except Exception as exc:
        write_failure(args.output, failure_payload("pair-gate", exc, output=args.output, audit_accessed=False))
        raise


def _verify_pair_gate_model_entry(
    entry: Mapping[str, Any],
    *,
    label: str,
    selection_dir: Path,
    frozen_sha: str,
    frozen: Mapping[str, Any],
    input_manifest: Path | None = None,
    audit_inputs: Path | None = None,
    audit_receipt: Path | None = None,
    audit_output: Path | None = None,
) -> None:
    frozen_path = selection_dir / "frozen_selection.json"
    if not _path_matches(entry.get("frozen_selection"), frozen_path):
        raise ValueError(f"pair gate {label} frozen path mismatch")
    if entry.get("frozen_selection_sha256") != frozen_sha or bcrse.sha256_file(frozen_path) != frozen_sha:
        raise ValueError(f"pair gate {label} frozen hash mismatch")
    if entry.get("local_gate_passed") is not True or frozen.get("local_gate", {}).get("passed") is not True:
        raise ValueError(f"pair gate {label} local gate mismatch")
    manifest_path = input_manifest if input_manifest is not None else Path(str(frozen.get("input_manifest", "")))
    if not _path_matches(entry.get("input_manifest"), manifest_path):
        raise ValueError(f"pair gate {label} input manifest path mismatch")
    if not _path_matches(frozen.get("input_manifest"), manifest_path):
        raise ValueError(f"frozen {label} input manifest path mismatch")
    manifest_sha = bcrse.sha256_file(manifest_path)
    if entry.get("input_manifest_sha256") != manifest_sha or frozen.get("input_manifest_sha256") != manifest_sha:
        raise ValueError(f"pair gate {label} input manifest hash mismatch")
    manifest = preparer.validate_freeze_manifest(manifest_path)
    sealed = manifest["sealed_audit"]
    expected_targets = {
        "audit_tensor_target": audit_inputs if audit_inputs is not None else Path(str(sealed["path"])),
        "audit_receipt_target": audit_receipt if audit_receipt is not None else Path(str(sealed["receipt_path"])),
        "audit_result_target": audit_output if audit_output is not None else Path(str(sealed["audit_result_target"])),
    }
    sealed_keys = {
        "audit_tensor_target": "path",
        "audit_receipt_target": "receipt_path",
        "audit_result_target": "audit_result_target",
    }
    for field, expected_path in expected_targets.items():
        if not _path_matches(entry.get(field), expected_path):
            raise ValueError(f"pair gate {label} {field} mismatch")
        if not _path_matches(entry.get(field), Path(str(sealed[sealed_keys[field]]))):
            raise ValueError(f"pair gate {label} {field} differs from manifest")


def verify_pair_gate(
    args: argparse.Namespace,
    frozen_sha: str,
    peer_sha: str,
    frozen: Mapping[str, Any],
    peer_frozen: Mapping[str, Any],
) -> dict[str, Any]:
    gate = read_json(args.pair_gate)
    if gate.get("protocol") != preparer.PEER_GATE_PROTOCOL or gate.get("passed") is not True:
        raise ValueError("pair gate is not PASS for ASRE confirmation")
    if gate.get("protocol_report_sha256") != bcrse.sha256_file(Path(PROTOCOL_REPORT)):
        raise ValueError("pair gate protocol hash mismatch")
    if gate.get("selector_source_sha256") != bcrse.sha256_file(Path(__file__)):
        raise ValueError("pair gate selector source hash mismatch")
    if gate.get("preparer_source_sha256") != bcrse.sha256_file(Path(preparer.__file__)):
        raise ValueError("pair gate preparer source hash mismatch")
    if gate.get("k_grid") != list(K_GRID) or gate.get("splits") != split_spec():
        raise ValueError("pair gate K/split mismatch")
    if gate.get("control_oracle_labels") != list(CONTROL_ORACLE_LABELS):
        raise ValueError("pair gate control oracle labels mismatch")
    models = gate.get("models")
    if not isinstance(models, dict) or set(models) != {"qwen3_4b", "qwen3_8b"}:
        raise ValueError("pair gate must bind exactly qwen3_4b/qwen3_8b")
    current_path = (args.selection_dir / "frozen_selection.json").resolve()
    peer_path = (args.peer_selection_dir / "frozen_selection.json").resolve()
    current_entry = None
    peer_entry = None
    for entry in models.values():
        entry_path = Path(str(entry["frozen_selection"])).resolve()
        if entry_path == current_path:
            if current_entry is not None:
                raise ValueError("pair gate binds current frozen artifact more than once")
            current_entry = entry
        if entry_path == peer_path:
            if peer_entry is not None:
                raise ValueError("pair gate binds peer frozen artifact more than once")
            peer_entry = entry
    if current_entry is None or peer_entry is None:
        raise ValueError("pair gate does not exactly bind current and peer frozen artifacts")
    current_manifest = preparer.validate_freeze_manifest(args.input_manifest)
    current_sealed = current_manifest["sealed_audit"]
    _verify_pair_gate_model_entry(
        current_entry,
        label="current",
        selection_dir=args.selection_dir,
        frozen_sha=frozen_sha,
        frozen=frozen,
        input_manifest=args.input_manifest,
        audit_inputs=args.audit_inputs,
        audit_receipt=args.audit_receipt,
        audit_output=args.output if args.output is not None else Path(str(current_sealed["audit_result_target"])),
    )
    _verify_pair_gate_model_entry(
        peer_entry,
        label="peer",
        selection_dir=args.peer_selection_dir,
        frozen_sha=peer_sha,
        frozen=peer_frozen,
    )
    return gate


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    audit_accessed = False
    output = args.output if args.output is not None else args.selection_dir / "audit.json"
    started = time.perf_counter()
    try:
        manifest_pre = preparer.validate_freeze_manifest(args.input_manifest)
        sealed_pre = manifest_pre["sealed_audit"]
        output = args.output if args.output is not None else Path(str(sealed_pre["audit_result_target"]))
        if output.resolve() != Path(str(sealed_pre["audit_result_target"])).resolve():
            raise ValueError("audit output must equal sealed/pair-gate audit_result_target")
        if output.exists():
            raise FileExistsError(output)
        frozen, frozen_sha, _receipt = load_confirmation_frozen(args.selection_dir)
        peer_frozen, peer_sha, _peer_receipt = load_confirmation_frozen(args.peer_selection_dir)
        pair_gate = verify_pair_gate(args, frozen_sha, peer_sha, frozen, peer_frozen)
        if not _path_matches(frozen.get("source_manifest"), args.source_manifest):
            raise ValueError("source manifest path mismatch")
        if bcrse.sha256_file(args.source_manifest) != frozen["source_manifest_sha256"]:
            raise ValueError("source manifest hash mismatch")
        if not _path_matches(frozen.get("input_manifest"), args.input_manifest):
            raise ValueError("input manifest path mismatch")
        if bcrse.sha256_file(args.input_manifest) != frozen["input_manifest_sha256"]:
            raise ValueError("input manifest hash mismatch")
        if not _path_matches(frozen.get("base_candidates"), args.base_candidates):
            raise ValueError("base candidates path mismatch")
        if bcrse.sha256_file(args.base_candidates) != frozen["base_candidates_sha256"]:
            raise ValueError("base candidates hash mismatch")
        if output.exists():
            raise FileExistsError(output)
        device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
        candidates = load_v1_candidates(args.base_candidates)
        candidates_by_id, _replay_hashes = load_replay_candidate_union(candidates, Path(str(frozen["legacy_rse_selection"])))
        model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
        singleton_bank, singleton_receipt = bcrse.load_committed_singleton_bank(frozen, source_manifest=args.source_manifest)
        chosen = frozen["chosen"]
        labels = [
            "base_k0",
            chosen["asre"]["label"],
            chosen["fresh_bc"]["label"],
            chosen["fresh_stale"]["label"],
            chosen["fresh_shre"]["label"],
            "legacy_bc_rse_frozen",
            "legacy_rse_frozen",
        ]
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections=frozen["selections"],
            labels=labels,
            candidates_by_id=candidates_by_id,
        )
        if not structure_ok:
            raise RuntimeError(f"audit structure validation failed before audit access: {structure_receipts}")
        audit_accessed = True
        audit_input_receipt = validate_audit_manifest_and_receipt(
            args.input_manifest,
            anchor=args.anchor,
            audit_inputs=args.audit_inputs,
            audit_receipt=args.audit_receipt,
            peer_gate=args.pair_gate,
        )
        audit_labels = ["anchor", *labels, "singleton"]
        audit_rows = bcrse.evaluate_named_selections(
            "audit",
            labels=audit_labels,
            selections=frozen["selections"],
            input_path=args.audit_inputs,
            model=model,
            device=device,
            candidates_by_id=candidates_by_id,
            singleton_bank=singleton_bank,
        )
        gate = audit_gate(audit_rows, frozen["selections"], chosen, structure_ok=structure_ok)
        payload = {
            "protocol": PROTOCOL,
            "created_at": utc_now(),
            "pair_gate_sha256": bcrse.sha256_file(args.pair_gate),
            "pair_gate": pair_gate,
            "frozen_selection_sha256": frozen_sha,
            "peer_frozen_selection_sha256": peer_sha,
            "audit_accessed": True,
            "audit_input_receipt": audit_input_receipt,
            "singleton_receipt": singleton_receipt,
            "audit_replayed_labels": audit_labels,
            "audit_reselection_performed": False,
            "audit": audit_rows,
            "primary_gate": gate,
            "strong_bc_component_gain": gate["strong_bc_component_gain"],
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "counts": {
                "audit_forwards": bcrse.dedup_physical_forwards(audit_labels, frozen["selections"]),
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "candidate_materializations": 0,
                "checkpoint_exports": 0,
            },
            "timing_seconds": {"total_audit": time.perf_counter() - started},
            **source_hashes(),
        }
        write_json(output, payload)
        return payload
    except Exception as exc:
        failure = failure_payload("audit", exc, output=output, audit_accessed=audit_accessed)
        write_json(output.with_name(output.stem + ".failure.json") if output.suffix else output / "failure.json", failure)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    freeze = sub.add_parser("freeze")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--construction-inputs", type=Path, required=True)
    freeze.add_argument("--calibration-inputs", type=Path, required=True)
    freeze.add_argument("--base-candidates", type=Path, required=True)
    freeze.add_argument("--base-selection", type=Path, required=True)
    freeze.add_argument("--base-aqct-summary", type=Path, required=True)
    freeze.add_argument("--base-pex-summary", type=Path, required=True)
    freeze.add_argument("--legacy-bc-rse-selection", type=Path, required=True)
    freeze.add_argument("--legacy-rse-selection", type=Path, required=True)
    freeze.add_argument("--singleton-responses", type=Path, required=True)
    freeze.add_argument("--singleton-selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    freeze.set_defaults(func=command_freeze)

    pair = sub.add_parser("pair-gate")
    pair.add_argument("--qwen3-4b-selection", type=Path, required=True)
    pair.add_argument("--qwen3-4b-input-manifest", type=Path, required=True)
    pair.add_argument("--qwen3-4b-audit-tensor-target", type=Path, required=True)
    pair.add_argument("--qwen3-4b-audit-receipt-target", type=Path, required=True)
    pair.add_argument("--qwen3-4b-audit-result-target", type=Path, required=True)
    pair.add_argument("--qwen3-8b-selection", type=Path, required=True)
    pair.add_argument("--qwen3-8b-input-manifest", type=Path, required=True)
    pair.add_argument("--qwen3-8b-audit-tensor-target", type=Path, required=True)
    pair.add_argument("--qwen3-8b-audit-receipt-target", type=Path, required=True)
    pair.add_argument("--qwen3-8b-audit-result-target", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    pair.set_defaults(func=command_pair_gate)

    audit = sub.add_parser("audit")
    audit.add_argument("--anchor", required=True)
    audit.add_argument("--selection-dir", type=Path, required=True)
    audit.add_argument("--peer-selection-dir", type=Path, required=True)
    audit.add_argument("--pair-gate", type=Path, required=True)
    audit.add_argument("--source-manifest", type=Path, required=True)
    audit.add_argument("--input-manifest", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True)
    audit.add_argument("--audit-receipt", type=Path, required=True)
    audit.add_argument("--base-candidates", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    audit.set_defaults(func=command_audit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
