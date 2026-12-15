"""Risk-calibrated AQCT policy selection over frozen V1 transport candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation.audit_code_atom_selection import apply_selection_actions, restore_selection_actions
from research_propagation.prepare_rc_aqct_segments import sha256_file, tensor_sha256
from research_propagation.root_lattice_code_transport import (
    TransportCandidate,
    greedy_transport_selection,
    validate_transport_candidate,
)
from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_BUDGET_TRANSPORTS,
    PackedTransport,
    apply_transport_selection,
    audit_packed_replay_structure,
    audit_batches,
    load_audit_inputs,
    load_checkpoint,
    load_committed_singleton_bank,
    mean_nll_segments,
    module_metadata_hash,
    restore_transport_selection,
    validate_and_commit_singleton_baseline,
    validate_selection_structure,
)
from research_propagation.standalone_code_selection import canonical_layout_sha256


ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
PRIMARY_POLICY = "reliability"
LINEAR_POLICY = "linear"
CALIBRATION_LOGICAL_SEGMENTS = (7, 8)
AUDIT_LOGICAL_SEGMENTS = (9, 10)


def alpha_label(alpha: float) -> str:
    return f"alpha_{alpha:g}".replace(".", "p")


POLICY_LABELS = tuple(alpha_label(alpha) for alpha in ALPHA_GRID) + (LINEAR_POLICY, PRIMARY_POLICY)


def candidate_to_core(candidate: PackedTransport) -> TransportCandidate:
    core = candidate.to_root_candidate()
    validate_transport_candidate(core)
    return core


def core_policy_selection(
    candidates: Sequence[PackedTransport],
    *,
    mode: str,
    alpha: float = 1.0,
    budget: int = DEFAULT_BUDGET_TRANSPORTS,
) -> dict[str, Any]:
    roots = [candidate_to_core(candidate) for candidate in candidates]
    result = greedy_transport_selection(
        roots,
        budget=budget,
        mode=mode,
        alpha=alpha,
        row_conflict=True,
        enforce_coordinate_conflict=True,
    )
    result["transport_ids"] = list(result["selected_ids"])
    if mode in {"linear", "reliability"}:
        result["alpha"] = None
    return result


def select_alpha_policies(candidates: Sequence[PackedTransport], *, budget: int = DEFAULT_BUDGET_TRANSPORTS) -> dict[str, Any]:
    policies = {
        alpha_label(alpha): core_policy_selection(candidates, mode="shrinkage", alpha=alpha, budget=budget)
        for alpha in ALPHA_GRID
    }
    policies[LINEAR_POLICY] = core_policy_selection(candidates, mode="linear", budget=budget)
    policies[PRIMARY_POLICY] = core_policy_selection(candidates, mode="reliability", budget=budget)
    return policies


def choose_calibrated_alpha(calibration: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = []
    for alpha in ALPHA_GRID:
        label = alpha_label(alpha)
        if label not in calibration:
            continue
        payload = calibration[label]
        alpha = float(payload["alpha"])
        worst = max(float(value) for value in payload["anchor_referenced_segment_deltas"])
        rows.append((worst, alpha, label))
    if not rows:
        raise ValueError("calibration contains no preregistered alpha controls")
    worst, alpha, label = min(rows, key=lambda item: (item[0], item[1]))
    return {"alpha": alpha, "label": label, "worst_anchor_referenced_delta": worst}


def calibration_entry_gate(calibration: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    reliability = calibration[PRIMARY_POLICY]
    rel_avg_delta = sum(reliability["anchor_referenced_segment_deltas"]) / len(reliability["anchor_referenced_segment_deltas"])
    endpoint_avgs = {
        label: sum(calibration[label]["anchor_referenced_segment_deltas"]) / len(calibration[label]["anchor_referenced_segment_deltas"])
        for label in (alpha_label(0.0), alpha_label(1.0))
    }
    return {
        "reliability_improves_anchor_on_calibration": rel_avg_delta < 0.0,
        "reliability_strictly_beats_alpha0_or_alpha1_on_calibration": any(rel_avg_delta < value for value in endpoint_avgs.values()),
        "reliability_average_delta": rel_avg_delta,
        "endpoint_average_deltas": endpoint_avgs,
        "passed": rel_avg_delta < 0.0 and any(rel_avg_delta < value for value in endpoint_avgs.values()),
    }


def build_policy_layout(
    policies: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, PackedTransport],
    module_infeatures: Mapping[str, int],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    atom_by_key: dict[tuple[str, int, int], int] = {}
    rows_by_module: dict[str, list[tuple[int, int, int, str]]] = defaultdict(list)
    expanded = {}
    for label in sorted(policies):
        global_ids = []
        for transport_id in policies[label]["transport_ids"]:
            transport = candidate_by_id[str(transport_id)]
            for flat, direction in zip(transport.flat_indices(module_infeatures[transport.module]), (1, -1)):
                key = (transport.module, flat, direction)
                if key not in atom_by_key:
                    atom_by_key[key] = len(atom_by_key)
                    rows_by_module[transport.module].append((atom_by_key[key], flat, direction, str(transport_id)))
                global_ids.append(atom_by_key[key])
        expanded[label] = {"global_ids": global_ids, "transport_ids": list(policies[label]["transport_ids"]), "rule": f"RC-AQCT-{label}"}
    layout = []
    cursor = 0
    remap = {}
    for module in sorted(rows_by_module):
        start = cursor
        indices = []
        directions = []
        transport_ids = []
        for old_id, flat, direction, transport_id in sorted(rows_by_module[module], key=lambda item: (item[1], item[2], item[3])):
            remap[old_id] = cursor
            indices.append(flat)
            directions.append(direction)
            transport_ids.append(transport_id)
            cursor += 1
        layout.append({"module": module, "start": start, "stop": cursor, "indices": indices, "directions": directions, "transport_ids": transport_ids})
    for value in expanded.values():
        value["global_ids"] = [remap[old] for old in value["global_ids"]]
    return layout, expanded, {label: len(value["global_ids"]) for label, value in expanded.items()}


def load_v1_candidates(path: Path) -> list[PackedTransport]:
    payload = json.loads(path.read_text())
    candidates = [PackedTransport.from_dict(row) for row in payload["candidates"]]
    if not candidates:
        raise ValueError("V1 candidates file contains no candidates")
    return candidates


def validate_rc_input_manifest(
    path: Path,
    *,
    anchor: str | None = None,
    calibration_inputs: Path | None = None,
    audit_inputs: Path | None = None,
    hash_supplied_files: bool,
) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    if manifest.get("protocol") != "state_conditional_reliability_aqct":
        raise ValueError("input manifest protocol mismatch")
    if manifest.get("protocol_report") != "report/state_conditional_reliability_aqct_protocol_20260914-201100.md":
        raise ValueError("input manifest protocol report mismatch")
    if manifest.get("dataset") != "wikitext/wikitext-2-raw-v1 train" or manifest.get("seqlen") != 2048:
        raise ValueError("input manifest dataset/seqlen mismatch")
    if manifest.get("physical_separation") is not True:
        raise ValueError("input manifest must assert physical separation")
    if anchor is not None and manifest.get("anchor_tokenizer") != anchor:
        raise ValueError("input manifest anchor/tokenizer mismatch")
    expected = {
        "construction": ([4, 5, 6], [3, 2048], None),
        "calibration": ([7, 8], [2, 2048], calibration_inputs),
        "audit": ([9, 10], [2, 2048], audit_inputs),
    }
    for name, (segments, shape, supplied) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"input manifest missing {name}")
        if section.get("logical_segments") != segments or section.get("shape") != shape:
            raise ValueError(f"input manifest invalid {name} logical segments or shape")
        if not isinstance(section.get("file_sha256"), str) or len(section["file_sha256"]) != 64:
            raise ValueError(f"input manifest missing {name} file hash")
        if not isinstance(section.get("input_ids_tensor_sha256"), str) or len(section["input_ids_tensor_sha256"]) != 64:
            raise ValueError(f"input manifest missing {name} tensor hash")
        if supplied is not None:
            if Path(str(section.get("path", ""))).resolve() != supplied.resolve():
                raise ValueError(f"supplied {name} path differs from input manifest")
            if hash_supplied_files and sha256_file(supplied) != section["file_sha256"]:
                raise ValueError(f"supplied {name} hash differs from input manifest")
    return manifest


def validate_v1_binding(
    *,
    anchor: str,
    v1_candidates: Path,
    v1_selection: Path,
    source_manifest: Path,
    rc_input_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_path = v1_selection / "frozen_selection.json"
    receipt_path = v1_selection / "freeze_receipt.json"
    if not frozen_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("V1 selection must contain frozen_selection.json and freeze_receipt.json")
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    frozen_hash = sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("V1 immutable freeze receipt hash mismatch")
    if receipt.get("audit_segments_loaded") is not False or receipt.get("freeze_completed_before_audit") is not True:
        raise ValueError("V1 freeze receipt does not prove pre-audit freezing")
    if frozen.get("anchor") != anchor:
        raise ValueError("V1 anchor differs from RC-AQCT anchor")
    if frozen.get("candidates_sha256") != sha256_file(v1_candidates):
        raise ValueError("V1 frozen selection does not bind supplied candidates")
    if frozen.get("manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("V1 frozen selection source manifest mismatch")
    if frozen.get("construction_inputs_sha256") != rc_input_manifest["construction"]["file_sha256"]:
        raise ValueError("RC-AQCT construction rows do not match frozen V1 rows 4--6")
    if frozen.get("expected_audit_inputs_sha256") != rc_input_manifest["calibration"]["file_sha256"]:
        raise ValueError("RC-AQCT calibration rows do not match frozen V1 rows 7--8")
    return {
        "v1_frozen_selection_sha256": frozen_hash,
        "v1_freeze_receipt_sha256": sha256_file(receipt_path),
        "v1_candidates_sha256": sha256_file(v1_candidates),
        "v1_source_manifest_sha256": sha256_file(source_manifest),
    }


def _modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}


def evaluate_policy_nll(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    transports: Sequence[PackedTransport],
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
    originals: dict[str, torch.Tensor] = {}
    try:
        originals, apply_receipts = apply_transport_selection(modules, transports, module_infeatures=module_infeatures)
        nll = mean_nll_segments(model, segments, device)
    finally:
        restore_receipt = restore_transport_selection(modules, originals)
    return nll, {"apply_receipts": apply_receipts, "restore_receipt": restore_receipt}


def evaluate_alpha_policies(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates_by_id: Mapping[str, PackedTransport],
    policies: Mapping[str, Mapping[str, Any]],
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    anchor_by_segment = [mean_nll_segments(model, [segment], device) for segment in segments]
    result = {}
    for label, policy in policies.items():
        transports = [candidates_by_id[item] for item in policy["transport_ids"]]
        segment_nll = []
        receipts = []
        for segment in segments:
            nll, receipt = evaluate_policy_nll(model, modules, transports, [segment], device)
            segment_nll.append(nll)
            receipts.append(receipt)
        deltas = [nll - anchor for nll, anchor in zip(segment_nll, anchor_by_segment)]
        result[label] = {
            "alpha": None if policy.get("alpha") is None else float(policy["alpha"]),
            "segment_nll": segment_nll,
            "anchor_segment_nll": anchor_by_segment,
            "anchor_referenced_segment_deltas": deltas,
            "worst_anchor_referenced_delta": max(deltas),
            "receipts": receipts,
        }
    return result


def write_rc_frozen_selection(
    *,
    output: Path,
    anchor: str,
    v1_candidates: Path,
    v1_selection: Path,
    source_manifest: Path,
    input_manifest: Path,
    checked_input_manifest: Mapping[str, Any],
    v1_binding: Mapping[str, Any],
    singleton_commitment: Mapping[str, Any],
    calibration_inputs: Path,
    candidates: Sequence[PackedTransport],
    policies: Mapping[str, Mapping[str, Any]],
    calibration: Mapping[str, Mapping[str, Any]],
    chosen: Mapping[str, Any],
    module_infeatures: Mapping[str, int],
    module_metadata_hashes: Mapping[str, str],
    timing: Mapping[str, float],
    counts: Mapping[str, Any],
    calibration_entry_gate: Mapping[str, Any],
    budget_transports: int = DEFAULT_BUDGET_TRANSPORTS,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    candidates_by_id = {candidate.id: candidate for candidate in candidates}
    layout, selections, code_counts = build_policy_layout(policies, candidates_by_id, module_infeatures)
    structure = validate_selection_structure(
        selections=selections,
        candidate_by_id=candidates_by_id,
        module_infeatures=module_infeatures,
        budget_transports=budget_transports,
    )
    chosen_label = PRIMARY_POLICY
    frozen = {
        "protocol": "state_conditional_reliability_aqct",
        "protocol_report": "report/state_conditional_reliability_aqct_protocol_20260914-201100.md",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "anchor": anchor,
        "source_manifest": str(source_manifest),
        "manifest_sha256": sha256_file(source_manifest),
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": sha256_file(input_manifest),
        "v1_candidates": str(v1_candidates),
        "v1_candidates_sha256": sha256_file(v1_candidates),
        "v1_selection": str(v1_selection),
        "v1_binding": dict(v1_binding),
        "singleton_baseline_commitment": dict(singleton_commitment),
        "calibration_inputs": str(calibration_inputs),
        "calibration_inputs_sha256": sha256_file(calibration_inputs),
        "expected_audit_inputs_sha256": str(checked_input_manifest["audit"]["file_sha256"]),
        "expected_audit_input_ids_tensor_sha256": str(checked_input_manifest["audit"]["input_ids_tensor_sha256"]),
        "alpha_grid": list(ALPHA_GRID),
        "policy_labels": list(POLICY_LABELS),
        "chosen_alpha_control": float(chosen["alpha"]),
        "primary_policy": PRIMARY_POLICY,
        "chosen_label": chosen_label,
        "budget": 256,
        "transport_budget": budget_transports,
        "atom_count": sum(int(entry["stop"]) - int(entry["start"]) for entry in layout),
        "actual_code_counts": code_counts,
        "layout": layout,
        "layout_sha256": canonical_layout_sha256(layout),
        "selections": selections,
        "policy_diagnostics": {label: policies[label] for label in POLICY_LABELS},
        "calibration": calibration,
        "calibration_best_alpha_control": chosen,
        "calibration_entry_gate": dict(calibration_entry_gate),
        "structure_receipts": structure,
        "module_metadata_hashes": dict(sorted(module_metadata_hashes.items())),
        "orchestrator_source_sha256": sha256_file(Path(__file__)),
        "core_source_sha256": sha256_file(Path(__file__).with_name("root_lattice_code_transport.py")),
        "timing_seconds": dict(timing),
        "counts": dict(counts),
        "audit_data_accessed_before_freeze_sha": False,
        "selection_frozen_at_unix": time.time(),
        "core_selection_api": "research_propagation.root_lattice_code_transport.greedy_transport_selection",
    }
    frozen_path = output / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    receipt = {
        "scope": "RC-AQCT immutable freeze receipt; audit9/10 not accessed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frozen_selection_sha256": sha256_file(frozen_path),
        "primary_policy": PRIMARY_POLICY,
        "calibration_best_alpha_control": chosen,
        "chosen_label": chosen_label,
        "audit_inputs_loaded": False,
        "expected_audit_inputs_sha256": str(checked_input_manifest["audit"]["file_sha256"]),
    }
    (output / "freeze_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return frozen


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None

    def average_ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: (values[index], index))
        ranks = [0.0] * len(values)
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order) and values[order[stop]] == values[order[start]]:
                stop += 1
            rank = 0.5 * (start + stop - 1)
            for position in range(start, stop):
                ranks[order[position]] = rank
            start = stop
        return ranks

    xv = torch.tensor(average_ranks(xs), dtype=torch.float64)
    yv = torch.tensor(average_ranks(ys), dtype=torch.float64)
    xv -= xv.mean()
    yv -= yv.mean()
    denom = xv.square().sum().sqrt() * yv.square().sum().sqrt()
    return None if float(denom) == 0.0 else float((xv * yv).sum() / denom)


def require_calibration_entry_before_audit(frozen: Mapping[str, Any]) -> None:
    """Reject a held-out audit before its path is inspected when calibration failed."""

    gate = frozen.get("calibration_entry_gate")
    if not isinstance(gate, Mapping) or gate.get("passed") is not True:
        raise ValueError("calibration entry gate failed; audit9/10 must remain unaccessed")


def rc_audit_gates(
    *,
    chosen_label: str,
    calibration: Mapping[str, Mapping[str, Any]],
    audit: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[str, Any]],
    singleton_nll: float,
    calibration_entry_passed: bool = True,
    frozen_before_audit: bool = True,
    structure_gate: bool = True,
) -> dict[str, Any]:
    chosen = audit[chosen_label]
    chosen_avg_nll = float(sum(chosen["segment_nll"]) / len(chosen["segment_nll"]))
    chosen_avg_delta = float(sum(chosen["anchor_referenced_segment_deltas"]) / len(chosen["anchor_referenced_segment_deltas"]))
    anchor_improved = chosen_avg_delta < 0.0
    endpoint_labels = (alpha_label(0.0), alpha_label(1.0))
    endpoint_win = any(chosen_avg_nll < sum(audit[label]["segment_nll"]) / len(audit[label]["segment_nll"]) for label in endpoint_labels)
    oracle_nll = min(sum(audit[label]["segment_nll"]) / len(audit[label]["segment_nll"]) for label in POLICY_LABELS)
    cal_risk = [float(calibration[label]["worst_anchor_referenced_delta"]) for label in POLICY_LABELS]
    aud_risk = [float(audit[label]["worst_anchor_referenced_delta"]) for label in POLICY_LABELS]
    rho = spearman(cal_risk, aud_risk)
    reliability_ids = set(selections[PRIMARY_POLICY]["transport_ids"])
    distinct = (
        reliability_ids != set(selections[alpha_label(0.0)]["transport_ids"])
        and reliability_ids != set(selections[alpha_label(1.0)]["transport_ids"])
    )
    checks = {
        "primary_policy_is_reliability": chosen_label == PRIMARY_POLICY,
        "calibration_entry_gate_passed": calibration_entry_passed,
        "frozen_before_audit_data_access": frozen_before_audit,
        "reliability_improves_anchor_on_audit": anchor_improved,
        "reliability_strictly_beats_at_least_one_endpoint": endpoint_win,
        "reliability_within_0p1_percent_of_all_policy_audit_oracle": chosen_avg_nll <= oracle_nll * 1.001,
        "calibration_audit_spearman_at_least_0p5": rho is not None and rho >= 0.5,
        "singleton_nll_gradient_256_within_0p5_percent": chosen_avg_nll <= singleton_nll * 1.005,
        "reliability_distinct_from_alpha0_and_full": distinct,
        "structure_gate": structure_gate,
    }
    return {
        "checks": checks,
        "calibration_audit_spearman": rho,
        "full_evaluation_allowed": all(value is True for value in checks.values()),
    }


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("RC-AQCT calibration requires exactly one visible GPU")
    started = time.perf_counter()
    try:
        checked_input = validate_rc_input_manifest(
            args.input_manifest,
            anchor=args.anchor,
            calibration_inputs=args.calibration_inputs,
            audit_inputs=None,
            hash_supplied_files=True,
        )
        v1_binding = validate_v1_binding(
            anchor=args.anchor,
            v1_candidates=args.v1_candidates,
            v1_selection=args.v1_selection,
            source_manifest=args.source_manifest,
            rc_input_manifest=checked_input,
        )
        singleton_commitment = validate_and_commit_singleton_baseline(
            responses_dir=args.singleton_responses,
            selection_dir=args.singleton_selection,
            source_manifest=args.source_manifest,
        )
        calibration_ids = load_audit_inputs(args.calibration_inputs)
        calibration_segments = audit_batches(calibration_ids)
        candidates = load_v1_candidates(args.v1_candidates)
        policy_started = time.perf_counter()
        policies = select_alpha_policies(candidates, budget=DEFAULT_BUDGET_TRANSPORTS)
        policy_seconds = time.perf_counter() - policy_started
        if not all(policy["exhausted_budget"] for policy in policies.values()):
            raise ValueError("all policies must exhaust the 128-transport budget")
        device = torch.device("cuda:0")
        if args.max_cuda_memory_gib is not None:
            fraction = args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
            if not 0 < fraction <= 1:
                raise ValueError("invalid CUDA memory cap")
            torch.cuda.set_per_process_memory_fraction(fraction, device)
        torch.cuda.reset_peak_memory_stats()
        model, _ = load_checkpoint(args.anchor, loader=args.loader, dtype=torch.bfloat16, device=device, gptq_backend=args.gptq_backend)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = _modules(model)
        module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
        metadata_hashes = {name: module_metadata_hash(module) for name, module in modules.items()}
        calibration_started = time.perf_counter()
        calibration = evaluate_alpha_policies(model, modules, {item.id: item for item in candidates}, policies, calibration_segments, device)
        calibration_seconds = time.perf_counter() - calibration_started
        chosen = choose_calibrated_alpha(calibration)
        entry_gate = calibration_entry_gate(calibration)
        timing = {
            "policy_selection_cpu": policy_seconds,
            "finite_step_calibration": calibration_seconds,
            "total_to_freeze": time.perf_counter() - started,
        }
        counts = {
            "policies": len(policies),
            "candidate_count": len(candidates),
            "calibration_anchor_forward_passes": len(calibration_segments),
            "calibration_policy_forward_passes": len(policies) * len(calibration_segments),
            "checkpoint_exports": 0,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        frozen = write_rc_frozen_selection(
            output=args.output,
            anchor=args.anchor,
            v1_candidates=args.v1_candidates,
            v1_selection=args.v1_selection,
            source_manifest=args.source_manifest,
            input_manifest=args.input_manifest,
            checked_input_manifest=checked_input,
            v1_binding=v1_binding,
            singleton_commitment=singleton_commitment,
            calibration_inputs=args.calibration_inputs,
            candidates=candidates,
            policies=policies,
            calibration=calibration,
            chosen=chosen,
            module_infeatures=module_infeatures,
            module_metadata_hashes=metadata_hashes,
            timing=timing,
            counts=counts,
            calibration_entry_gate=entry_gate,
        )
        summary = {"primary_policy": PRIMARY_POLICY, "calibration_best_alpha_control": chosen, "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"), "full_frozen": frozen}
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"primary_policy": PRIMARY_POLICY, "calibration_entry_gate": entry_gate, "frozen_selection_sha256": summary["frozen_selection_sha256"]}, indent=2, sort_keys=True))
        return summary
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        failure = {
            "stage": "freeze",
            "error": repr(exc),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "full_evaluation_allowed": False,
        }
        failure_path = args.output / f"failure_freeze_{int(time.time() * 1_000_000)}.json"
        failure_path.write_text(json.dumps(failure, indent=2, sort_keys=True), encoding="utf-8")
        raise


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("RC-AQCT audit requires exactly one visible GPU")
    target = args.output if args.output is not None else args.selection
    audit_path = target / "audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    try:
        started = time.perf_counter()
        frozen_path = args.selection / "frozen_selection.json"
        receipt_path = args.selection / "freeze_receipt.json"
        frozen = json.loads(frozen_path.read_text())
        receipt = json.loads(receipt_path.read_text())
        frozen_hash = sha256_file(frozen_path)
        if receipt.get("frozen_selection_sha256") != frozen_hash:
            raise ValueError("frozen selection receipt hash mismatch")
        if receipt.get("audit_inputs_loaded") is not False:
            raise ValueError("freeze receipt does not prove audit isolation")
        if receipt.get("expected_audit_inputs_sha256") != frozen.get("expected_audit_inputs_sha256"):
            raise ValueError("freeze receipt audit commitment mismatch")
        if frozen.get("orchestrator_source_sha256") != sha256_file(Path(__file__)):
            raise ValueError("RC-AQCT orchestrator source hash changed")
        if frozen.get("core_source_sha256") != sha256_file(Path(__file__).with_name("root_lattice_code_transport.py")):
            raise ValueError("root lattice core source hash changed")
        if frozen.get("manifest_sha256") != sha256_file(Path(frozen["source_manifest"])):
            raise ValueError("source manifest hash changed")
        if frozen.get("input_manifest_sha256") != sha256_file(Path(frozen["input_manifest"])):
            raise ValueError("input manifest hash changed")
        if frozen.get("v1_candidates_sha256") != sha256_file(Path(frozen["v1_candidates"])):
            raise ValueError("V1 candidates hash changed")
        require_calibration_entry_before_audit(frozen)
        checked_input = validate_rc_input_manifest(
            Path(frozen["input_manifest"]),
            anchor=str(frozen["anchor"]),
            calibration_inputs=Path(frozen["calibration_inputs"]),
            audit_inputs=args.audit_inputs,
            hash_supplied_files=False,
        )
        validate_v1_binding(
            anchor=str(frozen["anchor"]),
            v1_candidates=Path(frozen["v1_candidates"]),
            v1_selection=Path(frozen["v1_selection"]),
            source_manifest=Path(frozen["source_manifest"]),
            rc_input_manifest=checked_input,
        )
        candidates = load_v1_candidates(Path(frozen["v1_candidates"]))
        candidates_by_id = {item.id: item for item in candidates}
        policies = {
            label: {"alpha": alpha, "transport_ids": frozen["selections"][label]["transport_ids"]}
            for alpha, label in ((alpha, alpha_label(alpha)) for alpha in ALPHA_GRID)
        }
        policies[LINEAR_POLICY] = {
            "alpha": None,
            "transport_ids": frozen["selections"][LINEAR_POLICY]["transport_ids"],
        }
        policies[PRIMARY_POLICY] = {
            "alpha": None,
            "transport_ids": frozen["selections"][PRIMARY_POLICY]["transport_ids"],
        }
        device = torch.device("cuda:0")
        if args.max_cuda_memory_gib is not None:
            fraction = args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
            if not 0 < fraction <= 1:
                raise ValueError("invalid CUDA memory cap")
            torch.cuda.set_per_process_memory_fraction(fraction, device)
        torch.cuda.reset_peak_memory_stats()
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
        modules = _modules(model)
        expected_metadata = frozen.get("module_metadata_hashes", {})
        if expected_metadata:
            current_metadata = {name: module_metadata_hash(modules[name]) for name in expected_metadata}
            if current_metadata != expected_metadata:
                raise ValueError("loaded model metadata differs from frozen RC-AQCT receipt")

        audit_data_access_started_at_unix = time.time()
        audit_inputs_sha256 = sha256_file(args.audit_inputs)
        if audit_inputs_sha256 != frozen["expected_audit_inputs_sha256"]:
            raise ValueError("audit9/10 file hash does not match precommitted manifest hash")
        audit_ids = load_audit_inputs(args.audit_inputs)
        if tensor_sha256(audit_ids) != frozen["expected_audit_input_ids_tensor_sha256"]:
            raise ValueError("audit9/10 tensor hash does not match precommitted manifest hash")
        audit_segments = audit_batches(audit_ids)
        frozen_before_audit = float(frozen["selection_frozen_at_unix"]) <= audit_data_access_started_at_unix

        structure_receipts = {}
        for label in POLICY_LABELS:
            transports = [candidates_by_id[item] for item in frozen["selections"][label]["transport_ids"]]
            structure_receipts[label] = audit_packed_replay_structure(modules, transports)
        audit_rows = evaluate_alpha_policies(model, modules, candidates_by_id, policies, audit_segments, device)
        singleton_bank, singleton_receipt = load_committed_singleton_bank(
            frozen,
            source_manifest=Path(frozen["source_manifest"]),
        )
        singleton_originals: dict[str, torch.Tensor] = {}
        try:
            singleton_originals, singleton_apply = apply_selection_actions(
                modules,
                singleton_bank,
                expected_group_size=128,
            )
            singleton_nll = mean_nll_segments(model, audit_segments, device)
        finally:
            singleton_restore = restore_selection_actions(modules, singleton_originals)
        gates = rc_audit_gates(
            chosen_label=frozen["chosen_label"],
            calibration=frozen["calibration"],
            audit=audit_rows,
            selections=frozen["selections"],
            singleton_nll=singleton_nll,
            calibration_entry_passed=bool(frozen["calibration_entry_gate"]["passed"]),
            frozen_before_audit=frozen_before_audit,
            structure_gate=True,
        )
        payload = {
            "scope": "SCR-AQCT audit9/10; no reselection",
            "frozen_selection_sha256": frozen_hash,
            "freeze_receipt_sha256": sha256_file(receipt_path),
            "audit_inputs_sha256": audit_inputs_sha256,
            "audit_input_ids_tensor_sha256": tensor_sha256(audit_ids),
            "audit_data_access_started_at_unix": audit_data_access_started_at_unix,
            "frozen_before_audit_data_access": frozen_before_audit,
            "audit": audit_rows,
            "chosen_label": frozen["chosen_label"],
            "primary_policy": frozen["primary_policy"],
            "calibration_best_alpha_control": frozen["calibration_best_alpha_control"],
            "p0_gates": gates,
            "structure_receipts": structure_receipts,
            "counts": {
                "anchor_forward_passes": len(audit_segments),
                "policy_forward_passes": len(policies) * len(audit_segments),
                "singleton_forward_passes": len(audit_segments),
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
            "timing_seconds": {"total_audit": time.perf_counter() - started},
            "singleton_control": {
                **singleton_receipt,
                "audit_nll": singleton_nll,
                "apply_receipts": singleton_apply,
                "restore_receipt": singleton_restore,
            },
        }
        target.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"primary_policy": frozen["primary_policy"], "p0_gates": gates}, indent=2, sort_keys=True))
        return payload
    except Exception as exc:
        target.mkdir(parents=True, exist_ok=True)
        failure_path = target / f"failure_audit_{int(time.time() * 1_000_000)}.json"
        failure_path.write_text(
            json.dumps(
                {
                    "stage": "audit",
                    "error": repr(exc),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "full_evaluation_allowed": False,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--v1-candidates", type=Path, required=True)
    freeze.add_argument("--v1-selection", type=Path, required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--calibration-inputs", type=Path, required=True, help="physically separate exact [2,2048] segment7/8 file")
    freeze.add_argument("--singleton-responses", type=Path, required=True)
    freeze.add_argument("--singleton-selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--max-cuda-memory-gib", type=float)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.set_defaults(func=command_freeze)
    audit = sub.add_parser("audit")
    audit.add_argument("--selection", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True, help="physically separate exact [2,2048] segment9/10 file")
    audit.add_argument("--output", type=Path)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float)
    audit.set_defaults(func=command_audit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
