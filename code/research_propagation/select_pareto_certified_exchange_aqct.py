"""PEX-AQCT freeze/audit orchestration helpers.

This module is the GPU-facing orchestration shell for the preregistered
Pareto-Certified Exchange AQCT protocol.  The functions here are intentionally
small and CPU-testable: they validate manifests and immutable receipts, build
the frozen PEX exchange-prefix/control layouts, and enforce calibration/audit
gates before any audit tensor or model load is allowed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from research_propagation.pareto_certified_exchange import (
    PREFIX_RADII,
    pareto_certified_exchange_path,
)
from research_propagation.prepare_pex_aqct_segments import sha256_file, tensor_sha256
from research_propagation.root_lattice_code_transport import greedy_transport_selection
from research_propagation.select_activation_quotient_code_transport import (
    PackedTransport,
    apply_selection_actions,
    audit_batches,
    audit_packed_replay_structure,
    load_audit_inputs,
    load_committed_singleton_bank,
    mean_nll_segments,
    module_metadata_hash,
    restore_selection_actions,
    validate_and_commit_singleton_baseline,
    validate_selection_structure,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_risk_calibrated_code_transport import evaluate_policy_nll


PROTOCOL = "pareto_certified_exchange_aqct"
PROTOCOL_REPORT = "report/pareto_certified_exchange_aqct_protocol_20260914-223000.md"
CONSTRUCTION_LOGICAL_SEGMENTS = (4, 5, 6)
CALIBRATION_LOGICAL_SEGMENTS = (7, 8)
AUDIT_LOGICAL_SEGMENTS = (11, 12)
PREFIX_K = (0, 1, 2, 4, 8, 16)
DEFAULT_BUDGET_TRANSPORTS = 128
DEFAULT_CODE_BUDGET = 256
DEFAULT_MAX_EXCHANGES = 16
CONTROL_LABELS = ("linear", "alpha0", "alpha0p125", "alpha1", "scr")
ALL_SELECTION_LABELS = tuple(f"pex_k{k}" for k in PREFIX_K) + CONTROL_LABELS


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_sha256() -> str:
    return sha256_file(Path(__file__))


def core_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("pareto_certified_exchange.py"))


def segment_preparer_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("prepare_pex_aqct_segments.py"))


def root_lattice_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("root_lattice_code_transport.py"))


def aqct_executor_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("select_activation_quotient_code_transport.py"))


def rc_evaluator_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("select_risk_calibrated_code_transport.py"))


def checkpoint_loader_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("select_counterfactual_blocks.py"))


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value.lower()):
        raise ValueError(f"{label} must be a 64-character SHA256 hex string")
    return value


def validate_pex_input_manifest(path: Path, *, anchor: str | None = None) -> dict[str, Any]:
    """Validate split/hash metadata without loading any tensor."""

    manifest = json.loads(path.read_text())
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("PEX input manifest protocol mismatch")
    if manifest.get("protocol_report") != PROTOCOL_REPORT:
        raise ValueError("PEX input manifest protocol report mismatch")
    if manifest.get("dataset") != "wikitext/wikitext-2-raw-v1 train" or int(manifest.get("seqlen", -1)) != 2048:
        raise ValueError("PEX input manifest dataset/seqlen mismatch")
    if manifest.get("physical_separation") is not True:
        raise ValueError("PEX input manifest must assert physical separation")
    if manifest.get("source_sha256") != segment_preparer_source_sha256():
        raise ValueError("PEX input manifest preparer source hash mismatch")
    if anchor is not None and manifest.get("anchor_tokenizer") != anchor:
        raise ValueError("PEX input manifest anchor/tokenizer mismatch")
    expected = {
        "construction": (CONSTRUCTION_LOGICAL_SEGMENTS, [3, 2048]),
        "calibration": (CALIBRATION_LOGICAL_SEGMENTS, [2, 2048]),
        "audit": (AUDIT_LOGICAL_SEGMENTS, [2, 2048]),
    }
    for name, (segments, shape) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"PEX input manifest missing {name}")
        if section.get("logical_segments") != list(segments) or section.get("shape") != shape:
            raise ValueError(f"PEX input manifest invalid {name} split")
        _require_sha256(section.get("file_sha256"), f"{name} file_sha256")
        _require_sha256(section.get("input_ids_tensor_sha256"), f"{name} input_ids_tensor_sha256")
    return manifest


def validate_pex_source_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    protocol = manifest.get("protocol")
    if isinstance(protocol, str) and protocol not in {PROTOCOL, "activation_quotient_code_transport"}:
        raise ValueError("source manifest protocol is not compatible with PEX-AQCT")
    return manifest


def load_v1_candidates(path: Path) -> list[PackedTransport]:
    payload = json.loads(path.read_text())
    candidates = [PackedTransport.from_dict(row) for row in payload.get("candidates", [])]
    if not candidates:
        raise ValueError("V1 candidates file contains no candidates")
    return candidates


def validate_v1_freeze_binding(
    *,
    anchor: str,
    v1_candidates: Path,
    v1_selection: Path,
    source_manifest: Path,
    pex_input_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind PEX to V1 candidates/selection/source and frozen singleton state."""

    frozen_path = v1_selection / "frozen_selection.json"
    receipt_path = v1_selection / "freeze_receipt.json"
    if not frozen_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("V1 selection must contain frozen_selection.json and freeze_receipt.json")
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    frozen_hash = sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("V1 immutable freeze receipt hash mismatch")
    if receipt.get("freeze_completed_before_audit") is not True:
        raise ValueError("V1 freeze receipt does not prove pre-audit freezing")
    if receipt.get("audit_segments_loaded") is not False:
        raise ValueError("V1 freeze receipt indicates audit data was already loaded")
    if frozen.get("anchor") != anchor:
        raise ValueError("V1 anchor differs from PEX anchor")
    if frozen.get("candidates_sha256") != sha256_file(v1_candidates):
        raise ValueError("V1 frozen selection does not bind supplied candidates")
    if frozen.get("manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("V1 frozen selection source manifest mismatch")
    if frozen.get("construction_inputs_sha256") != pex_input_manifest["construction"]["file_sha256"]:
        raise ValueError("PEX construction rows 4--6 do not match frozen V1 construction")
    if frozen.get("expected_audit_inputs_sha256") != pex_input_manifest["calibration"]["file_sha256"]:
        raise ValueError("PEX calibration rows 7--8 must match V1 frozen audit rows")
    singleton = frozen.get("singleton_baseline_commitment") or frozen.get("singleton_control")
    if not isinstance(singleton, dict) or int(singleton.get("code_budget", 0)) != DEFAULT_CODE_BUDGET:
        raise ValueError("V1 frozen selection must bind the frozen singleton-256 control")
    return {
        "v1_frozen_selection_sha256": frozen_hash,
        "v1_freeze_receipt_sha256": sha256_file(receipt_path),
        "v1_candidates_sha256": sha256_file(v1_candidates),
        "v1_source_manifest_sha256": sha256_file(source_manifest),
        "singleton_commitment_sha256": json_sha256(singleton),
    }


def _to_root_candidates(candidates: Sequence[PackedTransport]):
    return [candidate.to_root_candidate() for candidate in candidates]


def _ids_from_policy(candidates: Sequence[PackedTransport], *, mode: str, budget: int, alpha: float = 1.0) -> list[str]:
    result = greedy_transport_selection(
        _to_root_candidates(candidates),
        budget=budget,
        mode=mode,
        alpha=alpha,
        row_conflict=True,
        enforce_coordinate_conflict=True,
    )
    if not result["exhausted_budget"]:
        raise ValueError(f"{mode} policy could not exhaust transport budget")
    return list(result["selected_ids"])


def build_pex_prefix_and_control_selections(
    candidates: Sequence[PackedTransport],
    *,
    budget: int = DEFAULT_BUDGET_TRANSPORTS,
    max_exchanges: int = DEFAULT_MAX_EXCHANGES,
    prefix_radii: Sequence[int] = PREFIX_K,
) -> dict[str, Any]:
    """Build the single PEX exchange path plus fixed same-budget controls."""

    roots = _to_root_candidates(candidates)
    path = pareto_certified_exchange_path(
        roots,
        budget=budget,
        max_exchanges=max_exchanges,
        prefix_radii=prefix_radii,
    )
    selections = {
        f"pex_k{int(k)}": {
            "transport_ids": list(path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_radius": int(k),
            "applied_exchanges": int(path["prefix_selections"][str(k)]["applied_exchanges"]),
            "rule": "same frozen PEX exchange path prefix",
        }
        for k in prefix_radii
    }
    selections["linear"] = {"transport_ids": list(path["linear_base"]["transport_ids"]), "rule": "PEX Linear K=0 control"}
    selections["alpha0"] = {"transport_ids": _ids_from_policy(candidates, mode="shrinkage", alpha=0.0, budget=budget), "alpha": 0.0}
    selections["alpha0p125"] = {"transport_ids": _ids_from_policy(candidates, mode="shrinkage", alpha=0.125, budget=budget), "alpha": 0.125}
    selections["alpha1"] = {"transport_ids": _ids_from_policy(candidates, mode="shrinkage", alpha=1.0, budget=budget), "alpha": 1.0}
    selections["scr"] = {"transport_ids": _ids_from_policy(candidates, mode="reliability", budget=budget), "rule": "SCR reliability control"}
    validate_selection_budget_layout(selections, budget=budget)
    return {
        "path": path,
        "selections": selections,
        "candidate_count": len(candidates),
        "budget_transports": budget,
        "code_budget": 2 * budget,
        "checkpoint_exports": 0,
    }


def validate_selection_budget_layout(selections: Mapping[str, Mapping[str, Any]], *, budget: int) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for label, selection in selections.items():
        ids = list(selection.get("transport_ids", []))
        if len(ids) != budget:
            raise ValueError(f"{label} must contain exactly {budget} transports")
        if len(set(ids)) != budget:
            raise ValueError(f"{label} contains duplicate transports")
        counts[label] = 2 * len(ids)
    if any(count != 2 * budget for count in counts.values()):
        raise ValueError("all selections must use the same 256-code budget")
    return counts


def choose_calibrated_pex_prefix(calibration_nll: Mapping[str, Sequence[float]], *, prefix_radii: Sequence[int] = PREFIX_K) -> dict[str, Any]:
    rows = []
    for k in prefix_radii:
        label = f"pex_k{int(k)}"
        values = [float(value) for value in calibration_nll[label]]
        if len(values) != 2:
            raise ValueError(f"{label} must contain cal7/cal8 NLL values")
        rows.append((sum(values) / 2.0, int(k), label, values))
    avg, radius, label, values = min(rows, key=lambda item: (item[0], item[1]))
    return {"label": label, "K": radius, "average_nll": avg, "segment_nll": values}


def calibration_entry_gate(
    *,
    chosen: Mapping[str, Any],
    calibration_nll: Mapping[str, Sequence[float]],
    anchor_nll: Sequence[float],
    structure_ok: bool,
    hash_ok: bool,
) -> dict[str, Any]:
    linear = [float(value) for value in calibration_nll["linear"]]
    chosen_values = [float(value) for value in calibration_nll[str(chosen["label"])]]
    anchor_values = [float(value) for value in anchor_nll]
    chosen_avg = sum(chosen_values) / len(chosen_values)
    linear_avg = sum(linear) / len(linear)
    anchor_avg = sum(anchor_values) / len(anchor_values)
    checks = {
        "chosen_k_positive": int(chosen["K"]) > 0,
        "pex_avg_strictly_beats_linear": chosen_avg < linear_avg,
        "pex_each_segment_within_1p001_linear": all(pex <= lin * 1.001 for pex, lin in zip(chosen_values, linear)),
        "pex_improves_anchor": chosen_avg < anchor_avg,
        "structure_ok": bool(structure_ok),
        "hash_ok": bool(hash_ok),
    }
    return {"passed": all(checks.values()), "checks": checks, "chosen_average_nll": chosen_avg, "linear_average_nll": linear_avg}


def require_calibration_entry_before_audit(frozen: Mapping[str, Any]) -> None:
    gate = frozen.get("calibration_entry_gate")
    if not isinstance(gate, Mapping) or gate.get("passed") is not True:
        raise ValueError("calibration entry failed; audit11/12 tensors must remain unaccessed")
    if int(frozen.get("chosen_K", 0)) <= 0:
        raise ValueError("chosen PEX K must be positive before audit")


def audit_p0_gate(
    *,
    chosen_label: str,
    audit_nll: Mapping[str, Sequence[float]],
    anchor_nll: Sequence[float],
    singleton_nll: Sequence[float],
    control_oracle_nll: Mapping[str, Sequence[float]],
    selections: Mapping[str, Mapping[str, Any]],
    structure_ok: bool,
    freeze_ok: bool,
    hash_ok: bool,
) -> dict[str, Any]:
    chosen_values = [float(value) for value in audit_nll[chosen_label]]
    linear = [float(value) for value in audit_nll["linear"]]
    anchor = [float(value) for value in anchor_nll]
    singleton = [float(value) for value in singleton_nll]
    chosen_avg = sum(chosen_values) / len(chosen_values)
    linear_avg = sum(linear) / len(linear)
    anchor_avg = sum(anchor) / len(anchor)
    singleton_avg = sum(singleton) / len(singleton)
    oracle_avgs = [sum(float(value) for value in values) / len(values) for values in control_oracle_nll.values()]
    best_oracle = min(oracle_avgs) if oracle_avgs else chosen_avg
    checks = {
        "pex_avg_strictly_beats_linear": chosen_avg < linear_avg,
        "pex_each_segment_within_1p001_linear": all(pex <= lin * 1.001 for pex, lin in zip(chosen_values, linear)),
        "pex_within_0p1_percent_all_control_oracle": chosen_avg <= best_oracle * 1.001,
        "pex_improves_anchor": chosen_avg < anchor_avg,
        "pex_distinct_from_linear": set(selections[chosen_label]["transport_ids"]) != set(selections["linear"]["transport_ids"]),
        "singleton_within_0p5_percent": chosen_avg <= singleton_avg * 1.005,
        "structure_ok": bool(structure_ok),
        "freeze_ok": bool(freeze_ok),
        "hash_ok": bool(hash_ok),
    }
    return {"passed": all(checks.values()), "checks": checks, "chosen_average_nll": chosen_avg, "linear_average_nll": linear_avg}


def _modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}


def _configure_cuda_memory(device: torch.device, max_cuda_memory_gib: float | None) -> None:
    if max_cuda_memory_gib is None:
        return
    fraction = max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("invalid CUDA memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction, device)


def _check_manifest_supplied_file(manifest: Mapping[str, Any], section: str, supplied: Path, *, verify_hash: bool) -> None:
    row = manifest[section]
    if Path(str(row.get("path", ""))).resolve() != supplied.resolve():
        raise ValueError(f"supplied {section} path differs from PEX input manifest")
    if verify_hash and sha256_file(supplied) != row["file_sha256"]:
        raise ValueError(f"supplied {section} file hash differs from PEX input manifest")


def _segment_nlls_for_transports(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates_by_id: Mapping[str, PackedTransport],
    transport_ids: Sequence[str],
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[list[float], list[dict[str, Any]]]:
    transports = [candidates_by_id[str(item)] for item in transport_ids]
    segment_nll: list[float] = []
    receipts = []
    for segment in segments:
        nll, receipt = evaluate_policy_nll(model, modules, transports, [segment], device)
        segment_nll.append(float(nll))
        receipts.append(receipt)
    return segment_nll, receipts


def evaluate_unique_selection_nlls(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates_by_id: Mapping[str, PackedTransport],
    selections: Mapping[str, Mapping[str, Any]],
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate each unique transport set once and alias duplicate labels honestly."""

    anchor_by_segment = [float(mean_nll_segments(model, [segment], device)) for segment in segments]
    cache: dict[tuple[str, ...], dict[str, Any]] = {}
    result: dict[str, Any] = {}
    unique_policy_forwards = 0
    for label in sorted(selections):
        key = tuple(sorted(str(item) for item in selections[label]["transport_ids"]))
        if key not in cache:
            segment_nll, receipts = _segment_nlls_for_transports(
                model=model,
                modules=modules,
                candidates_by_id=candidates_by_id,
                transport_ids=selections[label]["transport_ids"],
                segments=segments,
                device=device,
            )
            unique_policy_forwards += len(segments)
            cache[key] = {"segment_nll": segment_nll, "receipts": receipts, "evaluated_once_for_labels": []}
        cache[key]["evaluated_once_for_labels"].append(label)
        segment_nll = list(cache[key]["segment_nll"])
        result[label] = {
            "segment_nll": segment_nll,
            "average_nll": sum(segment_nll) / len(segment_nll),
            "anchor_segment_nll": anchor_by_segment,
            "anchor_referenced_segment_deltas": [
                nll - anchor for nll, anchor in zip(segment_nll, anchor_by_segment)
            ],
            "receipts": cache[key]["receipts"],
            "dedup_key_sha256": json_sha256(list(key)),
        }
    duplicate_labels = {}
    for key, labels in cache.items():
        aliases = labels["evaluated_once_for_labels"]
        if len(aliases) > 1:
            duplicate_labels[json_sha256(list(key))] = list(aliases)
    counts = {
        "anchor_forward_passes": len(segments),
        "unique_policy_forward_passes": unique_policy_forwards,
        "logical_policy_forward_passes": len(selections) * len(segments),
        "unique_transport_sets_evaluated": len(cache),
        "duplicate_labels": duplicate_labels,
    }
    return result, counts


def _write_failure(output: Path, *, stage: str, exc: BaseException) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"failure_{stage}_{int(time.time() * 1_000_000)}.json"
    path.write_text(
        json.dumps(
            {
                "stage": stage,
                "error": repr(exc),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "full_evaluation_allowed": False,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return path


def write_pex_freeze(
    *,
    output: Path,
    anchor: str,
    input_manifest_path: Path,
    input_manifest: Mapping[str, Any],
    source_manifest: Path,
    v1_candidates: Path,
    v1_binding: Mapping[str, Any],
    singleton_commitment: Mapping[str, Any],
    candidates: Sequence[PackedTransport],
    selection_payload: Mapping[str, Any],
    calibration_nll: Mapping[str, Sequence[float]],
    chosen: Mapping[str, Any],
    calibration_entry: Mapping[str, Any],
    module_infeatures: Mapping[str, int] | None = None,
    module_metadata_hashes: Mapping[str, str] | None = None,
    timing: Mapping[str, float],
    counts: Mapping[str, Any] | None = None,
    peak_memory_gib: float | None = None,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    candidates_payload = [candidate.to_dict() for candidate in candidates]
    selections = selection_payload["selections"]
    code_counts = validate_selection_budget_layout(selections, budget=int(selection_payload["budget_transports"]))
    candidate_by_id = {candidate.id: candidate for candidate in candidates}
    structure = {}
    if module_infeatures is not None:
        structure = validate_selection_structure(
            selections=selections,
            candidate_by_id=candidate_by_id,
            module_infeatures=module_infeatures,
            budget_transports=int(selection_payload["budget_transports"]),
        )
    frozen = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "anchor": anchor,
        "input_manifest": str(input_manifest_path),
        "source_manifest": str(source_manifest),
        "v1_candidates": str(v1_candidates),
        "orchestrator_source_sha256": source_sha256(),
        "core_source_sha256": core_source_sha256(),
        "segment_preparer_source_sha256": segment_preparer_source_sha256(),
        "root_lattice_source_sha256": root_lattice_source_sha256(),
        "aqct_executor_source_sha256": aqct_executor_source_sha256(),
        "rc_evaluator_source_sha256": rc_evaluator_source_sha256(),
        "checkpoint_loader_source_sha256": checkpoint_loader_source_sha256(),
        "source_manifest_sha256": sha256_file(source_manifest),
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "candidates_sha256": sha256_file(v1_candidates),
        "candidate_payload_sha256": json_sha256(candidates_payload),
        "expected_audit11_12_file_sha256": input_manifest["audit"]["file_sha256"],
        "expected_audit11_12_tensor_sha256": input_manifest["audit"]["input_ids_tensor_sha256"],
        "construction_inputs_sha256": input_manifest["construction"]["file_sha256"],
        "calibration_inputs_sha256": input_manifest["calibration"]["file_sha256"],
        "v1_binding": dict(v1_binding),
        "singleton_baseline_commitment": dict(singleton_commitment),
        "selections": selections,
        "pex_exchange_path": dict(selection_payload["path"]),
        "pex_exchange_path_sha256": json_sha256(selection_payload["path"]),
        "transport_budget": int(selection_payload["budget_transports"]),
        "code_budget": int(selection_payload["code_budget"]),
        "candidate_count": int(selection_payload["candidate_count"]),
        "prefix_K": [int(value) for value in PREFIX_K],
        "actual_code_counts": code_counts,
        "structure_receipts": structure,
        "module_metadata_hashes": dict(sorted((module_metadata_hashes or {}).items())),
        "chosen_label": str(chosen["label"]),
        "chosen_K": int(chosen["K"]),
        "calibration_nll": {
            key: (dict(value) if isinstance(value, Mapping) else {"segment_nll": list(value)})
            for key, value in calibration_nll.items()
        },
        "calibration_entry_gate": dict(calibration_entry),
        "checkpoint_exports": 0,
        "counts": {
            **dict(counts or {}),
            "forward_passes": int(
                (counts or {}).get(
                    "calibration_forward_passes",
                    (counts or {}).get("forward_passes", timing.get("forward_passes", 0)),
                )
            ),
            "checkpoint_exports": 0,
        },
        "timing_seconds": {
            "cpu_selection": float(timing.get("cpu_selection", 0.0)),
            "calibration": float(timing.get("calibration", 0.0)),
            "total_to_freeze": float(timing.get("total", 0.0)),
        },
        "peak_memory_gib": peak_memory_gib,
        "audit_inputs_loaded": False,
        "freeze_completed_before_audit": True,
        "selection_frozen_at_unix": time.time(),
    }
    frozen_path = output / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    receipt = {
        "protocol": PROTOCOL,
        "frozen_selection_sha256": sha256_file(frozen_path),
        "orchestrator_source_sha256": frozen["orchestrator_source_sha256"],
        "core_source_sha256": frozen["core_source_sha256"],
        "segment_preparer_source_sha256": frozen["segment_preparer_source_sha256"],
        "root_lattice_source_sha256": frozen["root_lattice_source_sha256"],
        "aqct_executor_source_sha256": frozen["aqct_executor_source_sha256"],
        "rc_evaluator_source_sha256": frozen["rc_evaluator_source_sha256"],
        "checkpoint_loader_source_sha256": frozen["checkpoint_loader_source_sha256"],
        "candidate_payload_sha256": frozen["candidate_payload_sha256"],
        "expected_audit11_12_file_sha256": frozen["expected_audit11_12_file_sha256"],
        "expected_audit11_12_tensor_sha256": frozen["expected_audit11_12_tensor_sha256"],
        "checkpoint_exports": 0,
        "audit_inputs_loaded": False,
        "freeze_completed_before_audit": True,
    }
    (output / "freeze_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "protocol": PROTOCOL,
        "chosen_label": frozen["chosen_label"],
        "chosen_K": frozen["chosen_K"],
        "checkpoint_exports": 0,
        "forward_passes": int(frozen["counts"].get("calibration_forward_passes", frozen["counts"].get("forward_passes", 0))),
        "cpu_selection_seconds": frozen["timing_seconds"]["cpu_selection"],
        "calibration_seconds": frozen["timing_seconds"]["calibration"],
        "total_to_freeze_seconds": frozen["timing_seconds"]["total_to_freeze"],
        "entry_gate_passed": bool(frozen["calibration_entry_gate"]["passed"]),
        "exchange_count": len(frozen["pex_exchange_path"]["exchange_history"]),
        "peak_memory_gib": peak_memory_gib,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frozen


def validate_freeze_receipt(
    *,
    selection_dir: Path,
    input_manifest_path: Path,
    source_manifest: Path,
    v1_candidates: Path,
) -> dict[str, Any]:
    frozen_path = selection_dir / "frozen_selection.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("frozen_selection_sha256") != sha256_file(frozen_path):
        raise ValueError("PEX frozen selection receipt hash mismatch")
    if frozen.get("protocol_report_sha256") != sha256_file(Path(PROTOCOL_REPORT)):
        raise ValueError("PEX protocol report hash mismatch")
    if frozen.get("orchestrator_source_sha256") != source_sha256():
        raise ValueError("PEX orchestrator source hash mismatch")
    if frozen.get("core_source_sha256") != core_source_sha256():
        raise ValueError("PEX core source hash mismatch")
    if frozen.get("segment_preparer_source_sha256") != segment_preparer_source_sha256():
        raise ValueError("PEX segment preparer source hash mismatch")
    if frozen.get("root_lattice_source_sha256") != root_lattice_source_sha256():
        raise ValueError("root lattice source hash mismatch")
    if frozen.get("aqct_executor_source_sha256") != aqct_executor_source_sha256():
        raise ValueError("AQCT executor source hash mismatch")
    if frozen.get("rc_evaluator_source_sha256") != rc_evaluator_source_sha256():
        raise ValueError("RC evaluator source hash mismatch")
    if frozen.get("checkpoint_loader_source_sha256") != checkpoint_loader_source_sha256():
        raise ValueError("checkpoint loader source hash mismatch")
    if frozen.get("source_manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("PEX source manifest hash mismatch")
    if frozen.get("input_manifest_sha256") != sha256_file(input_manifest_path):
        raise ValueError("PEX input manifest hash mismatch")
    if frozen.get("candidates_sha256") != sha256_file(v1_candidates):
        raise ValueError("PEX candidate file hash mismatch")
    return frozen


def audit_preflight_then_load(
    *,
    selection_dir: Path,
    input_manifest_path: Path,
    source_manifest: Path,
    v1_candidates: Path,
    audit_loader: Callable[[Mapping[str, Any]], Any],
) -> Any:
    frozen = validate_freeze_receipt(
        selection_dir=selection_dir,
        input_manifest_path=input_manifest_path,
        source_manifest=source_manifest,
        v1_candidates=v1_candidates,
    )
    require_calibration_entry_before_audit(frozen)
    manifest = validate_pex_input_manifest(input_manifest_path, anchor=frozen.get("anchor"))
    if frozen["expected_audit11_12_file_sha256"] != manifest["audit"]["file_sha256"]:
        raise ValueError("audit11/12 file hash does not match frozen expectation")
    if frozen["expected_audit11_12_tensor_sha256"] != manifest["audit"]["input_ids_tensor_sha256"]:
        raise ValueError("audit11/12 tensor hash does not match frozen expectation")
    return audit_loader(manifest["audit"])


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    require_exactly_one_visible_gpu(torch.cuda.device_count)
    try:
        started = time.perf_counter()
        checked_input = validate_pex_input_manifest(args.input_manifest, anchor=args.anchor)
        validate_pex_source_manifest(args.source_manifest)
        _check_manifest_supplied_file(checked_input, "calibration", args.calibration_inputs, verify_hash=True)
        v1_binding = validate_v1_freeze_binding(
            anchor=args.anchor,
            v1_candidates=args.v1_candidates,
            v1_selection=args.v1_selection,
            source_manifest=args.source_manifest,
            pex_input_manifest=checked_input,
        )
        singleton_commitment = validate_and_commit_singleton_baseline(
            responses_dir=args.singleton_responses,
            selection_dir=args.singleton_selection,
            source_manifest=args.source_manifest,
        )
        candidates = load_v1_candidates(args.v1_candidates)
        selection_started = time.perf_counter()
        selection_payload = build_pex_prefix_and_control_selections(candidates, budget=DEFAULT_BUDGET_TRANSPORTS)
        cpu_selection_seconds = time.perf_counter() - selection_started
        calibration_ids = load_audit_inputs(args.calibration_inputs)
        if tensor_sha256(calibration_ids) != checked_input["calibration"]["input_ids_tensor_sha256"]:
            raise ValueError("calibration tensor hash differs from PEX input manifest")
        calibration_segments = audit_batches(calibration_ids)
        device = torch.device("cuda:0")
        _configure_cuda_memory(device, args.max_cuda_memory_gib)
        torch.cuda.reset_peak_memory_stats()
        model, _ = load_checkpoint(
            args.anchor,
            loader=args.loader,
            dtype=torch.bfloat16,
            device=device,
            gptq_backend=args.gptq_backend,
        )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = _modules(model)
        module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
        module_hashes = {name: module_metadata_hash(module) for name, module in modules.items()}
        candidates_by_id = {candidate.id: candidate for candidate in candidates}
        calibration_started = time.perf_counter()
        calibration_rows, eval_counts = evaluate_unique_selection_nlls(
            model=model,
            modules=modules,
            candidates_by_id=candidates_by_id,
            selections=selection_payload["selections"],
            segments=calibration_segments,
            device=device,
        )
        calibration_seconds = time.perf_counter() - calibration_started
        chosen = choose_calibrated_pex_prefix(
            {label: row["segment_nll"] for label, row in calibration_rows.items()}
        )
        entry_gate = calibration_entry_gate(
            chosen=chosen,
            calibration_nll={label: row["segment_nll"] for label, row in calibration_rows.items()},
            anchor_nll=next(iter(calibration_rows.values()))["anchor_segment_nll"],
            structure_ok=True,
            hash_ok=True,
        )
        counts = {
            **eval_counts,
            "candidate_count": len(candidates),
            "selection_labels": len(selection_payload["selections"]),
            "calibration_forward_passes": eval_counts["anchor_forward_passes"] + eval_counts["unique_policy_forward_passes"],
            "checkpoint_exports": 0,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        frozen = write_pex_freeze(
            output=args.output,
            anchor=args.anchor,
            input_manifest_path=args.input_manifest,
            input_manifest=checked_input,
            source_manifest=args.source_manifest,
            v1_candidates=args.v1_candidates,
            v1_binding=v1_binding,
            singleton_commitment=singleton_commitment,
            candidates=candidates,
            selection_payload=selection_payload,
            calibration_nll=calibration_rows,
            chosen=chosen,
            calibration_entry=entry_gate,
            module_infeatures=module_infeatures,
            module_metadata_hashes=module_hashes,
            timing={
                "cpu_selection": cpu_selection_seconds,
                "calibration": calibration_seconds,
                "total": time.perf_counter() - started,
            },
            counts=counts,
            peak_memory_gib=(torch.cuda.max_memory_allocated() / 1024**3),
        )
        print(
            json.dumps(
                {
                    "chosen_label": frozen["chosen_label"],
                    "chosen_K": frozen["chosen_K"],
                    "calibration_entry_gate": entry_gate,
                    "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return frozen
    except Exception as exc:
        _write_failure(args.output, stage="freeze", exc=exc)
        raise


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    require_exactly_one_visible_gpu(torch.cuda.device_count)
    target = args.output if args.output is not None else args.selection_dir
    audit_path = target / "audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    try:
        started = time.perf_counter()
        frozen = validate_freeze_receipt(
            selection_dir=args.selection_dir,
            input_manifest_path=args.input_manifest,
            source_manifest=args.source_manifest,
            v1_candidates=args.v1_candidates,
        )
        if str(frozen.get("anchor")) != args.anchor:
            raise ValueError("audit anchor differs from frozen selection")
        require_calibration_entry_before_audit(frozen)
        checked_input = validate_pex_input_manifest(args.input_manifest, anchor=args.anchor)
        _check_manifest_supplied_file(checked_input, "audit", args.audit_inputs, verify_hash=False)
        validate_v1_freeze_binding(
            anchor=args.anchor,
            v1_candidates=args.v1_candidates,
            v1_selection=args.v1_selection,
            source_manifest=args.source_manifest,
            pex_input_manifest=checked_input,
        )
        singleton_commitment = validate_and_commit_singleton_baseline(
            responses_dir=args.singleton_responses,
            selection_dir=args.singleton_selection,
            source_manifest=args.source_manifest,
        )
        if json_sha256(singleton_commitment) != json_sha256(frozen.get("singleton_baseline_commitment", {})):
            raise ValueError("singleton commitment differs from frozen receipt")
        candidates = load_v1_candidates(args.v1_candidates)
        candidates_by_id = {candidate.id: candidate for candidate in candidates}
        audit_data_access_started_at_unix = time.time()
        audit_file_hash = sha256_file(args.audit_inputs)
        if audit_file_hash != frozen["expected_audit11_12_file_sha256"]:
            raise ValueError("audit11/12 file hash does not match frozen expectation")
        device = torch.device("cuda:0")
        _configure_cuda_memory(device, args.max_cuda_memory_gib)
        torch.cuda.reset_peak_memory_stats()
        model, _ = load_checkpoint(
            args.anchor,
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
                raise ValueError("loaded model metadata differs from frozen PEX receipt")
        audit_ids = load_audit_inputs(args.audit_inputs)
        audit_tensor_hash = tensor_sha256(audit_ids)
        if audit_tensor_hash != frozen["expected_audit11_12_tensor_sha256"]:
            raise ValueError("audit11/12 tensor hash does not match frozen expectation")
        audit_segments = audit_batches(audit_ids)
        structure_receipts = {}
        for label, selection in frozen["selections"].items():
            transports = [candidates_by_id[str(item)] for item in selection["transport_ids"]]
            structure_receipts[label] = audit_packed_replay_structure(modules, transports)
        audit_rows, eval_counts = evaluate_unique_selection_nlls(
            model=model,
            modules=modules,
            candidates_by_id=candidates_by_id,
            selections=frozen["selections"],
            segments=audit_segments,
            device=device,
        )
        singleton_bank, singleton_receipt = load_committed_singleton_bank(
            frozen,
            source_manifest=args.source_manifest,
        )
        singleton_originals: dict[str, torch.Tensor] = {}
        try:
            singleton_originals, singleton_apply = apply_selection_actions(
                modules,
                singleton_bank,
                expected_group_size=128,
            )
            singleton_segment_nll = [float(mean_nll_segments(model, [segment], device)) for segment in audit_segments]
        finally:
            singleton_restore = restore_selection_actions(modules, singleton_originals)
        chosen_label = str(frozen["chosen_label"])
        control_labels = [label for label in CONTROL_LABELS if label in audit_rows]
        gates = audit_p0_gate(
            chosen_label=chosen_label,
            audit_nll={label: row["segment_nll"] for label, row in audit_rows.items()},
            anchor_nll=next(iter(audit_rows.values()))["anchor_segment_nll"],
            singleton_nll=singleton_segment_nll,
            control_oracle_nll={label: audit_rows[label]["segment_nll"] for label in control_labels},
            selections=frozen["selections"],
            structure_ok=all(row["integer_codes"] == DEFAULT_CODE_BUDGET for row in structure_receipts.values()),
            freeze_ok=bool(frozen.get("freeze_completed_before_audit")) and float(frozen.get("selection_frozen_at_unix", 0.0)) <= audit_data_access_started_at_unix,
            hash_ok=True,
        )
        payload = {
            "protocol": PROTOCOL,
            "frozen_selection_sha256": sha256_file(args.selection_dir / "frozen_selection.json"),
            "freeze_receipt_sha256": sha256_file(args.selection_dir / "freeze_receipt.json"),
            "audit11_12_file_sha256": audit_file_hash,
            "audit11_12_tensor_sha256": audit_tensor_hash,
            "audit_data_access_started_at_unix": audit_data_access_started_at_unix,
            "audit": audit_rows,
            "chosen_label": chosen_label,
            "chosen_K": int(frozen["chosen_K"]),
            "p0_gate": gates,
            "full_evaluation_allowed": bool(gates["passed"]),
            "structure_receipts": structure_receipts,
            "counts": {
                **eval_counts,
                "singleton_forward_passes": len(audit_segments),
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
            "singleton_control": {
                **singleton_receipt,
                "segment_nll": singleton_segment_nll,
                "average_nll": sum(singleton_segment_nll) / len(singleton_segment_nll),
                "apply_receipts": singleton_apply,
                "restore_receipt": singleton_restore,
            },
            "timing_seconds": {"total_audit": time.perf_counter() - started},
        }
        target.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"chosen_label": chosen_label, "p0_gate": gates}, indent=2, sort_keys=True))
        return payload
    except Exception as exc:
        _write_failure(target, stage="audit", exc=exc)
        raise


def require_exactly_one_visible_gpu(device_count: Callable[[], int] | None = None) -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item for item in visible.split(",") if item.strip()]
    if len(devices) != 1:
        raise ValueError("PEX-AQCT requires exactly one visible GPU")
    if device_count is not None and int(device_count()) != 1:
        raise ValueError("PEX-AQCT requires exactly one CUDA device")
    return devices[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze = sub.add_parser("freeze", help="freeze PEX-AQCT selection after cal7/8 evaluation")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--v1-candidates", type=Path, required=True)
    freeze.add_argument("--v1-selection", type=Path, required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--calibration-inputs", type=Path, required=True)
    freeze.add_argument("--singleton-responses", type=Path, required=True)
    freeze.add_argument("--singleton-selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.add_argument("--max-cuda-memory-gib", type=float)
    freeze.set_defaults(func=command_freeze)
    audit = sub.add_parser("audit", help="validate freeze/input/source hashes before loading audit11/12")
    audit.add_argument("--anchor", required=True)
    audit.add_argument("--selection-dir", type=Path, required=True)
    audit.add_argument("--input-manifest", type=Path, required=True)
    audit.add_argument("--source-manifest", type=Path, required=True)
    audit.add_argument("--v1-candidates", type=Path, required=True)
    audit.add_argument("--v1-selection", type=Path, required=True)
    audit.add_argument("--singleton-responses", type=Path, required=True)
    audit.add_argument("--singleton-selection", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float)
    audit.set_defaults(func=command_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    start = time.time()
    args = build_parser().parse_args(argv)
    args.func(args)
    _ = time.time() - start


if __name__ == "__main__":
    main()
