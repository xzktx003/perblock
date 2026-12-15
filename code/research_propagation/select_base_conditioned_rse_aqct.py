"""BC-RSE AQCT freeze/audit orchestration.

This module is deliberately split into CPU-testable receipt/gate/binding logic
and thin runtime hooks for model-dependent score collection and NLL replay.  It
implements the orchestration contract in
``report/base_conditioned_rse_protocol_20260915-000333.md`` without reusing old
candidate score fields for BC-RSE scoring.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch
from safetensors.torch import load_file

from research_propagation.prepare_bcrse_segments import (
    PROTOCOL as INPUT_PROTOCOL,
    PROTOCOL_REPORT as INPUT_PROTOCOL_REPORT,
    SEQLEN,
    sha256_file,
    tensor_sha256,
    validate_bcrse_manifest,
)
from research_propagation.reached_state_exchange import PREFIX_RADII, reached_state_exchange_path
from research_propagation.root_lattice_code_transport import TransportCandidate
from research_propagation.select_activation_quotient_code_transport import (
    PackedTransport,
    apply_selection_actions,
    apply_transport_selection,
    audit_batches,
    audit_packed_replay_structure,
    load_audit_inputs,
    load_committed_singleton_bank,
    mean_nll_segments,
    restore_selection_actions,
    restore_transport_selection,
    validate_and_commit_singleton_baseline,
    _module_candidate_response_matrix,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_nll_code_atoms import causal_shift_mean_nll
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates


PROTOCOL = "base_conditioned_rse_aqct"
PROTOCOL_REPORT = "report/base_conditioned_rse_protocol_20260915-000333.md"
CONSTRUCTION_SEGMENTS = (20, 21)
CALIBRATION_SEGMENTS = (22, 23)
AUDIT_SEGMENTS = (24, 25)
PREFIX_K = tuple(int(k) for k in PREFIX_RADII)
DEFAULT_BUDGET_TRANSPORTS = 128
DEFAULT_CODE_BUDGET = 256
MAX_CUDA_MEMORY_GIB = 70.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())


def source_hashes() -> dict[str, str | None]:
    base = Path(__file__).with_name
    optional_preparer = base("prepare_bcrse_segments.py")
    return {
        "orchestrator_source_sha256": sha256_file(Path(__file__)),
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
        "rse_core_source_sha256": sha256_file(base("reached_state_exchange.py")),
        "aqct_executor_source_sha256": sha256_file(base("select_activation_quotient_code_transport.py")),
        "root_lattice_source_sha256": sha256_file(base("root_lattice_code_transport.py")),
        "checkpoint_loader_source_sha256": sha256_file(base("select_counterfactual_blocks.py")),
        "input_preparer_source_sha256": sha256_file(optional_preparer) if optional_preparer.is_file() else None,
    }


def validate_bcrse_input_manifest(path: Path, *, anchor: str | None = None, verify_non_audit_files: bool = False) -> dict[str, Any]:
    manifest = validate_bcrse_manifest(path, anchor=anchor, verify_files=False)
    if manifest.get("protocol") != INPUT_PROTOCOL:
        raise ValueError("BC-RSE input manifest protocol mismatch")
    if manifest.get("protocol_report") != INPUT_PROTOCOL_REPORT:
        raise ValueError("BC-RSE input manifest protocol report mismatch")
    if manifest.get("dataset") != "wikitext/wikitext-2-raw-v1 test" or int(manifest.get("seqlen", -1)) != 2048:
        raise ValueError("BC-RSE input manifest dataset/seqlen mismatch")
    if manifest.get("physical_separation") is not True:
        raise ValueError("BC-RSE input manifest must assert physical separation")
    if anchor is not None and manifest.get("anchor_tokenizer") != anchor:
        raise ValueError("BC-RSE input manifest anchor/tokenizer mismatch")
    expected = {
        "construction": (list(CONSTRUCTION_SEGMENTS), [2, 2048]),
        "calibration": (list(CALIBRATION_SEGMENTS), [2, 2048]),
        "audit": (list(AUDIT_SEGMENTS), [2, 2048]),
    }
    for name, (segments, shape) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"BC-RSE input manifest missing {name}")
        if section.get("logical_segments") != segments or section.get("shape") != shape:
            raise ValueError(f"BC-RSE input manifest invalid {name} split")
        if not _is_sha256(section.get("file_sha256")) or not _is_sha256(section.get("input_ids_tensor_sha256")):
            raise ValueError(f"BC-RSE input manifest invalid {name} hashes")
        if verify_non_audit_files and name != "audit":
            split_path = Path(str(section.get("path", "")))
            if not split_path.is_file() or sha256_file(split_path) != section["file_sha256"]:
                raise ValueError(f"BC-RSE input manifest {name} file hash mismatch")
    return manifest


def validate_supplied_split(manifest: Mapping[str, Any], split: str, path: Path, *, verify_file_hash: bool) -> None:
    section = manifest[split]
    if Path(str(section.get("path", ""))).resolve() != path.resolve():
        raise ValueError(f"supplied {split} path differs from input manifest")
    if verify_file_hash and sha256_file(path) != section["file_sha256"]:
        raise ValueError(f"supplied {split} file hash mismatch")


def geometry_fingerprint(candidate: PackedTransport | TransportCandidate) -> dict[str, Any]:
    if isinstance(candidate, PackedTransport):
        root = candidate.to_root_candidate()
    else:
        root = candidate
    return {
        "coord_a": list(root.coord_a),
        "coord_b": list(root.coord_b),
        "direction_a": root.direction_a,
        "direction_b": root.direction_b,
        "conflict_keys": sorted(root.conflict_keys),
    }


def root_candidates(candidates: Sequence[PackedTransport]) -> list[TransportCandidate]:
    return [candidate.to_root_candidate() for candidate in candidates]


def candidate_geometry_by_id(candidates: Sequence[PackedTransport]) -> dict[str, dict[str, Any]]:
    result = {candidate.id: geometry_fingerprint(candidate) for candidate in candidates}
    if len(result) != len(candidates):
        raise ValueError("duplicate candidate ids")
    return result


def validate_candidate_bank_union(base_candidates: Sequence[PackedTransport], prior_candidates: Sequence[PackedTransport]) -> dict[str, Any]:
    base = candidate_geometry_by_id(base_candidates)
    prior = candidate_geometry_by_id(prior_candidates)
    mismatches = [candidate_id for candidate_id in sorted(set(base) & set(prior)) if base[candidate_id] != prior[candidate_id]]
    if mismatches:
        raise ValueError(f"candidate geometry mismatch for shared ids: {mismatches[:3]}")
    return {
        "candidate_count": len(base),
        "prior_candidate_count": len(prior),
        "shared_candidate_count": len(set(base) & set(prior)),
        "geometry_mismatches": 0,
    }


def transport_ids_from_selection(selection: Mapping[str, Any]) -> list[str]:
    ids = selection.get("transport_ids")
    if ids is None:
        ids = selection.get("selected_ids")
    if ids is None:
        ids = selection.get("global_transport_ids")
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
        raise ValueError("selection lacks transport ids")
    return [str(item) for item in ids]


def expected_base_label(anchor: str) -> str | None:
    text = anchor.lower().replace("-", "_")
    if "4b" in text:
        return "pex_k0"
    if "8b" in text:
        return "pex_k8"
    return None


def load_inherited_base_selection(base_selection: Path, *, anchor: str) -> dict[str, Any]:
    frozen_path = base_selection / "frozen_selection.json"
    receipt_path = base_selection / "freeze_receipt.json"
    if not frozen_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("base selection must contain frozen_selection.json and freeze_receipt.json")
    frozen = read_json(frozen_path)
    receipt = read_json(receipt_path)
    frozen_hash = sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("base selection receipt hash mismatch")
    label = str(frozen.get("chosen_label") or frozen.get("chosen_k_label") or frozen.get("primary_selection") or "")
    if not label and isinstance(frozen.get("calibration_best"), Mapping):
        label = str(frozen["calibration_best"].get("label", ""))
    required = expected_base_label(anchor)
    if required is not None and label != required:
        raise ValueError(f"protocol fixes inherited base {required}, found {label!r}")
    selections = frozen.get("selections", {})
    if label not in selections:
        raise ValueError("base frozen selection lacks chosen label")
    ids = transport_ids_from_selection(selections[label])
    if len(ids) != DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError("inherited base must contain 128 transports")
    return {
        "label": label,
        "transport_ids": ids,
        "frozen": frozen,
        "frozen_sha256": frozen_hash,
        "receipt_sha256": sha256_file(receipt_path),
    }


def validate_base_candidate_binding(inherited: Mapping[str, Any], base_candidates: Path) -> None:
    frozen = inherited["frozen"]
    expected = (
        frozen.get("v1_binding", {}).get("v1_candidates_sha256")
        or frozen.get("v1_candidates_sha256")
        or frozen.get("candidates_sha256")
        or frozen.get("base_candidates_sha256")
    )
    if not expected:
        raise ValueError("base PEX frozen selection lacks candidate-bank SHA binding")
    if sha256_file(base_candidates) != expected:
        raise ValueError("base PEX candidate-bank SHA binding mismatch")


def parse_summary_costs(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    timing = payload.get("timing_seconds", payload.get("timing", {}))
    counts = payload.get("counts", {})
    total = (
        timing.get("total_to_freeze")
        or timing.get("total_freeze")
        or timing.get("total")
        or payload.get("total_to_freeze")
        or payload.get("total_to_freeze_seconds")
    )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "timing_seconds": timing if isinstance(timing, Mapping) else {},
        "counts": counts if isinstance(counts, Mapping) else {},
        "total_to_freeze": float(total) if total is not None else None,
    }


def _finite_nonnegative(value: Any, *, name: str) -> float:
    if not isinstance(value, int | float) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def parse_aqct_summary_costs(path: Path, *, inherited: Mapping[str, Any], base_candidates: Path) -> dict[str, Any]:
    payload = read_json(path)
    if payload.get("protocol") != "activation_quotient_code_transport":
        raise ValueError("AQCT summary protocol mismatch")
    if payload.get("anchor") != inherited["frozen"].get("anchor"):
        raise ValueError("AQCT summary anchor mismatch")
    expected_frozen = inherited["frozen"].get("v1_binding", {}).get("v1_frozen_selection_sha256")
    if not expected_frozen or payload.get("frozen_selection_sha256") != expected_frozen:
        raise ValueError("AQCT summary frozen selection binding mismatch")
    if payload.get("candidates_sha256") != sha256_file(base_candidates):
        raise ValueError("AQCT summary candidate bank binding mismatch")
    timing = payload.get("timing_seconds", {})
    counts = payload.get("counts", {})
    total = timing.get("total_to_freeze") if isinstance(timing, Mapping) else None
    return {
        "schema": "aqct",
        "path": str(path),
        "sha256": sha256_file(path),
        "timing_seconds": timing if isinstance(timing, Mapping) else {},
        "counts": counts if isinstance(counts, Mapping) else {},
        "total_to_freeze_seconds": _finite_nonnegative(total, name="AQCT total_to_freeze"),
    }


def parse_pex_summary_costs(path: Path, *, base_selection: Path, inherited: Mapping[str, Any]) -> dict[str, Any]:
    expected = (base_selection / "summary.json").resolve()
    if path.resolve() != expected:
        raise ValueError("PEX summary path must be base_selection/summary.json")
    payload = read_json(path)
    if payload.get("protocol") != "pareto_certified_exchange_aqct":
        raise ValueError("PEX summary protocol mismatch")
    if payload.get("chosen_label") != inherited["label"]:
        raise ValueError("PEX summary chosen_label mismatch")
    return {
        "schema": "pex",
        "path": str(path),
        "sha256": sha256_file(path),
        "calibration_seconds": _finite_nonnegative(payload.get("calibration_seconds"), name="PEX calibration_seconds"),
        "cpu_selection_seconds": _finite_nonnegative(payload.get("cpu_selection_seconds"), name="PEX cpu_selection_seconds"),
        "total_to_freeze_seconds": _finite_nonnegative(payload.get("total_to_freeze_seconds"), name="PEX total_to_freeze_seconds"),
        "forward_passes": int(_finite_nonnegative(payload.get("forward_passes"), name="PEX forward_passes")),
        "peak_memory_gib": _finite_nonnegative(payload.get("peak_memory_gib"), name="PEX peak_memory_gib"),
    }


def historical_total_to_freeze(aqct: Mapping[str, Any], pex: Mapping[str, Any]) -> float | None:
    aqct_total = aqct.get("total_to_freeze_seconds")
    pex_total = pex.get("total_to_freeze_seconds")
    if aqct_total is None or pex_total is None:
        return None
    return float(aqct_total) + float(pex_total)


def load_prior_rse_control(prior_rse_selection: Path) -> dict[str, Any]:
    frozen_path = prior_rse_selection / "frozen_selection.json"
    receipt_path = prior_rse_selection / "freeze_receipt.json"
    if not frozen_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("prior RSE selection must contain frozen_selection.json and freeze_receipt.json")
    frozen = read_json(frozen_path)
    receipt = read_json(receipt_path)
    if receipt.get("frozen_selection_sha256") != sha256_file(frozen_path):
        raise ValueError("prior RSE receipt hash mismatch")
    selections = frozen.get("selections", frozen.get("prefix_selections", {}))
    label = "rse_k16" if "rse_k16" in selections else "16"
    if label not in selections:
        raise ValueError("prior RSE frozen selection lacks K16 control")
    ids = transport_ids_from_selection(selections[label])
    if len(ids) != DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError("prior RSE K16 must contain 128 transports")
    candidates_path = prior_rse_selection / "candidates.json"
    expected_candidates_sha = frozen.get("fresh_candidates_file_sha256")
    if not candidates_path.is_file():
        raise FileNotFoundError("prior RSE candidates.json is required")
    if not _is_sha256(expected_candidates_sha):
        raise ValueError("prior RSE frozen lacks valid fresh_candidates_file_sha256")
    if expected_candidates_sha != sha256_file(candidates_path):
        raise ValueError("prior RSE fresh candidate artifact hash mismatch")
    return {
        "label": label,
        "transport_ids": ids,
        "frozen": frozen,
        "frozen_sha256": sha256_file(frozen_path),
        "receipt_sha256": sha256_file(receipt_path),
    }


def load_prior_rse_candidates(prior_rse_selection: Path) -> list[PackedTransport]:
    candidates_path = prior_rse_selection / "candidates.json"
    if not candidates_path.is_file():
        raise FileNotFoundError("prior RSE candidates.json is required")
    payload = read_json(candidates_path)
    rows = payload.get("fresh_candidates", payload.get("candidates"))
    if not isinstance(rows, list):
        raise ValueError("prior RSE candidates artifact missing candidates")
    return [PackedTransport.from_dict(row) for row in rows]


def merge_candidate_banks(
    base_candidates: Sequence[PackedTransport],
    prior_candidates: Sequence[PackedTransport],
) -> dict[str, PackedTransport]:
    merged = {candidate.id: candidate for candidate in base_candidates}
    if len(merged) != len(base_candidates):
        raise ValueError("duplicate base candidate ids")
    base_geometry = candidate_geometry_by_id(base_candidates)
    for candidate in prior_candidates:
        if candidate.id in merged:
            if base_geometry[candidate.id] != geometry_fingerprint(candidate):
                raise ValueError(f"candidate geometry mismatch for shared id {candidate.id}")
        else:
            merged[candidate.id] = candidate
    return merged


def build_bc_stale_paths(
    candidates: Sequence[PackedTransport],
    *,
    base_ids: Sequence[str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    reached_scores_by_id: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    roots = root_candidates(candidates)
    bc_path = reached_state_exchange_path(
        roots,
        base_ids=base_ids,
        reached_scores_by_id=reached_scores_by_id,
        anchor_scores_by_id=anchor_scores_by_id,
    )
    stale_path = reached_state_exchange_path(
        roots,
        base_ids=base_ids,
        reached_scores_by_id=anchor_scores_by_id,
        anchor_scores_by_id=anchor_scores_by_id,
    )
    selections: dict[str, dict[str, Any]] = {"base_k0": {"transport_ids": list(base_ids), "rule": "inherited frozen base"}}
    for k in PREFIX_K:
        selections[f"bc_rse_k{k}"] = {
            "transport_ids": list(bc_path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_k": k,
            "applied_exchanges": int(bc_path["prefix_selections"][str(k)]["applied_exchanges"]),
        }
        selections[f"stale_bc_k{k}"] = {
            "transport_ids": list(stale_path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_k": k,
            "applied_exchanges": int(stale_path["prefix_selections"][str(k)]["applied_exchanges"]),
        }
    return {"bc_path": bc_path, "stale_path": stale_path, "selections": selections}


def average(values: Sequence[float]) -> float:
    return float(sum(float(value) for value in values) / len(values))


def choose_best_k(calibration: Mapping[str, Mapping[str, Any]], prefix: str) -> dict[str, Any]:
    rows = []
    for k in PREFIX_K:
        label = f"{prefix}_k{k}"
        if label not in calibration:
            raise ValueError(f"missing calibration row {label}")
        rows.append((average(calibration[label]["segment_nll"]), k, label))
    avg, k, label = min(rows, key=lambda item: (item[0], item[1]))
    return {"label": label, "k": k, "average_nll": avg}


def calibration_gate(
    *,
    chosen_bc: Mapping[str, Any],
    chosen_stale: Mapping[str, Any],
    calibration: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[str, Any]],
    structure_hash_replay_pass: bool = True,
) -> dict[str, Any]:
    bc = calibration[str(chosen_bc["label"])]
    stale = calibration[str(chosen_stale["label"])]
    base = calibration["base_k0"]
    anchor = calibration["anchor"]
    prior = calibration["prior_rse_k16"]
    singleton = calibration["singleton"]
    bc_avg = average(bc["segment_nll"])
    base_avg = average(base["segment_nll"])
    stale_avg = average(stale["segment_nll"])
    anchor_avg = average(anchor["segment_nll"])
    oracle = min(average(prior["segment_nll"]), average(singleton["segment_nll"]))
    bc_ids = set(selections[str(chosen_bc["label"])]["transport_ids"])
    base_ids = set(selections["base_k0"]["transport_ids"])
    checks = {
        "bc_k_positive": int(chosen_bc["k"]) > 0,
        "bc_differs_from_base": bc_ids != base_ids,
        "bc_beats_inherited_base": bc_avg < base_avg,
        "bc_beats_calibrated_stale": bc_avg < stale_avg,
        "bc_each_segment_within_1p001_base": all(float(v) <= float(b) * 1.001 for v, b in zip(bc["segment_nll"], base["segment_nll"])),
        "bc_beats_anchor": bc_avg < anchor_avg,
        "bc_within_1p001_prior_or_singleton_oracle": bc_avg <= oracle * 1.001,
        "structure_and_hashes_pass": bool(structure_hash_replay_pass),
    }
    return {"checks": checks, "passed": all(checks.values()), "bc_average_nll": bc_avg, "base_average_nll": base_avg, "stale_average_nll": stale_avg}


def audit_gate(
    *,
    chosen_bc_label: str,
    chosen_stale_label: str,
    audit_rows: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[str, Any]],
    structure_hash_replay_pass: bool = True,
) -> dict[str, Any]:
    bc = audit_rows[chosen_bc_label]
    stale = audit_rows[chosen_stale_label]
    base = audit_rows["base_k0"]
    anchor = audit_rows["anchor"]
    prior = audit_rows["prior_rse_k16"]
    singleton = audit_rows["singleton"]
    bc_avg = average(bc["segment_nll"])
    base_avg = average(base["segment_nll"])
    stale_avg = average(stale["segment_nll"])
    oracle = min(average(prior["segment_nll"]), average(singleton["segment_nll"]))
    k_value = int(chosen_bc_label.rsplit("k", 1)[1])
    checks = {
        "bc_beats_inherited_base": bc_avg < base_avg,
        "bc_beats_frozen_stale": bc_avg < stale_avg,
        "bc_each_segment_within_1p001_base": all(float(v) <= float(b) * 1.001 for v, b in zip(bc["segment_nll"], base["segment_nll"])),
        "bc_beats_anchor": bc_avg < average(anchor["segment_nll"]),
        "bc_within_1p001_prior_or_singleton_oracle": bc_avg <= oracle * 1.001,
        "bc_k_positive": k_value > 0,
        "bc_differs_from_base": set(selections[chosen_bc_label]["transport_ids"]) != set(selections["base_k0"]["transport_ids"]),
        "structure_hash_replay_pass": bool(structure_hash_replay_pass),
    }
    return {"checks": checks, "passed": all(checks.values()), "bc_average_nll": bc_avg}


def dedup_physical_forwards(labels: Sequence[str], selections: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    seen: dict[str, list[str]] = {}
    for label in labels:
        ids = selections.get(label, {}).get("transport_ids", [label])
        key = hashlib.sha256(json.dumps(list(ids), sort_keys=True).encode()).hexdigest()
        seen.setdefault(key, []).append(label)
    segments_per_eval = 2
    return {
        "logical_selection_evals": len(labels),
        "physical_selection_evals": len(seen),
        "segments_per_eval": segments_per_eval,
        "logical_model_forwards": len(labels) * segments_per_eval,
        "physical_model_forwards": len(seen) * segments_per_eval,
        "deduplicated_groups": list(seen.values()),
    }


def validate_transport_budget(selections: Mapping[str, Mapping[str, Any]], labels: Sequence[str]) -> dict[str, int]:
    counts = {}
    for label in labels:
        ids = list(selections[label]["transport_ids"])
        if len(ids) != DEFAULT_BUDGET_TRANSPORTS or len(set(ids)) != DEFAULT_BUDGET_TRANSPORTS:
            raise ValueError(f"{label} must have 128 unique transports")
        counts[label] = 2 * len(ids)
    return counts


def validate_replay_structure(
    *,
    model: torch.nn.Module,
    selections: Mapping[str, Mapping[str, Any]],
    labels: Sequence[str],
    candidates_by_id: Mapping[str, PackedTransport],
) -> tuple[bool, dict[str, Any]]:
    modules = runtime_modules(model)
    receipts: dict[str, Any] = {}
    try:
        for label in labels:
            if label in ("anchor", "singleton"):
                continue
            transports = [candidates_by_id[item] for item in selections[label]["transport_ids"]]
            receipt = audit_packed_replay_structure(modules, transports)
            if receipt["integer_codes"] != DEFAULT_CODE_BUDGET:
                raise ValueError(f"{label} replay edits wrong integer-code count")
            receipts[label] = {"transports": receipt["transports"], "integer_codes": receipt["integer_codes"]}
        return True, receipts
    except Exception as exc:
        return False, {"error": repr(exc)}


def load_two_segment_inputs(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    ids = tensors["input_ids"] if "input_ids" in tensors else next(iter(tensors.values()))
    ids = ids.long().cpu().contiguous()
    if tuple(ids.shape) != (2, SEQLEN):
        raise ValueError(f"BC-RSE split must have exact shape [2, {SEQLEN}]")
    return ids


def runtime_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}


def module_infeatures(modules: Mapping[str, torch.nn.Module]) -> dict[str, int]:
    return {name: int(module.infeatures) for name, module in modules.items()}


def collect_one_fold_signed_scores(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates: Sequence[PackedTransport],
    input_ids: torch.Tensor,
    device: torch.device,
) -> tuple[float, dict[str, float], int, int]:
    candidate_list = list(candidates)
    by_module: dict[str, list[tuple[int, PackedTransport]]] = defaultdict(list)
    for index, candidate in enumerate(candidate_list):
        by_module[candidate.module].append((index, candidate))
    scores = torch.zeros(len(candidate_list), dtype=torch.float64)
    handles = []

    def hook_for(name: str):
        local = by_module.get(name, [])
        local_indices = torch.tensor([index for index, _candidate in local], dtype=torch.long)
        local_candidates = [candidate for _index, candidate in local]

        def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            if not local_candidates:
                return
            if not output.requires_grad:
                output.requires_grad_(True)
            responses = _module_candidate_response_matrix(inputs[0].detach(), local_candidates)
            rows = torch.tensor([candidate.row for candidate in local_candidates], device=responses.device, dtype=torch.long)

            def backward(gradient: torch.Tensor):
                grad = gradient.reshape(-1, gradient.shape[-1]).float()
                n = min(responses.shape[0], grad.shape[0])
                gathered = grad[:n, rows]
                values = (responses[:n].to(gathered.device) * gathered).sum(dim=0).detach().cpu().double()
                scores[local_indices] += values
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name, module in modules.items():
            if name in by_module:
                handles.append(module.register_forward_hook(hook_for(name)))
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        loss = causal_shift_mean_nll(logits, ids)
        loss.backward()
        return float(loss.detach().cpu()), {candidate.id: float(scores[index]) for index, candidate in enumerate(candidate_list)}, 1, 1
    finally:
        for handle in handles:
            handle.remove()


def collect_signed_scores(
    state: str,
    *,
    candidates: Sequence[PackedTransport],
    construction_inputs: Path,
    model: torch.nn.Module,
    device: torch.device,
    base_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
    started = time.perf_counter()
    modules = runtime_modules(model)
    inputs = load_two_segment_inputs(construction_inputs)
    originals: dict[str, torch.Tensor] = {}
    apply_receipts: list[dict[str, Any]] = []
    restore_receipt: dict[str, Any] = {"qweight_tensors_restored": 0, "verified_equal": True}
    fw = bw = 0
    per_fold: list[dict[str, float]] = []
    nlls: list[float] = []
    try:
        if base_ids is not None:
            by_id = {candidate.id: candidate for candidate in candidates}
            originals, apply_receipts = apply_transport_selection(
                modules,
                [by_id[item] for item in base_ids],
                module_infeatures=module_infeatures(modules),
            )
        for batch in audit_batches(inputs):
            loss, scores, f, b = collect_one_fold_signed_scores(model, modules, candidates, batch, device)
            nlls.append(loss)
            per_fold.append(scores)
            fw += f
            bw += b
    finally:
        if originals:
            restore_receipt = restore_transport_selection(modules, originals)
    scores_by_id = {candidate.id: (float(per_fold[0][candidate.id]), float(per_fold[1][candidate.id])) for candidate in candidates}
    return {
        "state": state,
        "scores_by_id": scores_by_id,
        "nll": nlls,
        "forward_passes": fw,
        "backward_passes": bw,
        "timing_seconds": time.perf_counter() - started,
        "apply_receipts": apply_receipts,
        "restore_receipt": restore_receipt,
    }


def normalize_score_result(state: str, result: Mapping[str, Any]) -> dict[str, Any]:
    required = {"scores_by_id", "nll", "forward_passes", "backward_passes", "timing_seconds", "apply_receipts", "restore_receipt"}
    missing = sorted(required - set(result))
    if missing:
        raise ValueError(f"{state} signed-score result missing schema fields: {missing}")
    if not isinstance(result["scores_by_id"], Mapping):
        raise ValueError(f"{state} signed-score result scores_by_id must be a mapping")
    if not isinstance(result["nll"], Sequence) or isinstance(result["nll"], (str, bytes)):
        raise ValueError(f"{state} signed-score result nll must be a sequence")
    for key in ("forward_passes", "backward_passes"):
        if not isinstance(result[key], int) or int(result[key]) <= 0:
            raise ValueError(f"{state} signed-score result {key} must be positive integer")
    _finite_nonnegative(result["timing_seconds"], name=f"{state} signed-score timing_seconds")
    if not isinstance(result["apply_receipts"], Sequence) or isinstance(result["apply_receipts"], (str, bytes)):
        raise ValueError(f"{state} signed-score result apply_receipts must be a sequence")
    restore = result["restore_receipt"]
    if not isinstance(restore, Mapping) or restore.get("verified_equal") is not True:
        raise ValueError(f"{state} signed-score result restore_receipt must verify equal")
    if state == "base" and len(result["apply_receipts"]) == 0:
        raise ValueError("base signed-score result must include nonempty apply_receipts")
    return dict(result)


def evaluate_named_selections(
    split: str,
    *,
    labels: Sequence[str],
    selections: Mapping[str, Mapping[str, Any]],
    input_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    candidates_by_id: Mapping[str, PackedTransport],
    singleton_bank: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    del split
    modules = runtime_modules(model)
    infeatures = module_infeatures(modules)
    segments = audit_batches(load_two_segment_inputs(input_path))
    rows: dict[str, Any] = {}
    cache: dict[str, list[float]] = {}
    for label in labels:
        if label == "anchor":
            key = "anchor"
        elif label == "singleton":
            key = "singleton"
        else:
            ids = selections[label]["transport_ids"]
            key = json_sha256(list(ids))
        if key in cache:
            values = cache[key]
        elif label == "anchor":
            values = [float(mean_nll_segments(model, [segment], device)) for segment in segments]
            cache[key] = values
        elif label == "singleton":
            if singleton_bank is None:
                raise ValueError("singleton evaluation requires committed singleton bank")
            originals: dict[str, torch.Tensor] = {}
            try:
                originals, _apply_receipt = apply_selection_actions(modules, singleton_bank, expected_group_size=128)
                values = [float(mean_nll_segments(model, [segment], device)) for segment in segments]
            finally:
                restore_selection_actions(modules, originals)
            cache[key] = values
        else:
            transports = [candidates_by_id[item] for item in selections[label]["transport_ids"]]
            originals = {}
            try:
                originals, _apply_receipt = apply_transport_selection(modules, transports, module_infeatures=infeatures)
                values = [float(mean_nll_segments(model, [segment], device)) for segment in segments]
            finally:
                restore_transport_selection(modules, originals)
            cache[key] = values
        rows[label] = {"segment_nll": list(values), "average_nll": average(values)}
    return rows


def load_runtime_model(anchor: str, *, loader: str, device: torch.device, gptq_backend: str) -> Any:
    loaded = load_checkpoint(anchor, loader=loader, dtype=torch.bfloat16, device=device, gptq_backend=gptq_backend)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def require_single_cuda(max_cuda_memory_gib: float | None) -> torch.device:
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("BC-RSE requires exactly one visible CUDA device")
    device = torch.device("cuda:0")
    cap = MAX_CUDA_MEMORY_GIB if max_cuda_memory_gib is None else min(float(max_cuda_memory_gib), MAX_CUDA_MEMORY_GIB)
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = cap * 1024**3 / total
    if not 0.0 < fraction <= 1.0:
        raise ValueError("invalid CUDA memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    return device


def write_freeze_artifacts(
    *,
    output: Path,
    anchor: str,
    source_manifest: Path,
    input_manifest: Path,
    checked_input_manifest: Mapping[str, Any],
    construction_inputs: Path,
    calibration_inputs: Path,
    base_candidates: Path,
    base_selection: Path,
    base_aqct_summary: Path,
    base_pex_summary: Path,
    prior_rse_selection: Path,
    singleton_responses: Path,
    singleton_selection: Path,
    singleton_commitment: Mapping[str, Any],
    singleton_receipt: Mapping[str, Any],
    candidate_count: int,
    inherited_base: Mapping[str, Any],
    prior_rse: Mapping[str, Any],
    score_artifact: Mapping[str, Any],
    paths: Mapping[str, Any],
    calibration: Mapping[str, Mapping[str, Any]],
    chosen_bc: Mapping[str, Any],
    chosen_stale: Mapping[str, Any],
    gate: Mapping[str, Any],
    timing: Mapping[str, float],
    counts: Mapping[str, Any],
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "score_bank.json", score_artifact)
    selections = paths["selections"]
    labels = [*selections.keys(), "prior_rse_k16"]
    structure_counts = validate_transport_budget(
        {**selections, "prior_rse_k16": {"transport_ids": prior_rse["transport_ids"]}},
        [label for label in labels if label != "anchor" and label != "singleton"],
    )
    hashes = source_hashes()
    frozen = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": utc_now(),
        "anchor": anchor,
        **hashes,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": sha256_file(input_manifest),
        "construction_inputs": str(construction_inputs),
        "construction_inputs_sha256": sha256_file(construction_inputs),
        "calibration_inputs": str(calibration_inputs),
        "calibration_inputs_sha256": sha256_file(calibration_inputs),
        "expected_audit_inputs_sha256": checked_input_manifest["audit"]["file_sha256"],
        "expected_audit_input_ids_tensor_sha256": checked_input_manifest["audit"]["input_ids_tensor_sha256"],
        "base_candidates": str(base_candidates),
        "base_candidates_sha256": sha256_file(base_candidates),
        "base_selection": str(base_selection),
        "base_selection_frozen_sha256": inherited_base["frozen_sha256"],
        "base_selection_receipt_sha256": inherited_base["receipt_sha256"],
        "base_aqct_summary": str(base_aqct_summary),
        "base_aqct_summary_sha256": sha256_file(base_aqct_summary),
        "base_pex_summary": str(base_pex_summary),
        "base_pex_summary_sha256": sha256_file(base_pex_summary),
        "prior_rse_selection": str(prior_rse_selection),
        "prior_rse_frozen_sha256": prior_rse["frozen_sha256"],
        "prior_rse_receipt_sha256": prior_rse["receipt_sha256"],
        "prior_rse_candidates": str(prior_rse_selection / "candidates.json"),
        "prior_rse_candidates_sha256": sha256_file(prior_rse_selection / "candidates.json"),
        "singleton_responses": str(singleton_responses),
        "singleton_selection": str(singleton_selection),
        "singleton_baseline_commitment": dict(singleton_commitment),
        "singleton_receipt": dict(singleton_receipt),
        "candidate_count": candidate_count,
        "score_bank_sha256": sha256_file(output / "score_bank.json"),
        "inherited_base_label": inherited_base["label"],
        "selections": {**selections, "prior_rse_k16": {"transport_ids": prior_rse["transport_ids"]}},
        "bc_path": paths["bc_path"],
        "stale_path": paths["stale_path"],
        "calibration": calibration,
        "chosen_bc": dict(chosen_bc),
        "chosen_stale": dict(chosen_stale),
        "calibration_gate": dict(gate),
        "structure_code_counts": structure_counts,
        "timing_seconds": dict(timing),
        "counts": dict(counts),
        "audit_data_accessed_before_freeze": False,
        "checkpoint_exports": 0,
        "candidate_materializations": 0,
        "selection_frozen_at_unix": time.time(),
    }
    frozen_path = output / "frozen_selection.json"
    write_json(frozen_path, frozen)
    receipt = {
        "scope": "BC-RSE immutable freeze receipt; audit24/25 not accessed",
        "created_at": utc_now(),
        "frozen_selection_sha256": sha256_file(frozen_path),
        "score_bank_sha256": frozen["score_bank_sha256"],
        "expected_audit_inputs_sha256": frozen["expected_audit_inputs_sha256"],
        "audit_inputs_loaded": False,
        "calibration_gate_passed": bool(gate["passed"]),
    }
    write_json(output / "freeze_receipt.json", receipt)
    summary = {
        "chosen_bc": dict(chosen_bc),
        "chosen_stale": dict(chosen_stale),
        "calibration_gate": dict(gate),
        "frozen_selection_sha256": receipt["frozen_selection_sha256"],
        "score_bank_sha256": receipt["score_bank_sha256"],
        "cost": frozen["counts"],
    }
    write_json(output / "summary.json", summary)
    return frozen


def validate_frozen_artifact_hashes(frozen: Mapping[str, Any], *, selection_dir: Path, prefix: str = "") -> None:
    checks = [
        (Path(str(frozen["source_manifest"])), frozen["source_manifest_sha256"], "source manifest"),
        (Path(str(frozen["input_manifest"])), frozen["input_manifest_sha256"], "input manifest"),
        (Path(str(frozen["base_selection"])) / "frozen_selection.json", frozen["base_selection_frozen_sha256"], "base selection frozen"),
        (Path(str(frozen["base_selection"])) / "freeze_receipt.json", frozen["base_selection_receipt_sha256"], "base selection receipt"),
        (Path(str(frozen["prior_rse_selection"])) / "frozen_selection.json", frozen["prior_rse_frozen_sha256"], "prior RSE frozen"),
        (Path(str(frozen["prior_rse_selection"])) / "freeze_receipt.json", frozen["prior_rse_receipt_sha256"], "prior RSE receipt"),
        (Path(str(frozen["base_aqct_summary"])), frozen["base_aqct_summary_sha256"], "base AQCT summary"),
        (Path(str(frozen["base_pex_summary"])), frozen["base_pex_summary_sha256"], "base PEX summary"),
        (selection_dir / "score_bank.json", frozen["score_bank_sha256"], "score_bank_sha256"),
    ]
    checks.append((Path(str(frozen["prior_rse_candidates"])), frozen["prior_rse_candidates_sha256"], "prior RSE candidates"))
    if frozen.get("base_candidates") is not None:
        checks.append((Path(str(frozen["base_candidates"])), frozen["base_candidates_sha256"], "base candidates"))
    for artifact_path, artifact_hash, label in checks:
        if not artifact_path.is_file() or sha256_file(artifact_path) != artifact_hash:
            raise ValueError(f"{prefix}{label} hash changed")


def validate_frozen_historical_bindings(frozen: Mapping[str, Any], *, prefix: str = "") -> None:
    label = f"{prefix} " if prefix and not str(prefix).endswith(" ") else str(prefix)
    try:
        base_selection = Path(str(frozen["base_selection"]))
        base_candidates = Path(str(frozen["base_candidates"]))
        inherited = load_inherited_base_selection(base_selection, anchor=str(frozen["anchor"]))
        validate_base_candidate_binding(inherited, base_candidates)
        parse_aqct_summary_costs(Path(str(frozen["base_aqct_summary"])), inherited=inherited, base_candidates=base_candidates)
        parse_pex_summary_costs(Path(str(frozen["base_pex_summary"])), base_selection=base_selection, inherited=inherited)
        load_prior_rse_control(Path(str(frozen["prior_rse_selection"])))
    except Exception as exc:
        raise type(exc)(f"{label}historical binding validation failed: {exc}") from exc


def validate_frozen_nonaudit_inputs(frozen: Mapping[str, Any], checked: Mapping[str, Any]) -> None:
    for split, path_key, hash_key in (
        ("construction", "construction_inputs", "construction_inputs_sha256"),
        ("calibration", "calibration_inputs", "calibration_inputs_sha256"),
    ):
        path = Path(str(frozen[path_key]))
        if Path(str(checked[split]["path"])).resolve() != path.resolve():
            raise ValueError(f"frozen {split} path differs from input manifest")
        if sha256_file(path) != frozen[hash_key] or frozen[hash_key] != checked[split]["file_sha256"]:
            raise ValueError(f"frozen {split} file hash changed")
        tensor = load_two_segment_inputs(path)
        if tensor_sha256(tensor) != checked[split]["input_ids_tensor_sha256"]:
            raise ValueError(f"frozen {split} tensor hash changed")


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    preflight_started = time.perf_counter()
    checked = validate_bcrse_input_manifest(args.input_manifest, anchor=args.anchor)
    validate_supplied_split(checked, "construction", args.construction_inputs, verify_file_hash=True)
    validate_supplied_split(checked, "calibration", args.calibration_inputs, verify_file_hash=True)
    inherited = load_inherited_base_selection(args.base_selection, anchor=args.anchor)
    validate_base_candidate_binding(inherited, args.base_candidates)
    prior = load_prior_rse_control(args.prior_rse_selection)
    aqct_costs = parse_aqct_summary_costs(args.base_aqct_summary, inherited=inherited, base_candidates=args.base_candidates)
    pex_costs = parse_pex_summary_costs(args.base_pex_summary, base_selection=args.base_selection, inherited=inherited)
    preflight_seconds = time.perf_counter() - preflight_started
    candidates = load_v1_candidates(args.base_candidates)
    prior_candidates = load_prior_rse_candidates(args.prior_rse_selection)
    union_receipt = validate_candidate_bank_union(candidates, prior_candidates)
    candidates_by_id = merge_candidate_banks(candidates, prior_candidates)
    singleton_started = time.perf_counter()
    singleton_commitment = validate_and_commit_singleton_baseline(
        responses_dir=args.singleton_responses,
        selection_dir=args.singleton_selection,
        source_manifest=args.source_manifest,
    )
    singleton_preflight_seconds = time.perf_counter() - singleton_started
    device = require_single_cuda(args.max_cuda_memory_gib)
    model_started = time.perf_counter()
    _model = load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    model_load_seconds = time.perf_counter() - model_started
    anchor_result = normalize_score_result("anchor", collect_signed_scores("anchor", candidates=candidates, construction_inputs=args.construction_inputs, model=_model, device=device))
    base_result = normalize_score_result("base", collect_signed_scores(
        "base",
        candidates=candidates,
        construction_inputs=args.construction_inputs,
        model=_model,
        device=device,
        base_ids=inherited["transport_ids"],
    ))
    anchor_scores = anchor_result["scores_by_id"]
    reached_scores = base_result["scores_by_id"]
    base_restore_verified = bool(base_result.get("restore_receipt", {}).get("verified_equal"))
    if not base_restore_verified:
        raise RuntimeError("inherited base restore did not verify equal")
    paths = build_bc_stale_paths(
        candidates,
        base_ids=inherited["transport_ids"],
        anchor_scores_by_id=anchor_scores,
        reached_scores_by_id=reached_scores,
    )
    all_eval_labels = [
        "anchor",
        "base_k0",
        *(f"bc_rse_k{k}" for k in PREFIX_K),
        *(f"stale_bc_k{k}" for k in PREFIX_K),
        "prior_rse_k16",
        "singleton",
    ]
    singleton_load_started = time.perf_counter()
    singleton_bank, singleton_receipt = load_committed_singleton_bank(
        {"singleton_baseline_commitment": singleton_commitment},
        source_manifest=args.source_manifest,
    )
    singleton_load_seconds = time.perf_counter() - singleton_load_started
    eval_selections = {**paths["selections"], "prior_rse_k16": {"transport_ids": prior["transport_ids"]}}
    structure_started = time.perf_counter()
    structure_ok, structure_receipts = validate_replay_structure(
        model=_model,
        selections=eval_selections,
        labels=[label for label in all_eval_labels if label != "anchor" and label != "singleton"],
        candidates_by_id=candidates_by_id,
    )
    structure_seconds = time.perf_counter() - structure_started
    calibration_started = time.perf_counter()
    calibration = evaluate_named_selections(
        "calibration",
        labels=all_eval_labels,
        selections=eval_selections,
        input_path=args.calibration_inputs,
        model=_model,
        device=device,
        candidates_by_id=candidates_by_id,
        singleton_bank=singleton_bank,
    )
    calibration_seconds = time.perf_counter() - calibration_started
    chosen_bc = choose_best_k(calibration, "bc_rse")
    chosen_stale = choose_best_k(calibration, "stale_bc")
    gate = calibration_gate(
        chosen_bc=chosen_bc,
        chosen_stale=chosen_stale,
        calibration=calibration,
        selections=paths["selections"],
        structure_hash_replay_pass=structure_ok,
    )
    counts = {
        "anchor_signed_score_forward_passes": anchor_result["forward_passes"],
        "anchor_signed_score_backward_passes": anchor_result["backward_passes"],
        "base_signed_score_forward_passes": base_result["forward_passes"],
        "base_signed_score_backward_passes": base_result["backward_passes"],
        "bc_incremental_forward_passes": base_result["forward_passes"],
        "bc_incremental_backward_passes": base_result["backward_passes"],
        "stale_diagnostic_forward_passes": anchor_result["forward_passes"],
        "stale_diagnostic_backward_passes": anchor_result["backward_passes"],
        "base_aqct_historical_cost": aqct_costs,
        "base_pex_historical_cost": pex_costs,
        "historical_total_to_freeze_seconds": historical_total_to_freeze(aqct_costs, pex_costs),
        "calibration_selection_evals": dedup_physical_forwards(all_eval_labels, eval_selections),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "checkpoint_exports": 0,
        "candidate_materializations": 0,
        "candidate_union": union_receipt,
        "structure_replay": structure_receipts,
    }
    timing = {
        "preflight": preflight_seconds,
        "singleton_preflight": singleton_preflight_seconds,
        "model_load": model_load_seconds,
        "anchor_score": anchor_result["timing_seconds"],
        "base_score": base_result["timing_seconds"],
        "singleton_load": singleton_load_seconds,
        "structure": structure_seconds,
        "calibration": calibration_seconds,
        "cpu_path": time.perf_counter() - started - model_load_seconds - anchor_result["timing_seconds"] - base_result["timing_seconds"] - calibration_seconds,
        "total_freeze": time.perf_counter() - started,
    }
    score_artifact = {
        "anchor_scores_by_id": {key: list(value) for key, value in anchor_scores.items()},
        "reached_scores_by_id": {key: list(value) for key, value in reached_scores.items()},
        "anchor_nll": list(anchor_result.get("nll", [])),
        "base_nll": list(base_result.get("nll", [])),
        "anchor_counts": {"forward_passes": anchor_result["forward_passes"], "backward_passes": anchor_result["backward_passes"]},
        "base_counts": {"forward_passes": base_result["forward_passes"], "backward_passes": base_result["backward_passes"]},
        "base_apply_receipts": list(base_result.get("apply_receipts", [])),
        "base_restore_receipt": dict(base_result.get("restore_receipt", {})),
        "old_candidate_scores_ignored": True,
        "base_apply_restore_verified": base_restore_verified,
    }
    frozen = write_freeze_artifacts(
        output=args.output,
        anchor=args.anchor,
        source_manifest=args.source_manifest,
        input_manifest=args.input_manifest,
        checked_input_manifest=checked,
        construction_inputs=args.construction_inputs,
        calibration_inputs=args.calibration_inputs,
        base_candidates=args.base_candidates,
        base_selection=args.base_selection,
        base_aqct_summary=args.base_aqct_summary,
        base_pex_summary=args.base_pex_summary,
        prior_rse_selection=args.prior_rse_selection,
        singleton_responses=args.singleton_responses,
        singleton_selection=args.singleton_selection,
        singleton_commitment=singleton_commitment,
        singleton_receipt=singleton_receipt,
        candidate_count=len(candidates),
        inherited_base=inherited,
        prior_rse=prior,
        score_artifact=score_artifact,
        paths=paths,
        calibration=calibration,
        chosen_bc=chosen_bc,
        chosen_stale=chosen_stale,
        gate=gate,
        timing=timing,
        counts=counts,
    )
    print(json.dumps({"frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"), "gate": gate}, indent=2, sort_keys=True))
    return frozen


def preflight_audit(
    *,
    anchor: str,
    selection_dir: Path,
    peer_selection_dir: Path,
    input_manifest: Path,
    audit_inputs: Path,
    source_manifest: Path,
    base_candidates: Path,
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, torch.Tensor], dict[str, Any]]:
    audit_path = output / "audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    frozen_path = selection_dir / "frozen_selection.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    frozen = read_json(frozen_path)
    receipt = read_json(receipt_path)
    frozen_hash = sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("freeze receipt hash mismatch")
    if receipt.get("audit_inputs_loaded") is not False:
        raise ValueError("freeze receipt does not prove audit isolation")
    if not frozen.get("calibration_gate", {}).get("passed"):
        raise ValueError("local calibration gate failed")
    if frozen.get("anchor") != anchor:
        raise ValueError("audit anchor differs from frozen selection")
    peer = read_json(peer_selection_dir / "frozen_selection.json")
    peer_receipt = read_json(peer_selection_dir / "freeze_receipt.json")
    if peer_receipt.get("frozen_selection_sha256") != sha256_file(peer_selection_dir / "frozen_selection.json"):
        raise ValueError("peer freeze receipt hash mismatch")
    if not peer.get("calibration_gate", {}).get("passed"):
        raise ValueError("peer calibration gate failed")
    if peer.get("anchor") == frozen.get("anchor"):
        raise ValueError("peer selection must be a different anchor/model")
    current_hashes = source_hashes()
    for key, value in current_hashes.items():
        if frozen.get(key) != value:
            raise ValueError(f"{key} changed")
        if peer.get(key) != value:
            raise ValueError(f"peer {key} changed")
    if frozen.get("source_manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("source manifest hash changed")
    if frozen.get("input_manifest_sha256") != sha256_file(input_manifest):
        raise ValueError("input manifest hash changed")
    if frozen.get("base_candidates_sha256") != sha256_file(base_candidates):
        raise ValueError("base candidates hash changed")
    validate_frozen_artifact_hashes(frozen, selection_dir=selection_dir)
    validate_frozen_artifact_hashes(peer, selection_dir=peer_selection_dir, prefix="peer ")
    validate_frozen_historical_bindings(frozen)
    validate_frozen_historical_bindings(peer, prefix="peer")
    checked = validate_bcrse_input_manifest(input_manifest, anchor=str(frozen["anchor"]), verify_non_audit_files=True)
    validate_frozen_nonaudit_inputs(frozen, checked)
    if checked["audit"]["file_sha256"] != frozen["expected_audit_inputs_sha256"]:
        raise ValueError("input manifest audit commitment changed")
    if Path(str(checked["audit"]["path"])).resolve() != audit_inputs.resolve():
        raise ValueError("supplied audit path differs from input manifest")
    singleton_bank, singleton_receipt = load_committed_singleton_bank(frozen, source_manifest=source_manifest)
    peer_source = Path(str(peer.get("source_manifest", "")))
    if not peer_source.is_file() or sha256_file(peer_source) != peer.get("source_manifest_sha256"):
        raise ValueError("peer source manifest hash changed")
    peer_input = Path(str(peer.get("input_manifest", "")))
    if not peer_input.is_file() or sha256_file(peer_input) != peer.get("input_manifest_sha256"):
        raise ValueError("peer input manifest hash changed")
    peer_checked = validate_bcrse_input_manifest(peer_input, anchor=str(peer["anchor"]), verify_non_audit_files=True)
    validate_frozen_nonaudit_inputs(peer, peer_checked)
    load_committed_singleton_bank(peer, source_manifest=peer_source)
    output.mkdir(parents=True, exist_ok=True)
    return frozen, peer, frozen_hash, singleton_bank, singleton_receipt


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    target = args.output if args.output is not None else args.selection_dir
    started = time.perf_counter()
    preflight_started = time.perf_counter()
    frozen, _peer, frozen_hash, singleton_bank, _singleton_receipt = preflight_audit(
        anchor=args.anchor,
        selection_dir=args.selection_dir,
        peer_selection_dir=args.peer_selection_dir,
        input_manifest=args.input_manifest,
        audit_inputs=args.audit_inputs,
        source_manifest=args.source_manifest,
        base_candidates=args.base_candidates,
        output=target,
    )
    preflight_seconds = time.perf_counter() - preflight_started
    first_access = time.time()
    audit_hash_started = time.perf_counter()
    audit_sha = sha256_file(args.audit_inputs)
    if audit_sha != frozen["expected_audit_inputs_sha256"]:
        raise ValueError("audit24/25 file hash mismatch")
    audit_ids = load_audit_inputs(args.audit_inputs)
    tensor_hash = tensor_sha256(audit_ids)
    if tensor_hash != frozen["expected_audit_input_ids_tensor_sha256"]:
        raise ValueError("audit24/25 tensor hash mismatch")
    audit_hash_load_seconds = time.perf_counter() - audit_hash_started
    device = require_single_cuda(args.max_cuda_memory_gib)
    model_started = time.perf_counter()
    model = load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    model_load_seconds = time.perf_counter() - model_started
    _segments = audit_batches(audit_ids)
    labels = ["anchor", "base_k0", frozen["chosen_bc"]["label"], frozen["chosen_stale"]["label"], "prior_rse_k16", "singleton"]
    base_candidates = load_v1_candidates(args.base_candidates)
    prior_candidates = load_prior_rse_candidates(Path(str(frozen["prior_rse_selection"])))
    candidates_by_id = merge_candidate_banks(base_candidates, prior_candidates)
    structure_started = time.perf_counter()
    structure_ok, structure_receipts = validate_replay_structure(
        model=model,
        selections=frozen["selections"],
        labels=[label for label in labels if label not in ("anchor", "singleton")],
        candidates_by_id=candidates_by_id,
    )
    structure_seconds = time.perf_counter() - structure_started
    audit_replay_started = time.perf_counter()
    audit_rows = evaluate_named_selections(
        "audit",
        labels=labels,
        selections=frozen["selections"],
        input_path=args.audit_inputs,
        model=model,
        device=device,
        candidates_by_id=candidates_by_id,
        singleton_bank=singleton_bank,
    )
    audit_replay_seconds = time.perf_counter() - audit_replay_started
    gate = audit_gate(
        chosen_bc_label=frozen["chosen_bc"]["label"],
        chosen_stale_label=frozen["chosen_stale"]["label"],
        audit_rows=audit_rows,
        selections=frozen["selections"],
        structure_hash_replay_pass=structure_ok,
    )
    payload = {
        "scope": "BC-RSE audit24/25; no reselection",
        "created_at": utc_now(),
        "frozen_selection_sha256": frozen_hash,
        "audit_first_access_unix": first_access,
        "audit_inputs_sha256": audit_sha,
        "audit_input_ids_tensor_sha256": tensor_hash,
        "audit": audit_rows,
        "audit_gate": gate,
        "timing_seconds": {
            "preflight": preflight_seconds,
            "audit_hash_load": audit_hash_load_seconds,
            "model_load": model_load_seconds,
            "structure": structure_seconds,
            "audit_replay": audit_replay_seconds,
            "total_audit": time.perf_counter() - started,
        },
        "counts": {
            "audit_selection_evals": dedup_physical_forwards(labels, frozen["selections"]),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "checkpoint_exports": 0,
            "candidate_materializations": 0,
            "structure_replay": structure_receipts,
        },
    }
    write_json(target / "audit.json", payload)
    print(json.dumps({"audit_gate": gate}, indent=2, sort_keys=True))
    return payload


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
    freeze.add_argument("--prior-rse-selection", type=Path, required=True)
    freeze.add_argument("--singleton-responses", type=Path, required=True)
    freeze.add_argument("--singleton-selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.add_argument("--max-cuda-memory-gib", type=float, default=MAX_CUDA_MEMORY_GIB)
    freeze.set_defaults(func=command_freeze)
    audit = sub.add_parser("audit")
    audit.add_argument("--anchor", required=True)
    audit.add_argument("--selection-dir", type=Path, required=True)
    audit.add_argument("--peer-selection-dir", type=Path, required=True)
    audit.add_argument("--input-manifest", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True)
    audit.add_argument("--source-manifest", type=Path, required=True)
    audit.add_argument("--base-candidates", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float, default=MAX_CUDA_MEMORY_GIB)
    audit.set_defaults(func=command_audit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
