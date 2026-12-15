"""Freeze and audit Reached-State Exchange AQCT (RSE-AQCT).

This orchestrator follows
``report/reached_state_exchange_aqct_protocol_20260914-231928.md``.  It is
split into CPU-testable helpers and thin GPU-facing commands.  Freeze may load
only proposal13, construction14/15, and calibration16/17.  Audit verifies both
model freezes before any audit18/19 file hash, tensor load, or model load.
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
from safetensors.torch import load_file

from research_propagation.prepare_rse_segments import (
    AUDIT_LOGICAL_SEGMENTS,
    CALIBRATION_LOGICAL_SEGMENTS,
    CONSTRUCTION_LOGICAL_SEGMENTS,
    PROPOSAL_LOGICAL_SEGMENTS,
    PROTOCOL as INPUT_PROTOCOL,
    PROTOCOL_REPORT,
    SEQLEN,
    sha256_file,
    tensor_sha256,
    validate_rse_manifest,
)
from research_propagation.reached_state_exchange import (
    reached_state_exchange_path,
)
from research_propagation.root_lattice_code_transport import greedy_transport_selection
from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_BUDGET_TRANSPORTS,
    PackedTransport,
    apply_selection_actions,
    apply_transport_selection,
    audit_batches,
    audit_packed_replay_structure,
    collect_proposals_streaming,
    load_committed_singleton_bank,
    mean_nll_segments,
    module_metadata_hash,
    restore_selection_actions,
    restore_transport_selection,
    validate_and_commit_singleton_baseline,
    validate_selection_structure,
    _module_candidate_response_matrix,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_nll_code_atoms import causal_shift_mean_nll


PROTOCOL = "reached_state_exchange_aqct"
PREFIX_K = (0, 1, 2, 4, 8, 16)
DEFAULT_CODE_BUDGET = 256
RSE_LABEL_PREFIX = "rse_k"
STALE_LABEL_PREFIX = "stale_k"
LINEAR_LABEL = "fresh_linear"
ANCHOR_LABEL = "anchor"
OLD_PEX_LABEL = "old_pex"
SINGLETON_LABEL = "singleton"


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_sha256() -> str:
    return sha256_file(Path(__file__))


def rse_core_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("reached_state_exchange.py"))


def preparer_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("prepare_rse_segments.py"))


def aqct_executor_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("select_activation_quotient_code_transport.py"))


def root_lattice_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("root_lattice_code_transport.py"))


def checkpoint_loader_source_sha256() -> str:
    return sha256_file(Path(__file__).with_name("select_counterfactual_blocks.py"))


def protocol_report_sha256() -> str:
    return sha256_file(Path(PROTOCOL_REPORT))


def require_exactly_one_visible_gpu(device_count: Callable[[], int] | None = None) -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item for item in visible.split(",") if item.strip()]
    if len(devices) != 1:
        raise ValueError("RSE-AQCT requires exactly one visible GPU")
    if device_count is not None and int(device_count()) != 1:
        raise ValueError("RSE-AQCT requires exactly one CUDA device")
    return devices[0]


def _read_input_ids(path: Path, *, expected_rows: int) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("input safetensors must contain input_ids or exactly one tensor")
    ids = ids.long().cpu().contiguous()
    if tuple(ids.shape) != (expected_rows, SEQLEN):
        raise ValueError(f"input_ids must have exact shape [{expected_rows}, {SEQLEN}]")
    return ids


def load_one_segment_inputs(path: Path) -> torch.Tensor:
    return _read_input_ids(path, expected_rows=1)


def load_two_segment_inputs(path: Path) -> torch.Tensor:
    return _read_input_ids(path, expected_rows=2)


def segment_batches(input_ids: torch.Tensor) -> list[torch.Tensor]:
    return audit_batches(input_ids)


def validate_rse_input_manifest_and_paths(
    manifest_path: Path,
    *,
    anchor: str,
    proposal_inputs: Path | None = None,
    construction_inputs: Path | None = None,
    calibration_inputs: Path | None = None,
    audit_inputs: Path | None = None,
    verify_supplied_file_hash: bool,
) -> dict[str, Any]:
    manifest = validate_rse_manifest(manifest_path, anchor=anchor, verify_files=False)
    expected_paths = {
        "proposal": proposal_inputs,
        "construction": construction_inputs,
        "calibration": calibration_inputs,
        "audit": audit_inputs,
    }
    expected_segments = {
        "proposal": list(PROPOSAL_LOGICAL_SEGMENTS),
        "construction": list(CONSTRUCTION_LOGICAL_SEGMENTS),
        "calibration": list(CALIBRATION_LOGICAL_SEGMENTS),
        "audit": list(AUDIT_LOGICAL_SEGMENTS),
    }
    for name, supplied in expected_paths.items():
        section = manifest[name]
        if section["logical_segments"] != expected_segments[name]:
            raise ValueError(f"RSE manifest invalid {name} segment ids")
        if supplied is None:
            continue
        if Path(str(section["path"])).resolve() != supplied.resolve():
            raise ValueError(f"supplied {name} path differs from RSE input manifest")
        if verify_supplied_file_hash and sha256_file(supplied) != section["file_sha256"]:
            raise ValueError(f"supplied {name} file hash differs from RSE input manifest")
    return manifest


def load_pex_candidates(path: Path) -> list[PackedTransport]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = [PackedTransport.from_dict(row) for row in payload.get("candidates", [])]
    if not candidates:
        raise ValueError("PEX candidate JSON contains no candidates")
    return candidates


def load_fresh_candidate_artifact(path: Path) -> tuple[list[PackedTransport], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol") != PROTOCOL:
        raise ValueError("RSE fresh candidate artifact protocol mismatch")
    candidates = [PackedTransport.from_dict(row) for row in payload.get("fresh_candidates", [])]
    if not candidates:
        raise ValueError("RSE fresh candidate artifact contains no candidates")
    return candidates, payload


def _transport_geometry(candidate: PackedTransport) -> tuple[Any, ...]:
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


def merge_candidate_banks(
    fresh: Sequence[PackedTransport],
    old: Sequence[PackedTransport],
) -> dict[str, PackedTransport]:
    merged = {candidate.id: candidate for candidate in fresh}
    if len(merged) != len(fresh):
        raise ValueError("fresh candidate ids must be unique")
    for candidate in old:
        existing = merged.get(candidate.id)
        if existing is not None:
            if _transport_geometry(existing) != _transport_geometry(candidate):
                raise ValueError(f"candidate geometry mismatch for shared id {candidate.id}")
        else:
            merged[candidate.id] = candidate
    return merged


def candidate_to_linear_dummy(candidate: PackedTransport, linear: Sequence[float]) -> PackedTransport:
    return PackedTransport.from_dict(
        {
            **candidate.to_dict(),
            "fold_linear": [float(linear[0]), float(linear[1])],
            "fold_lowrank_features": [[0.0], [0.0]],
        }
    )


def attach_linear_scores(
    candidates: Sequence[PackedTransport],
    scores_by_id: Mapping[str, Sequence[float]],
) -> list[PackedTransport]:
    """Attach fresh two-fold linear scores and ignore any stale fold scores."""

    result = []
    for candidate in candidates:
        if candidate.id not in scores_by_id:
            raise ValueError(f"missing score for candidate {candidate.id}")
        result.append(candidate_to_linear_dummy(candidate, scores_by_id[candidate.id]))
    return result


def collect_linear_scores_streaming(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates: Sequence[PackedTransport],
    input_ids: torch.Tensor,
    device: torch.device,
) -> tuple[float, dict[str, float], int, int]:
    """Collect one-fold signed NLL gradients for fixed transports, no Fisher."""

    candidate_list = list(candidates)
    by_module: dict[str, list[tuple[int, PackedTransport]]] = {}
    for index, candidate in enumerate(candidate_list):
        by_module.setdefault(candidate.module, []).append((index, candidate))
    scores = torch.zeros(len(candidate_list), dtype=torch.float64)
    handles = []

    def hook_for(name: str):
        local = by_module.get(name, [])
        local_indices = torch.tensor([index for index, _candidate in local], dtype=torch.long)
        local_candidates = [candidate for _index, candidate in local]

        def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            if not local_candidates:
                return
            activations = inputs[0].detach()
            if not output.requires_grad:
                output.requires_grad_(True)
            responses = _module_candidate_response_matrix(activations, local_candidates)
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
        return float(loss.detach().cpu()), {
            candidate.id: float(scores[index]) for index, candidate in enumerate(candidate_list)
        }, 1, 1
    finally:
        for handle in handles:
            handle.remove()


def collect_two_fold_linear_scores(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates: Sequence[PackedTransport],
    construction_inputs: torch.Tensor,
    device: torch.device,
) -> tuple[list[float], dict[str, tuple[float, float]], int, int]:
    nlls = []
    per_fold = []
    fw = bw = 0
    for batch in segment_batches(construction_inputs):
        nll, scores, f, b = collect_linear_scores_streaming(model, modules, candidates, batch, device)
        nlls.append(nll)
        per_fold.append(scores)
        fw += f
        bw += b
    combined = {
        candidate.id: (float(per_fold[0][candidate.id]), float(per_fold[1][candidate.id]))
        for candidate in candidates
    }
    return nlls, combined, fw, bw


def select_fresh_linear(candidates: Sequence[PackedTransport], *, budget: int = DEFAULT_BUDGET_TRANSPORTS) -> dict[str, Any]:
    roots = [candidate.to_root_candidate() for candidate in candidates]
    result = greedy_transport_selection(
        roots,
        budget=budget,
        mode="linear",
        row_conflict=True,
        enforce_coordinate_conflict=True,
    )
    if not result["exhausted_budget"]:
        raise ValueError("fresh Linear selection could not exhaust budget")
    result["transport_ids"] = list(result["selected_ids"])
    return result


def build_rse_and_stale_paths(
    candidates: Sequence[PackedTransport],
    *,
    base_ids: Sequence[str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    reached_scores_by_id: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    roots = [candidate.to_root_candidate() for candidate in candidates]
    rse_path = reached_state_exchange_path(
        roots,
        base_ids=base_ids,
        reached_scores_by_id=reached_scores_by_id,
        anchor_scores_by_id=anchor_scores_by_id,
        prefix_radii=PREFIX_K,
    )
    stale_path = reached_state_exchange_path(
        roots,
        base_ids=base_ids,
        reached_scores_by_id=anchor_scores_by_id,
        anchor_scores_by_id=anchor_scores_by_id,
        prefix_radii=PREFIX_K,
    )
    return {"rse": rse_path, "stale": stale_path}


def path_prefix_selections(path: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    return {
        f"{prefix}{int(k)}": {
            "transport_ids": list(path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_radius": int(k),
            "applied_exchanges": int(path["prefix_selections"][str(k)]["applied_exchanges"]),
        }
        for k in PREFIX_K
    }


def load_old_pex_selection(selection_dir: Path) -> dict[str, Any]:
    frozen = json.loads((selection_dir / "frozen_selection.json").read_text(encoding="utf-8"))
    label = str(frozen.get("chosen_label") or f"pex_k{int(frozen.get('chosen_K', 0))}")
    selections = frozen.get("selections", {})
    if label not in selections:
        raise ValueError("old PEX frozen selection missing chosen set")
    receipt_path = selection_dir / "freeze_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    frozen_sha = sha256_file(selection_dir / "frozen_selection.json")
    if receipt.get("frozen_selection_sha256") not in (None, frozen_sha):
        raise ValueError("old PEX receipt/frozen hash mismatch")
    return {
        "label": label,
        "transport_ids": list(selections[label]["transport_ids"]),
        "frozen_selection_sha256": frozen_sha,
        "freeze_receipt_sha256": sha256_file(receipt_path),
    }


def validate_replay_structure(
    *,
    modules: Mapping[str, torch.nn.Module],
    selections: Mapping[str, Sequence[str]],
    candidates_by_id: Mapping[str, PackedTransport],
    module_infeatures: Mapping[str, int],
) -> tuple[bool, dict[str, Any]]:
    receipts: dict[str, Any] = {}
    try:
        fresh_labels = {
            label: {"transport_ids": list(ids)}
            for label, ids in selections.items()
            if label != OLD_PEX_LABEL
        }
        receipts["fresh"] = validate_selection_structure(
            selections=fresh_labels,
            candidate_by_id=candidates_by_id,
            module_infeatures=module_infeatures,
            budget_transports=DEFAULT_BUDGET_TRANSPORTS,
        )
        old_transports = [candidates_by_id[item] for item in selections[OLD_PEX_LABEL]]
        receipts["old_pex"] = audit_packed_replay_structure(modules, old_transports)
        if receipts["old_pex"]["integer_codes"] != DEFAULT_CODE_BUDGET:
            raise ValueError("old PEX replay edits wrong integer-code count")
        return True, receipts
    except Exception as exc:
        return False, {"error": repr(exc)}


def validate_singleton_commitment_hashes(
    frozen: Mapping[str, Any],
    *,
    source_manifest: Path,
) -> None:
    # Reuse the committed singleton loader as the strict hash/source validator.  It
    # reads singleton artifacts only; it never touches RSE audit18/19 tensors.
    load_committed_singleton_bank(frozen, source_manifest=source_manifest)


def evaluate_unique_transport_sets(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates_by_id: Mapping[str, PackedTransport],
    selections: Mapping[str, Sequence[str]],
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    anchor_nll = [float(mean_nll_segments(model, [segment], device)) for segment in segments]
    cache: dict[tuple[str, ...], dict[str, Any]] = {}
    result = {ANCHOR_LABEL: {"segment_nll": anchor_nll, "average_nll": sum(anchor_nll) / len(anchor_nll)}}
    physical_forwards = len(segments)
    for label in sorted(selections):
        ids = list(selections[label])
        key = tuple(sorted(ids))
        if key not in cache:
            transports = [candidates_by_id[item] for item in ids]
            values = []
            receipts = []
            for segment in segments:
                originals: dict[str, torch.Tensor] = {}
                try:
                    module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
                    originals, apply_receipts = apply_transport_selection(
                        modules,
                        transports,
                        module_infeatures=module_infeatures,
                    )
                    values.append(float(mean_nll_segments(model, [segment], device)))
                    receipts.append({"apply_receipts": apply_receipts})
                finally:
                    restore_receipt = restore_transport_selection(modules, originals)
                    if receipts:
                        receipts[-1]["restore_receipt"] = restore_receipt
            physical_forwards += len(segments)
            cache[key] = {"segment_nll": values, "receipts": receipts, "labels": []}
        cache[key]["labels"].append(label)
        values = list(cache[key]["segment_nll"])
        result[label] = {
            "segment_nll": values,
            "average_nll": sum(values) / len(values),
            "anchor_segment_nll": anchor_nll,
            "receipts": cache[key]["receipts"],
            "dedup_key_sha256": json_sha256(list(key)),
        }
    duplicate_labels = {
        json_sha256(list(key)): row["labels"] for key, row in cache.items() if len(row["labels"]) > 1
    }
    return result, {
        "anchor_forward_passes": len(segments),
        "unique_policy_forward_passes": physical_forwards - len(segments),
        "logical_policy_forward_passes": len(selections) * len(segments),
        "duplicate_labels": duplicate_labels,
    }


def choose_best_prefix(rows: Mapping[str, Mapping[str, Any]], prefix: str) -> dict[str, Any]:
    ranked = []
    for k in PREFIX_K:
        label = f"{prefix}{int(k)}"
        ranked.append((float(rows[label]["average_nll"]), int(k), label))
    avg, k, label = min(ranked, key=lambda item: (item[0], item[1]))
    return {"label": label, "K": k, "average_nll": avg, "segment_nll": list(rows[label]["segment_nll"])}


def calibration_entry_gate(
    *,
    rse_choice: Mapping[str, Any],
    stale_choice: Mapping[str, Any],
    rows: Mapping[str, Mapping[str, Any]],
    structure_ok: bool,
    hash_ok: bool,
) -> dict[str, Any]:
    rse = rows[str(rse_choice["label"])]["segment_nll"]
    stale_avg = float(stale_choice["average_nll"])
    linear = rows[LINEAR_LABEL]["segment_nll"]
    anchor_avg = rows[ANCHOR_LABEL]["average_nll"]
    old_oracle = min(rows[OLD_PEX_LABEL]["average_nll"], rows[SINGLETON_LABEL]["average_nll"])
    rse_avg = float(rse_choice["average_nll"])
    checks = {
        "rse_k_positive": int(rse_choice["K"]) > 0,
        "rse_avg_strictly_beats_fresh_linear": rse_avg < rows[LINEAR_LABEL]["average_nll"],
        "rse_avg_strictly_beats_stale": rse_avg < stale_avg,
        "rse_each_segment_within_1p001_linear": all(float(a) <= float(b) * 1.001 for a, b in zip(rse, linear)),
        "rse_improves_anchor": rse_avg < anchor_avg,
        "rse_within_1p001_best_external_control": rse_avg <= old_oracle * 1.001,
        "structure_ok": bool(structure_ok),
        "hash_ok": bool(hash_ok),
    }
    return {"passed": all(checks.values()), "checks": checks}


def audit_gate(
    *,
    rse_label: str,
    stale_label: str,
    rows: Mapping[str, Mapping[str, Any]],
    structure_ok: bool,
    hash_ok: bool,
) -> dict[str, Any]:
    rse = rows[rse_label]["segment_nll"]
    linear = rows[LINEAR_LABEL]["segment_nll"]
    rse_avg = rows[rse_label]["average_nll"]
    oracle = min(rows[OLD_PEX_LABEL]["average_nll"], rows[SINGLETON_LABEL]["average_nll"])
    checks = {
        "rse_avg_strictly_beats_fresh_linear": rse_avg < rows[LINEAR_LABEL]["average_nll"],
        "rse_avg_strictly_beats_frozen_stale": rse_avg < rows[stale_label]["average_nll"],
        "rse_each_segment_within_1p001_linear": all(float(a) <= float(b) * 1.001 for a, b in zip(rse, linear)),
        "rse_improves_anchor": rse_avg < rows[ANCHOR_LABEL]["average_nll"],
        "rse_within_1p001_external_oracle": rse_avg <= oracle * 1.001,
        "structure_ok": bool(structure_ok),
        "hash_ok": bool(hash_ok),
    }
    return {"passed": all(checks.values()), "checks": checks}


def validate_peer_gate(selection_dir: Path, peer_selection_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    frozen = json.loads((selection_dir / "frozen_selection.json").read_text(encoding="utf-8"))
    peer = json.loads((peer_selection_dir / "frozen_selection.json").read_text(encoding="utf-8"))
    if frozen.get("calibration_entry_gate", {}).get("passed") is not True:
        raise ValueError("this model calibration gate failed; audit18/19 must remain unaccessed")
    if peer.get("calibration_entry_gate", {}).get("passed") is not True:
        raise ValueError("peer model calibration gate failed; audit18/19 must remain unaccessed")
    if frozen.get("anchor") == peer.get("anchor"):
        raise ValueError("RSE peer audit gate requires distinct anchors")
    return frozen, peer


def _modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}


def _configure_cuda_memory(device: torch.device, max_cuda_memory_gib: float | None) -> None:
    if max_cuda_memory_gib is None:
        return
    fraction = max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("invalid CUDA memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction, device)


def write_failure(output: Path, *, stage: str, exc: BaseException) -> Path:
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
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def source_hashes() -> dict[str, str]:
    return {
        "orchestrator_source_sha256": source_sha256(),
        "rse_core_source_sha256": rse_core_source_sha256(),
        "preparer_source_sha256": preparer_source_sha256(),
        "aqct_executor_source_sha256": aqct_executor_source_sha256(),
        "root_lattice_source_sha256": root_lattice_source_sha256(),
        "checkpoint_loader_source_sha256": checkpoint_loader_source_sha256(),
        "protocol_report_sha256": protocol_report_sha256(),
    }


def validate_source_hashes(frozen: Mapping[str, Any]) -> None:
    for key, value in source_hashes().items():
        if frozen.get(key) != value:
            raise ValueError(f"RSE frozen source hash mismatch: {key}")


def write_freeze_outputs(
    *,
    output: Path,
    anchor: str,
    input_manifest: Path,
    checked_input: Mapping[str, Any],
    source_manifest: Path,
    pex_candidates: Path,
    pex_selection: Path,
    singleton_commitment: Mapping[str, Any],
    candidates: Sequence[PackedTransport],
    linear_selection: Mapping[str, Any],
    paths: Mapping[str, Any],
    selections: Mapping[str, Sequence[str]],
    calibration_rows: Mapping[str, Any],
    rse_choice: Mapping[str, Any],
    stale_choice: Mapping[str, Any],
    entry_gate: Mapping[str, Any],
    old_pex: Mapping[str, Any],
    counts: Mapping[str, Any],
    timings: Mapping[str, float],
    module_metadata_hashes: Mapping[str, str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    reached_scores_by_id: Mapping[str, Sequence[float]],
    structure_receipts: Mapping[str, Any],
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    candidate_payload = {
        "protocol": PROTOCOL,
        "anchor": anchor,
        "fresh_candidates": [candidate.to_dict() for candidate in candidates],
        "anchor_scores_by_id": {key: [float(v[0]), float(v[1])] for key, v in sorted(anchor_scores_by_id.items())},
        "reached_scores_by_id": {key: [float(v[0]), float(v[1])] for key, v in sorted(reached_scores_by_id.items())},
    }
    candidates_path = output / "candidates.json"
    candidates_path.write_text(json.dumps(candidate_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fresh_candidates_file_sha256 = sha256_file(candidates_path)
    frozen = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "anchor": anchor,
        **source_hashes(),
        "source_manifest_sha256": sha256_file(source_manifest),
        "source_manifest_path": str(source_manifest),
        "input_manifest_sha256": sha256_file(input_manifest),
        "input_manifest_path": str(input_manifest),
        "proposal_inputs_sha256": checked_input["proposal"]["file_sha256"],
        "construction_inputs_sha256": checked_input["construction"]["file_sha256"],
        "calibration_inputs_sha256": checked_input["calibration"]["file_sha256"],
        "expected_audit18_19_file_sha256": checked_input["audit"]["file_sha256"],
        "expected_audit18_19_tensor_sha256": checked_input["audit"]["input_ids_tensor_sha256"],
        "old_pex_selection_dir": str(pex_selection),
        "old_pex_binding": dict(old_pex),
        "pex_candidates_sha256": sha256_file(pex_candidates),
        "pex_candidates_path": str(pex_candidates),
        "fresh_candidates_file_sha256": fresh_candidates_file_sha256,
        "candidate_payload_sha256": json_sha256(candidate_payload),
        "singleton_baseline_commitment": dict(singleton_commitment),
        "linear_base": dict(linear_selection),
        "paths": dict(paths),
        "path_sha256": json_sha256(paths),
        "selections": {label: {"transport_ids": list(ids)} for label, ids in selections.items()},
        "rse_choice": dict(rse_choice),
        "stale_choice": dict(stale_choice),
        "chosen_label": str(rse_choice["label"]),
        "chosen_K": int(rse_choice["K"]),
        "stale_chosen_label": str(stale_choice["label"]),
        "stale_chosen_K": int(stale_choice["K"]),
        "calibration": dict(calibration_rows),
        "calibration_entry_gate": dict(entry_gate),
        "transport_budget": DEFAULT_BUDGET_TRANSPORTS,
        "code_budget": DEFAULT_CODE_BUDGET,
        "candidate_count": len(candidates),
        "prefix_K": list(PREFIX_K),
        "structure_receipts": dict(structure_receipts),
        "module_metadata_hashes": dict(sorted(module_metadata_hashes.items())),
        "counts": {**dict(counts), "candidate_materializations": 0, "checkpoint_exports": 0},
        "timing_seconds": dict(timings),
        "audit_inputs_loaded": False,
        "freeze_completed_before_audit": True,
        "selection_frozen_at_unix": time.time(),
    }
    frozen_path = output / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    receipt = {
        "protocol": PROTOCOL,
        "frozen_selection_sha256": sha256_file(frozen_path),
        "candidate_payload_sha256": frozen["candidate_payload_sha256"],
        "fresh_candidates_file_sha256": fresh_candidates_file_sha256,
        "expected_audit18_19_file_sha256": frozen["expected_audit18_19_file_sha256"],
        "expected_audit18_19_tensor_sha256": frozen["expected_audit18_19_tensor_sha256"],
        "audit_inputs_loaded": False,
        "freeze_completed_before_audit": True,
    }
    (output / "freeze_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "protocol": PROTOCOL,
        "chosen_label": frozen["chosen_label"],
        "chosen_K": frozen["chosen_K"],
        "stale_chosen_label": frozen["stale_chosen_label"],
        "calibration_entry_passed": bool(entry_gate["passed"]),
        "rse_exchange_count": len(paths["rse"]["exchange_history"]),
        "stale_exchange_count": len(paths["stale"]["exchange_history"]),
        "counts": frozen["counts"],
        "timing_seconds": frozen["timing_seconds"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frozen


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    require_exactly_one_visible_gpu(torch.cuda.device_count)
    try:
        started = time.perf_counter()
        checked_input = validate_rse_input_manifest_and_paths(
            args.input_manifest,
            anchor=args.anchor,
            proposal_inputs=args.proposal_inputs,
            construction_inputs=args.construction_inputs,
            calibration_inputs=args.calibration_inputs,
            verify_supplied_file_hash=True,
        )
        singleton_commitment = validate_and_commit_singleton_baseline(
            responses_dir=args.singleton_responses,
            selection_dir=args.singleton_selection,
            source_manifest=args.source_manifest,
        )
        candidates0 = load_pex_candidates(args.pex_candidates)
        old_pex = load_old_pex_selection(args.pex_selection)
        device = torch.device("cuda:0")
        _configure_cuda_memory(device, args.max_cuda_memory_gib)
        torch.cuda.reset_peak_memory_stats()
        model, _ = load_checkpoint(args.anchor, loader=args.loader, dtype=torch.bfloat16, device=device, gptq_backend=args.gptq_backend)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = _modules(model)
        module_hashes = {name: module_metadata_hash(module) for name, module in modules.items()}
        proposal = load_one_segment_inputs(args.proposal_inputs)[0:1]
        construction = load_two_segment_inputs(args.construction_inputs)
        calibration = load_two_segment_inputs(args.calibration_inputs)
        proposal_started = time.perf_counter()
        _proposal_nll, candidates, reject_counts, prop_fw, prop_bw = collect_proposals_streaming(
            model,
            modules,
            proposal,
            device,
            endpoints_per_sign=4,
            max_module_candidates=64,
        )
        if not candidates:
            raise ValueError("fresh proposal generated no candidates")
        proposal_seconds = time.perf_counter() - proposal_started
        anchor_started = time.perf_counter()
        anchor_nll, anchor_scores, anchor_fw, anchor_bw = collect_two_fold_linear_scores(model, modules, candidates, construction, device)
        anchor_seconds = time.perf_counter() - anchor_started
        scored = attach_linear_scores(candidates, anchor_scores)
        linear_selection = select_fresh_linear(scored)
        module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
        originals: dict[str, torch.Tensor] = {}
        try:
            base_transports = {candidate.id: candidate for candidate in candidates}
            originals, apply_receipts = apply_transport_selection(
                modules,
                [base_transports[item] for item in linear_selection["transport_ids"]],
                module_infeatures=module_infeatures,
            )
            reached_started = time.perf_counter()
            reached_nll, reached_scores, reached_fw, reached_bw = collect_two_fold_linear_scores(model, modules, candidates, construction, device)
            reached_seconds = time.perf_counter() - reached_started
        finally:
            restore_receipt = restore_transport_selection(modules, originals)
        paths = build_rse_and_stale_paths(
            scored,
            base_ids=linear_selection["transport_ids"],
            anchor_scores_by_id=anchor_scores,
            reached_scores_by_id=reached_scores,
        )
        selections = {LINEAR_LABEL: linear_selection["transport_ids"], OLD_PEX_LABEL: old_pex["transport_ids"]}
        selections.update({label: row["transport_ids"] for label, row in path_prefix_selections(paths["rse"], RSE_LABEL_PREFIX).items()})
        selections.update({label: row["transport_ids"] for label, row in path_prefix_selections(paths["stale"], STALE_LABEL_PREFIX).items()})
        candidates_by_id = merge_candidate_banks(scored, candidates0)
        calibration_rows, eval_counts = evaluate_unique_transport_sets(
            model=model,
            modules=modules,
            candidates_by_id=candidates_by_id,
            selections=selections,
            segments=segment_batches(calibration),
            device=device,
        )
        singleton_bank, singleton_receipt = load_committed_singleton_bank(
            {"singleton_baseline_commitment": singleton_commitment},
            source_manifest=args.source_manifest,
        )
        singleton_originals: dict[str, torch.Tensor] = {}
        try:
            singleton_originals, singleton_apply = apply_selection_actions(modules, singleton_bank, expected_group_size=128)
            singleton_values = [float(mean_nll_segments(model, [segment], device)) for segment in segment_batches(calibration)]
        finally:
            singleton_restore = restore_selection_actions(modules, singleton_originals)
        calibration_rows[SINGLETON_LABEL] = {
            "segment_nll": singleton_values,
            "average_nll": sum(singleton_values) / len(singleton_values),
            "receipt": {**singleton_receipt, "apply_receipts": singleton_apply, "restore_receipt": singleton_restore},
        }
        rse_choice = choose_best_prefix(calibration_rows, RSE_LABEL_PREFIX)
        stale_choice = choose_best_prefix(calibration_rows, STALE_LABEL_PREFIX)
        structure_ok, structure_receipts = validate_replay_structure(
            modules=modules,
            selections=selections,
            candidates_by_id=candidates_by_id,
            module_infeatures=module_infeatures,
        )
        entry_gate = calibration_entry_gate(
            rse_choice=rse_choice,
            stale_choice=stale_choice,
            rows=calibration_rows,
            structure_ok=structure_ok,
            hash_ok=True,
        )
        counts = {
            "proposal_forward_passes": prop_fw,
            "proposal_backward_passes": prop_bw,
            "anchor_linear_forward_passes": anchor_fw,
            "anchor_linear_backward_passes": anchor_bw,
            "reached_linear_forward_passes": reached_fw,
            "reached_linear_backward_passes": reached_bw,
            **eval_counts,
            "singleton_forward_passes": len(singleton_values),
            "checkpoint_exports": 0,
            "candidate_materializations": 0,
            "reject_counts": reject_counts,
        }
        timings = {
            "proposal": proposal_seconds,
            "anchor_linear": anchor_seconds,
            "reached_linear": reached_seconds,
            "total_to_freeze": time.perf_counter() - started,
        }
        frozen = write_freeze_outputs(
            output=args.output,
            anchor=args.anchor,
            input_manifest=args.input_manifest,
            checked_input=checked_input,
            source_manifest=args.source_manifest,
            pex_candidates=args.pex_candidates,
            pex_selection=args.pex_selection,
            singleton_commitment=singleton_commitment,
            candidates=scored,
            linear_selection={**linear_selection, "apply_receipts": apply_receipts, "restore_receipt": restore_receipt, "anchor_nll": anchor_nll, "reached_nll": reached_nll},
            paths=paths,
            selections=selections,
            calibration_rows=calibration_rows,
            rse_choice=rse_choice,
            stale_choice=stale_choice,
            entry_gate=entry_gate,
            old_pex=old_pex,
            counts=counts,
            timings=timings,
            module_metadata_hashes=module_hashes,
            anchor_scores_by_id=anchor_scores,
            reached_scores_by_id=reached_scores,
            structure_receipts=structure_receipts,
        )
        print(json.dumps({"calibration_entry_gate": entry_gate, "chosen_label": frozen["chosen_label"]}, indent=2, sort_keys=True))
        return frozen
    except Exception as exc:
        write_failure(args.output, stage="freeze", exc=exc)
        raise


def validate_freeze_receipt(selection_dir: Path) -> dict[str, Any]:
    frozen_path = selection_dir / "frozen_selection.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if frozen.get("freeze_completed_before_audit") is not True or frozen.get("audit_inputs_loaded") is not False:
        raise ValueError("RSE freeze/audit chronology flags invalid")
    if receipt.get("freeze_completed_before_audit") is not True or receipt.get("audit_inputs_loaded") is not False:
        raise ValueError("RSE receipt chronology flags invalid")
    if receipt.get("frozen_selection_sha256") != sha256_file(frozen_path):
        raise ValueError("RSE frozen selection receipt hash mismatch")
    validate_source_hashes(frozen)
    return frozen


def validate_old_pex_binding(frozen: Mapping[str, Any]) -> None:
    binding = frozen.get("old_pex_binding", {})
    selection_dir = Path(str(frozen.get("old_pex_selection_dir", "")))
    if not isinstance(binding, Mapping) or not selection_dir:
        raise ValueError("RSE frozen selection missing old PEX binding")
    if sha256_file(selection_dir / "frozen_selection.json") != binding.get("frozen_selection_sha256"):
        raise ValueError("old PEX frozen selection hash mismatch")
    if sha256_file(selection_dir / "freeze_receipt.json") != binding.get("freeze_receipt_sha256"):
        raise ValueError("old PEX freeze receipt hash mismatch")


def validate_frozen_external_artifacts(
    *,
    frozen: Mapping[str, Any],
    selection_dir: Path,
    source_manifest: Path | None = None,
    input_manifest: Path | None = None,
    pex_candidates: Path | None = None,
) -> tuple[list[PackedTransport], dict[str, Any]]:
    candidates_path = selection_dir / "candidates.json"
    if frozen.get("fresh_candidates_file_sha256") != sha256_file(candidates_path):
        raise ValueError("RSE fresh candidates file hash mismatch")
    fresh_candidates, payload = load_fresh_candidate_artifact(candidates_path)
    if payload.get("anchor") != frozen.get("anchor"):
        raise ValueError("RSE fresh candidate artifact anchor mismatch")
    if frozen.get("candidate_payload_sha256") != json_sha256(payload):
        raise ValueError("RSE fresh candidate payload hash mismatch")
    source_path = source_manifest or Path(str(frozen.get("source_manifest_path", "")))
    if not str(source_path) or not source_path.is_file() or sha256_file(source_path) != frozen.get("source_manifest_sha256"):
        raise ValueError("RSE source manifest hash mismatch")
    input_path = input_manifest or Path(str(frozen.get("input_manifest_path", "")))
    if not str(input_path) or not input_path.is_file() or sha256_file(input_path) != frozen.get("input_manifest_sha256"):
        raise ValueError("RSE input manifest hash mismatch")
    old_bank_path = pex_candidates or Path(str(frozen.get("pex_candidates_path", "")))
    if not str(old_bank_path) or not old_bank_path.is_file() or sha256_file(old_bank_path) != frozen.get("pex_candidates_sha256"):
        raise ValueError("RSE old PEX candidate bank hash mismatch")
    validate_old_pex_binding(frozen)
    return fresh_candidates, payload


def audit_preflight(
    *,
    selection_dir: Path,
    peer_selection_dir: Path,
    input_manifest: Path,
    source_manifest: Path,
    anchor: str,
    pex_candidates: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[PackedTransport], dict[str, torch.Tensor], dict[str, Any]]:
    frozen, peer = validate_peer_gate(selection_dir, peer_selection_dir)
    frozen = validate_freeze_receipt(selection_dir)
    peer = validate_freeze_receipt(peer_selection_dir)
    if frozen["anchor"] != anchor:
        raise ValueError("audit anchor differs from frozen selection")
    if frozen["source_manifest_sha256"] != sha256_file(source_manifest):
        raise ValueError("RSE source manifest hash mismatch")
    checked = validate_rse_input_manifest_and_paths(input_manifest, anchor=anchor, verify_supplied_file_hash=False)
    if frozen["input_manifest_sha256"] != sha256_file(input_manifest):
        raise ValueError("RSE input manifest hash mismatch")
    fresh_candidates, _payload = validate_frozen_external_artifacts(
        frozen=frozen,
        selection_dir=selection_dir,
        source_manifest=source_manifest,
        input_manifest=input_manifest,
        pex_candidates=pex_candidates,
    )
    validate_frozen_external_artifacts(frozen=peer, selection_dir=peer_selection_dir)
    singleton_bank, singleton_receipt = load_committed_singleton_bank(frozen, source_manifest=source_manifest)
    validate_singleton_commitment_hashes(peer, source_manifest=Path(str(peer["source_manifest_path"])))
    return frozen, peer, checked, fresh_candidates, singleton_bank, singleton_receipt


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    target = args.output or args.selection_dir
    audit_path = target / "audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    require_exactly_one_visible_gpu(torch.cuda.device_count)
    try:
        started = time.perf_counter()
        frozen, _peer, checked, fresh_candidates, singleton_bank, singleton_receipt = audit_preflight(
            selection_dir=args.selection_dir,
            peer_selection_dir=args.peer_selection_dir,
            input_manifest=args.input_manifest,
            source_manifest=args.source_manifest,
            anchor=args.anchor,
            pex_candidates=args.pex_candidates,
        )
        if Path(str(checked["audit"]["path"])).resolve() != args.audit_inputs.resolve():
            raise ValueError("supplied audit path differs from RSE input manifest")
        first_access = time.time()
        audit_file_hash = sha256_file(args.audit_inputs)
        if audit_file_hash != frozen["expected_audit18_19_file_sha256"]:
            raise ValueError("audit18/19 file hash mismatch")
        audit_ids = load_two_segment_inputs(args.audit_inputs)
        audit_tensor_hash = tensor_sha256(audit_ids)
        if audit_tensor_hash != frozen["expected_audit18_19_tensor_sha256"]:
            raise ValueError("audit18/19 tensor hash mismatch")
        device = torch.device("cuda:0")
        _configure_cuda_memory(device, args.max_cuda_memory_gib)
        torch.cuda.reset_peak_memory_stats()
        model, _ = load_checkpoint(args.anchor, loader=args.loader, dtype=torch.bfloat16, device=device, gptq_backend=args.gptq_backend)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = _modules(model)
        candidates_by_id = merge_candidate_banks(fresh_candidates, load_pex_candidates(args.pex_candidates))
        selections = {
            frozen["chosen_label"]: frozen["selections"][frozen["chosen_label"]]["transport_ids"],
            frozen["stale_chosen_label"]: frozen["selections"][frozen["stale_chosen_label"]]["transport_ids"],
            LINEAR_LABEL: frozen["selections"][LINEAR_LABEL]["transport_ids"],
            OLD_PEX_LABEL: frozen["selections"][OLD_PEX_LABEL]["transport_ids"],
        }
        rows, eval_counts = evaluate_unique_transport_sets(
            model=model,
            modules=modules,
            candidates_by_id=candidates_by_id,
            selections=selections,
            segments=segment_batches(audit_ids),
            device=device,
        )
        singleton_originals: dict[str, torch.Tensor] = {}
        try:
            singleton_originals, singleton_apply = apply_selection_actions(modules, singleton_bank, expected_group_size=128)
            singleton_values = [float(mean_nll_segments(model, [segment], device)) for segment in segment_batches(audit_ids)]
        finally:
            singleton_restore = restore_selection_actions(modules, singleton_originals)
        rows[SINGLETON_LABEL] = {
            "segment_nll": singleton_values,
            "average_nll": sum(singleton_values) / len(singleton_values),
            "receipt": {**singleton_receipt, "apply_receipts": singleton_apply, "restore_receipt": singleton_restore},
        }
        structure_ok = True
        for label in (frozen["chosen_label"], frozen["stale_chosen_label"], LINEAR_LABEL, OLD_PEX_LABEL):
            transports = [candidates_by_id[item] for item in selections[label]]
            structure_ok = structure_ok and audit_packed_replay_structure(modules, transports)["integer_codes"] == DEFAULT_CODE_BUDGET
        gate = audit_gate(
            rse_label=frozen["chosen_label"],
            stale_label=frozen["stale_chosen_label"],
            rows=rows,
            structure_ok=structure_ok,
            hash_ok=True,
        )
        payload = {
            "protocol": PROTOCOL,
            "audit18_19_file_sha256": audit_file_hash,
            "audit18_19_tensor_sha256": audit_tensor_hash,
            "audit_data_access_started_at_unix": first_access,
            "audit": rows,
            "audit_gate": gate,
            "full_evaluation_allowed": bool(gate["passed"]),
            "counts": {**eval_counts, "singleton_forward_passes": len(singleton_values), "checkpoint_exports": 0},
            "timing_seconds": {"total_audit": time.perf_counter() - started},
        }
        target.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"audit_gate": gate}, indent=2, sort_keys=True))
        return payload
    except Exception as exc:
        write_failure(target, stage="audit", exc=exc)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--proposal-inputs", type=Path, required=True)
    freeze.add_argument("--construction-inputs", type=Path, required=True)
    freeze.add_argument("--calibration-inputs", type=Path, required=True)
    freeze.add_argument("--pex-candidates", type=Path, required=True)
    freeze.add_argument("--pex-selection", type=Path, required=True)
    freeze.add_argument("--singleton-responses", type=Path, required=True)
    freeze.add_argument("--singleton-selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.add_argument("--max-cuda-memory-gib", type=float)
    freeze.set_defaults(func=command_freeze)
    audit = sub.add_parser("audit")
    audit.add_argument("--anchor", required=True)
    audit.add_argument("--selection-dir", type=Path, required=True)
    audit.add_argument("--peer-selection-dir", type=Path, required=True)
    audit.add_argument("--input-manifest", type=Path, required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True)
    audit.add_argument("--source-manifest", type=Path, required=True)
    audit.add_argument("--pex-candidates", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float)
    audit.set_defaults(func=command_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
