"""Full-PPL replay evaluator for frozen ASRE transport selections.

This runner is intentionally replay-only: it reads a clean-confirmation ASRE
selection, verifies the sealed audit/pair-gate/source/candidate closure, and
then evaluates the eight protocol states by temporarily applying transports in
memory.  It performs no K-selection, candidate generation, or checkpoint export.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation import prepare_asre_confirmation_segments as preparer
from research_propagation import select_anchor_safe_reached_confirmation_aqct as asre_selector
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.evaluate_code_atom_ppl import evaluate_state, load_ppl_inputs
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates


PROTOCOL = "asre_transport_full_ppl"
PROTOCOL_REPORT = "report/asre_full_evaluation_protocol_20260915-102030.md"
EXPECTED_FULL_INPUTS_SHA256 = "97e7e71f7028ab177dd056537867b67d12ac142905ecc230f1133e9f1cf87ba4"
FULL_PPL_SEGMENTS = {"wiki": 146, "c4": 128}
STATE_ALIASES = (
    "anchor",
    "base_k0",
    "asre",
    "fresh_bc",
    "fresh_stale",
    "fresh_shre",
    "legacy_bc",
    "legacy_rse",
)
TRANSPORT_STATES = STATE_ALIASES[1:]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _path_matches(left: Any, right: Path) -> bool:
    try:
        return Path(str(left)).resolve() == right.resolve()
    except OSError:
        return False


def source_hashes() -> dict[str, str]:
    selector_hashes = asre_selector.source_hashes()
    return {
        "protocol_report_sha256": bcrse.sha256_file(Path(PROTOCOL_REPORT)),
        "evaluator_source_sha256": bcrse.sha256_file(Path(__file__)),
        "confirmation_selector_source_sha256": selector_hashes["selector_source_hash"],
        "confirmation_preparer_source_sha256": selector_hashes["preparer_source_hash"],
        "asre_core_source_sha256": selector_hashes["asre_core_source_hash"],
        "shre_core_source_sha256": selector_hashes["shre_core_source_hash"],
        "rse_core_source_sha256": selector_hashes["rse_core_source_hash"],
        "bc_rse_orchestrator_source_sha256": selector_hashes["bc_rse_orchestrator_source_hash"],
    }


def _failure_path(output: Path) -> Path:
    if output.exists() and output.is_dir():
        return output / "failure.json"
    return output.parent / f"{output.name}.failure.json"


def _progress_path(output: Path) -> Path:
    return output / "progress.json"


def _final_path(output: Path) -> Path:
    return output / "ppl_evaluation.json"


def failure_payload(phase: str, exc: BaseException, *, output: Path) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "phase": phase,
        "status": "failed",
        "created_at": utc_now(),
        "output": str(output),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "selection_inside": False,
        "candidate_materializations": 0,
        "checkpoint_exports": 0,
        "progress_path": str(_progress_path(output)),
        "progress_exists": _progress_path(output).is_file(),
        **source_hashes(),
    }


def cuda_peak_bytes(device: torch.device | None = None) -> dict[str, int]:
    if not hasattr(torch.cuda, "max_memory_allocated"):
        return {"allocated_bytes": 0, "reserved_bytes": 0}
    try:
        if device is None:
            return {
                "allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
        return {
            "allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    except (RuntimeError, ValueError):
        return {"allocated_bytes": 0, "reserved_bytes": 0}


def reset_cuda_peak(device: torch.device) -> None:
    if hasattr(torch.cuda, "reset_peak_memory_stats"):
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except (RuntimeError, ValueError):
            pass


def _require_pair_gate_for_selection(pair_gate: Mapping[str, Any], *, selection_dir: Path, frozen_sha: str) -> Mapping[str, Any]:
    if pair_gate.get("protocol") != preparer.PEER_GATE_PROTOCOL or pair_gate.get("passed") is not True:
        raise ValueError("ASRE pair gate must be PASS")
    selector_hashes = asre_selector.source_hashes()
    expected = {
        "protocol_report_sha256": selector_hashes["protocol_report_hash"],
        "selector_source_sha256": selector_hashes["selector_source_hash"],
        "preparer_source_sha256": selector_hashes["preparer_source_hash"],
    }
    for key, value in expected.items():
        if pair_gate.get(key) != value:
            raise ValueError(f"pair gate {key} mismatch")
    models = pair_gate.get("models")
    if not isinstance(models, Mapping) or set(models) != {"qwen3_4b", "qwen3_8b"}:
        raise ValueError("pair gate must bind exactly qwen3_4b/qwen3_8b")
    frozen_path = (selection_dir / "frozen_selection.json").resolve()
    matches = [
        entry
        for entry in models.values()
        if isinstance(entry, Mapping) and _path_matches(entry.get("frozen_selection"), frozen_path)
    ]
    if len(matches) != 1:
        raise ValueError("pair gate does not uniquely bind current frozen selection")
    entry = matches[0]
    if entry.get("frozen_selection_sha256") != frozen_sha:
        raise ValueError("pair gate frozen selection hash mismatch")
    if entry.get("local_gate_passed") is not True:
        raise ValueError("pair gate local gate is not PASS")
    return entry


def _validate_confirmation_audit(
    audit_path: Path,
    *,
    frozen: Mapping[str, Any],
    frozen_sha: str,
    pair_gate_sha: str,
) -> dict[str, Any]:
    audit = read_json(audit_path)
    if audit.get("protocol") != asre_selector.PROTOCOL:
        raise ValueError("confirmation audit protocol mismatch")
    if audit.get("frozen_selection_sha256") != frozen_sha:
        raise ValueError("confirmation audit frozen hash mismatch")
    if audit.get("pair_gate_sha256") != pair_gate_sha:
        raise ValueError("confirmation audit pair gate hash mismatch")
    if audit.get("audit_accessed") is not True:
        raise ValueError("confirmation audit did not record audit access")
    if audit.get("audit_reselection_performed") is not False:
        raise ValueError("confirmation audit must prove no reselection")
    gate = audit.get("primary_gate")
    if not isinstance(gate, Mapping) or gate.get("primary_passed") is not True:
        raise ValueError("confirmation audit primary gate is not PASS")
    chosen = frozen.get("chosen", {})
    audit_chosen = audit.get("chosen")
    if isinstance(audit_chosen, Mapping) and audit_chosen != chosen:
        raise ValueError("confirmation audit chosen labels differ from frozen selection")
    expected_replay_labels = [
        "anchor",
        "base_k0",
        str(chosen["asre"]["label"]),
        str(chosen["fresh_bc"]["label"]),
        str(chosen["fresh_stale"]["label"]),
        str(chosen["fresh_shre"]["label"]),
        "legacy_bc_rse_frozen",
        "legacy_rse_frozen",
        "singleton",
    ]
    if audit.get("audit_replayed_labels") != expected_replay_labels:
        raise ValueError("confirmation audit replay labels mismatch")
    if audit.get("structure_ok") is not True:
        raise ValueError("confirmation audit did not record successful structure replay")
    receipts = audit.get("structure_receipts")
    if not isinstance(receipts, Mapping):
        raise ValueError("confirmation audit lacks structure receipts")
    missing_receipts = [label for label in expected_replay_labels[1:-1] if label not in receipts]
    if missing_receipts:
        raise ValueError(f"confirmation audit structure receipts missing labels: {missing_receipts[:3]}")
    checks = gate.get("checks")
    if isinstance(checks, Mapping) and checks.get("structure_hash_restore_output_checks") is not True:
        raise ValueError("confirmation audit primary gate lacks replay-structure proof")
    return audit


def preflight(
    *,
    selection_dir: Path,
    confirmation_audit: Path,
    pair_gate_path: Path,
    source_manifest: Path,
    base_candidates: Path,
    legacy_rse_candidate_bank: Path,
    full_inputs: Path,
) -> dict[str, Any]:
    frozen, frozen_sha, receipt = asre_selector.load_confirmation_frozen(selection_dir)
    if not _path_matches(frozen.get("source_manifest"), source_manifest):
        raise ValueError("source manifest path mismatch")
    if frozen.get("source_manifest_sha256") != bcrse.sha256_file(source_manifest):
        raise ValueError("source manifest hash mismatch")
    if not _path_matches(frozen.get("base_candidates"), base_candidates):
        raise ValueError("base candidates path mismatch")
    if frozen.get("base_candidates_sha256") != bcrse.sha256_file(base_candidates):
        raise ValueError("base candidates hash mismatch")
    legacy_candidates_file = legacy_rse_candidate_bank / "candidates.json"
    if not legacy_candidates_file.is_file():
        raise FileNotFoundError(f"legacy RSE candidate bank lacks candidates.json: {legacy_candidates_file}")
    legacy_candidates_expected_sha = frozen.get("legacy_rse_candidates_sha256")
    if not isinstance(legacy_candidates_expected_sha, str):
        raise ValueError("frozen selection lacks legacy_rse_candidates_sha256")
    legacy_matches = False
    if frozen.get("legacy_rse_selection") is not None:
        legacy_matches = legacy_matches or _path_matches(frozen.get("legacy_rse_selection"), legacy_rse_candidate_bank)
    if frozen.get("legacy_rse_candidates") is not None:
        legacy_matches = legacy_matches or _path_matches(frozen.get("legacy_rse_candidates"), legacy_rse_candidate_bank)
        legacy_matches = legacy_matches or _path_matches(frozen.get("legacy_rse_candidates"), legacy_candidates_file)
    if not legacy_matches:
        raise ValueError("legacy RSE candidate bank path mismatch")
    legacy_candidates_sha = bcrse.sha256_file(legacy_candidates_file)
    if legacy_candidates_sha != legacy_candidates_expected_sha:
        raise ValueError("legacy RSE candidates hash mismatch")
    pair_gate = read_json(pair_gate_path)
    pair_entry = _require_pair_gate_for_selection(pair_gate, selection_dir=selection_dir, frozen_sha=frozen_sha)
    if not _path_matches(pair_entry.get("input_manifest"), Path(str(frozen.get("input_manifest", "")))):
        raise ValueError("pair gate input manifest path mismatch")
    if pair_entry.get("input_manifest_sha256") != frozen.get("input_manifest_sha256"):
        raise ValueError("pair gate input manifest hash mismatch")
    manifest = preparer.validate_freeze_manifest(Path(str(frozen["input_manifest"])), anchor=str(frozen["anchor"]))
    sealed = manifest["sealed_audit"]
    audit_inputs = Path(str(sealed["path"]))
    audit_receipt = Path(str(sealed["receipt_path"]))
    if not _path_matches(pair_entry.get("audit_tensor_target"), audit_inputs):
        raise ValueError("pair gate audit tensor target mismatch")
    if not _path_matches(pair_entry.get("audit_receipt_target"), audit_receipt):
        raise ValueError("pair gate audit receipt target mismatch")
    if not _path_matches(pair_entry.get("audit_result_target"), confirmation_audit):
        raise ValueError("pair gate audit result target mismatch")
    audit_input_receipt = asre_selector.validate_audit_manifest_and_receipt(
        Path(str(frozen["input_manifest"])),
        anchor=str(frozen["anchor"]),
        audit_inputs=audit_inputs,
        audit_receipt=audit_receipt,
        peer_gate=pair_gate_path,
    )
    pair_gate_sha = bcrse.sha256_file(pair_gate_path)
    confirmation = _validate_confirmation_audit(
        confirmation_audit,
        frozen=frozen,
        frozen_sha=frozen_sha,
        pair_gate_sha=pair_gate_sha,
    )
    full_inputs_sha = bcrse.sha256_file(full_inputs)
    if full_inputs_sha != EXPECTED_FULL_INPUTS_SHA256:
        raise ValueError("full PPL inputs SHA256 mismatch")
    return {
        "frozen": frozen,
        "frozen_sha256": frozen_sha,
        "receipt": receipt,
        "pair_gate": pair_gate,
        "pair_gate_sha256": pair_gate_sha,
        "pair_gate_model_entry": dict(pair_entry),
        "confirmation_audit": confirmation,
        "confirmation_audit_sha256": bcrse.sha256_file(confirmation_audit),
        "audit_input_receipt": audit_input_receipt,
        "full_inputs_sha256": full_inputs_sha,
        "source_manifest_sha256": bcrse.sha256_file(source_manifest),
        "base_candidates_sha256": bcrse.sha256_file(base_candidates),
        "legacy_rse_candidate_bank": str(legacy_rse_candidate_bank.resolve()),
        "legacy_rse_candidates_file": str(legacy_candidates_file.resolve()),
        "legacy_rse_candidates_sha256": legacy_candidates_sha,
    }


def _ids_from_selection(selections: Mapping[str, Any], label: str) -> list[str]:
    if label not in selections:
        raise ValueError(f"frozen selections missing {label}")
    ids = bcrse.transport_ids_from_selection(selections[label])
    if len(ids) != bcrse.DEFAULT_BUDGET_TRANSPORTS or len(set(ids)) != bcrse.DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError(f"{label} must contain 128 unique transports")
    return ids


def build_state_specs(frozen: Mapping[str, Any]) -> list[dict[str, Any]]:
    chosen = frozen.get("chosen")
    selections = frozen.get("selections")
    if not isinstance(chosen, Mapping) or not isinstance(selections, Mapping):
        raise ValueError("frozen selection lacks chosen/selections")
    label_map = {
        "base_k0": "base_k0",
        "asre": str(chosen["asre"]["label"]),
        "fresh_bc": str(chosen["fresh_bc"]["label"]),
        "fresh_stale": str(chosen["fresh_stale"]["label"]),
        "fresh_shre": str(chosen["fresh_shre"]["label"]),
        "legacy_bc": "legacy_bc_rse_frozen",
        "legacy_rse": "legacy_rse_frozen",
    }
    specs = [{"state": "anchor", "selection_label": "anchor", "transport_ids": []}]
    for state in TRANSPORT_STATES:
        label = label_map[state]
        specs.append({"state": state, "selection_label": label, "transport_ids": _ids_from_selection(selections, label)})
    if tuple(item["state"] for item in specs) != STATE_ALIASES:
        raise AssertionError("internal ASRE full-PPL state order mismatch")
    return specs


def load_candidate_union(base_candidates_path: Path, legacy_rse_candidate_bank: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    base_candidates = load_v1_candidates(base_candidates_path)
    candidates_by_id, replay_hashes = asre_selector.load_replay_candidate_union(base_candidates, legacy_rse_candidate_bank)
    return candidates_by_id, {
        "base_candidates": str(base_candidates_path),
        "base_candidates_sha256": bcrse.sha256_file(base_candidates_path),
        **replay_hashes,
        "candidate_union_count": len(candidates_by_id),
    }


def _dedup_specs(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for spec in specs:
        ids = list(spec["transport_ids"])
        key_payload = {"anchor": spec["state"] == "anchor", "ids": ids}
        key = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode()).hexdigest()
        if key not in groups:
            groups[key] = {"key": key, "representative": spec["state"], "transport_ids": ids, "states": []}
        groups[key]["states"].append(spec["state"])
    return list(groups.values())


def progress_binding(
    *,
    args: argparse.Namespace,
    checked: Mapping[str, Any],
    frozen: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
    candidate_receipt: Mapping[str, Any],
    input_shapes: Mapping[str, Sequence[int]],
    unique_groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "protocol_report_sha256": bcrse.sha256_file(Path(PROTOCOL_REPORT)),
        "selection_dir": str(args.selection_dir.resolve()),
        "confirmation_audit": str(args.confirmation_audit.resolve()),
        "confirmation_audit_sha256": checked["confirmation_audit_sha256"],
        "pair_gate": str(args.pair_gate.resolve()),
        "pair_gate_sha256": checked["pair_gate_sha256"],
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": checked["source_manifest_sha256"],
        "base_candidates": str(args.base_candidates.resolve()),
        "base_candidates_sha256": checked["base_candidates_sha256"],
        "legacy_rse_candidate_bank": str(args.legacy_rse_candidate_bank.resolve()),
        "legacy_rse_candidates_file": checked["legacy_rse_candidates_file"],
        "legacy_rse_candidates_sha256": checked["legacy_rse_candidates_sha256"],
        "full_inputs": str(args.full_inputs.resolve()),
        "full_inputs_sha256": checked["full_inputs_sha256"],
        "expected_full_inputs_sha256": EXPECTED_FULL_INPUTS_SHA256,
        "anchor": frozen["anchor"],
        "frozen_selection_sha256": checked["frozen_sha256"],
        "freeze_receipt_sha256": bcrse.sha256_file(args.selection_dir / "freeze_receipt.json"),
        "score_bank_sha256": frozen["score_bank_sha256"],
        "state_specs": [
            {
                "state": spec["state"],
                "selection_label": spec["selection_label"],
                "transport_ids": list(spec["transport_ids"]),
            }
            for spec in specs
        ],
        "candidate_receipt": dict(candidate_receipt),
        "input_shapes": {key: list(value) for key, value in input_shapes.items()},
        "dedup_groups": [dict(group) for group in unique_groups],
        **source_hashes(),
    }


def init_or_resume_progress(output: Path, binding: Mapping[str, Any]) -> dict[str, Any]:
    progress_path = _progress_path(output)
    if progress_path.exists():
        progress = read_json(progress_path)
        if progress.get("protocol") != PROTOCOL:
            raise ValueError("progress protocol mismatch")
        if progress.get("binding") != binding:
            raise ValueError("progress binding mismatch; refusing unsafe resume")
        completed = progress.get("completed_physical_results")
        if not isinstance(completed, Mapping):
            raise ValueError("progress completed results malformed")
        return progress
    progress = {
        "protocol": PROTOCOL,
        "status": "running",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "selection_inside": False,
        "candidate_materializations": 0,
        "checkpoint_exports": 0,
        "binding": dict(binding),
        "completed_physical_results": {},
    }
    atomic_write_json(progress_path, progress)
    return progress


def record_progress_result(
    output: Path,
    progress: dict[str, Any],
    *,
    group: Mapping[str, Any],
    result: Mapping[str, Any],
) -> None:
    completed = dict(progress.get("completed_physical_results", {}))
    completed[str(group["key"])] = {
        "representative": group["representative"],
        "states": list(group["states"]),
        "transport_ids": list(group["transport_ids"]),
        "result": dict(result),
        "completed_at": utc_now(),
    }
    progress["completed_physical_results"] = completed
    progress["updated_at"] = utc_now()
    progress["status"] = "running"
    atomic_write_json(_progress_path(output), progress)


def _evaluate_applied_state(
    *,
    model: torch.nn.Module,
    inputs: Mapping[str, torch.Tensor],
    device: torch.device,
    candidates_by_id: Mapping[str, Any],
    transport_ids: Sequence[str],
) -> dict[str, Any]:
    modules = bcrse.runtime_modules(model)
    infeatures = bcrse.module_infeatures(modules)
    transports = [candidates_by_id[item] for item in transport_ids]
    originals: dict[str, torch.Tensor] = {}
    apply_receipts: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        originals, apply_receipts = bcrse.apply_transport_selection(
            modules,
            transports,
            module_infeatures=infeatures,
        )
        ppl = evaluate_state(model, dict(inputs), device)
    finally:
        restore_receipt = bcrse.restore_transport_selection(modules, originals)
    if restore_receipt.get("verified_equal") is not True:
        raise RuntimeError("transport restore did not verify equality")
    return {
        "ppl": ppl,
        "apply_receipts": apply_receipts,
        "restore_receipt": restore_receipt,
        "elapsed_seconds": time.perf_counter() - started,
    }


def evaluate_full_ppl(args: argparse.Namespace) -> dict[str, Any]:
    if _final_path(args.output).exists():
        exc = FileExistsError(args.output)
        write_json(_failure_path(args.output), failure_payload("preflight", exc, output=args.output))
        raise exc
    if args.output.exists() and not _progress_path(args.output).is_file():
        exc = FileExistsError(args.output)
        write_json(_failure_path(args.output), failure_payload("preflight", exc, output=args.output))
        raise exc
    started = time.perf_counter()
    timings: dict[str, float] = {}
    phase = "preflight"
    progress: dict[str, Any] | None = None
    try:
        pre_started = time.perf_counter()
        checked = preflight(
            selection_dir=args.selection_dir,
            confirmation_audit=args.confirmation_audit,
            pair_gate_path=args.pair_gate,
            source_manifest=args.source_manifest,
            base_candidates=args.base_candidates,
            full_inputs=args.full_inputs,
            legacy_rse_candidate_bank=args.legacy_rse_candidate_bank,
        )
        timings["preflight"] = time.perf_counter() - pre_started

        frozen = checked["frozen"]
        specs = build_state_specs(frozen)
        phase = "load-candidates"
        cand_started = time.perf_counter()
        candidates_by_id, candidate_receipt = load_candidate_union(args.base_candidates, args.legacy_rse_candidate_bank)
        if candidate_receipt.get("legacy_rse_candidates_sha256") != checked["legacy_rse_candidates_sha256"]:
            raise ValueError("legacy RSE candidates hash changed after preflight")
        missing = sorted({item for spec in specs for item in spec["transport_ids"] if item not in candidates_by_id})
        if missing:
            raise ValueError(f"candidate union missing transport ids: {missing[:3]}")
        timings["candidate_load"] = time.perf_counter() - cand_started

        phase = "load-inputs"
        input_started = time.perf_counter()
        inputs = load_ppl_inputs(args.full_inputs)
        input_shapes = {name: list(tensor.shape) for name, tensor in inputs.items()}
        expected_shapes = {name: [segments, 2048] for name, segments in FULL_PPL_SEGMENTS.items()}
        if input_shapes != expected_shapes:
            raise ValueError(f"full PPL input shapes mismatch: {input_shapes}")
        timings["input_load"] = time.perf_counter() - input_started

        unique_groups = _dedup_specs(specs)
        binding = progress_binding(
            args=args,
            checked=checked,
            frozen=frozen,
            specs=specs,
            candidate_receipt=candidate_receipt,
            input_shapes=input_shapes,
            unique_groups=unique_groups,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        progress = init_or_resume_progress(args.output, binding)
        completed_progress = progress.get("completed_physical_results", {})
        if not isinstance(completed_progress, Mapping):
            raise ValueError("progress completed results malformed")

        phase = "model-load"
        model_started = time.perf_counter()
        device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
        reset_cuda_peak(device)
        model = bcrse.load_runtime_model(
            str(frozen["anchor"]),
            loader=args.loader,
            device=device,
            gptq_backend=args.gptq_backend,
        )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        timings["model_load"] = time.perf_counter() - model_started

        phase = "structure"
        structure_started = time.perf_counter()
        selection_labels = [spec["selection_label"] for spec in specs if spec["state"] != "anchor"]
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections=frozen["selections"],
            labels=selection_labels,
            candidates_by_id=candidates_by_id,
        )
        if not structure_ok:
            raise RuntimeError(f"ASRE full-PPL structure validation failed: {structure_receipts}")
        timings["structure"] = time.perf_counter() - structure_started
        preparation_peak = cuda_peak_bytes(device)

        reset_cuda_peak(device)

        phase = "ppl"
        physical_results: dict[str, dict[str, Any]] = {}
        for group in unique_groups:
            cached = completed_progress.get(group["key"])
            if isinstance(cached, Mapping) and cached.get("result") is not None:
                physical_results[group["key"]] = dict(cached["result"])
                continue
            if group["representative"] == "anchor":
                eval_started = time.perf_counter()
                result = {
                    "ppl": evaluate_state(model, dict(inputs), device),
                    "apply_receipts": [],
                    "restore_receipt": {"qweight_tensors_restored": 0, "verified_equal": True},
                    "elapsed_seconds": time.perf_counter() - eval_started,
                }
            else:
                result = _evaluate_applied_state(
                    model=model,
                    inputs=inputs,
                    device=device,
                    candidates_by_id=candidates_by_id,
                    transport_ids=group["transport_ids"],
                )
            physical_results[group["key"]] = result
            record_progress_result(args.output, progress, group=group, result=result)

        state_results: dict[str, Any] = {}
        key_by_state = {state: group["key"] for group in unique_groups for state in group["states"]}
        for spec in specs:
            key = key_by_state[spec["state"]]
            physical = physical_results[key]
            group = next(item for item in unique_groups if item["key"] == key)
            state_results[spec["state"]] = {
                "state": spec["state"],
                "selection_label": spec["selection_label"],
                "transport_ids": list(spec["transport_ids"]),
                "transport_count": len(spec["transport_ids"]),
                "code_edits": 2 * len(spec["transport_ids"]),
                "physical_eval_key": key,
                "deduplicated_from": group["representative"] if group["representative"] != spec["state"] else None,
                "deduplicated_states": list(group["states"]),
                "apply_receipts": physical["apply_receipts"],
                "restore_receipt": physical["restore_receipt"],
                "ppl": physical["ppl"],
                "elapsed_seconds": physical["elapsed_seconds"],
            }
        timings["ppl_replay"] = sum(item["elapsed_seconds"] for item in physical_results.values())

        segments_per_eval = sum(FULL_PPL_SEGMENTS.values())
        logical_states = len(specs)
        physical_states = len(unique_groups)
        counts = {
            "logical_states": logical_states,
            "physical_states": physical_states,
            "segments_per_eval": segments_per_eval,
            "logical_model_forwards": logical_states * segments_per_eval,
            "physical_model_forwards": physical_states * segments_per_eval,
            "candidate_materializations": 0,
            "checkpoint_exports": 0,
        }
        peak_allocated = 0
        peak_reserved = 0
        replay_peak = cuda_peak_bytes(device)
        peak_allocated = replay_peak["allocated_bytes"]
        peak_reserved = replay_peak["reserved_bytes"]
        timings["total"] = time.perf_counter() - started

        output = {
            "protocol": PROTOCOL,
            "created_at": utc_now(),
            "status": "complete",
            "selection_inside": False,
            "full_evaluation_allowed": True,
            "selection_dir": str(args.selection_dir),
            "confirmation_audit": str(args.confirmation_audit),
            "confirmation_audit_sha256": checked["confirmation_audit_sha256"],
            "pair_gate": str(args.pair_gate),
            "pair_gate_sha256": checked["pair_gate_sha256"],
            "source_manifest": str(args.source_manifest),
            "source_manifest_sha256": checked["source_manifest_sha256"],
            "base_candidates": str(args.base_candidates),
            "base_candidates_sha256": checked["base_candidates_sha256"],
            "legacy_rse_candidate_bank": str(args.legacy_rse_candidate_bank),
            "legacy_rse_candidates_file": checked["legacy_rse_candidates_file"],
            "legacy_rse_candidates_sha256": checked["legacy_rse_candidates_sha256"],
            "full_inputs": str(args.full_inputs),
            "full_inputs_sha256": checked["full_inputs_sha256"],
            "input_shapes": input_shapes,
            "anchor": frozen["anchor"],
            "frozen_selection_sha256": checked["frozen_sha256"],
            "freeze_receipt_sha256": bcrse.sha256_file(args.selection_dir / "freeze_receipt.json"),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "audit_input_receipt": checked["audit_input_receipt"],
            "candidate_receipt": candidate_receipt,
            "state_order": list(STATE_ALIASES),
            "chosen": frozen["chosen"],
            "state_results": state_results,
            "dedup_groups": unique_groups,
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "counts": counts,
            "timing_seconds": timings,
            "preparation_peak_cuda_allocated_bytes": preparation_peak["allocated_bytes"],
            "preparation_peak_cuda_reserved_bytes": preparation_peak["reserved_bytes"],
            "replay_peak_cuda_allocated_bytes": replay_peak["allocated_bytes"],
            "replay_peak_cuda_reserved_bytes": replay_peak["reserved_bytes"],
            "peak_cuda_allocated_bytes": peak_allocated,
            "peak_cuda_reserved_bytes": peak_reserved,
            **source_hashes(),
        }
        if progress is not None:
            progress["status"] = "complete"
            progress["updated_at"] = utc_now()
            atomic_write_json(_progress_path(args.output), progress)
        write_json(args.output / "ppl_evaluation.json", output)
        return output
    except Exception as exc:
        if progress is not None:
            progress["status"] = "failed"
            progress["failed_phase"] = phase
            progress["failure_error"] = str(exc)
            progress["updated_at"] = utc_now()
            atomic_write_json(_progress_path(args.output), progress)
        write_json(_failure_path(args.output), failure_payload(phase, exc, output=args.output))
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--confirmation-audit", type=Path, required=True)
    parser.add_argument("--pair-gate", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--legacy-rse-candidate-bank", type=Path, required=True)
    parser.add_argument("--full-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    parser.set_defaults(func=evaluate_full_ppl)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
