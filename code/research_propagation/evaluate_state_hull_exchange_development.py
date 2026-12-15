"""Retrospective development evaluator for State-Hull RSE (SHRE).

This tool is explicitly non-confirmatory: it may replay the already-seen
BC-RSE audit24/25 split to explain failure modes, but it never reselects on
audit and it writes a separate development JSON result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates
from research_propagation.state_hull_exchange import state_hull_exchange_path


PROTOCOL = "state_hull_exchange_development"
SCOPE = "development retrospective; audit24/25 already seen, non-confirmatory"
PREFIX_K = (0, 1, 2, 4, 8, 16)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def state_hull_source_sha256() -> str | None:
    path = Path(__file__).with_name("state_hull_exchange.py")
    if not path.is_file():
        raise FileNotFoundError("state_hull_exchange.py is required")
    return bcrse.sha256_file(path)


def load_score_bank(selection_dir: Path, frozen: Mapping[str, Any]) -> dict[str, Any]:
    path = selection_dir / "score_bank.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    if frozen.get("score_bank_sha256") != bcrse.sha256_file(path):
        raise ValueError("score bank hash mismatch")
    bank = bcrse.read_json(path)
    for key in ("anchor_scores_by_id", "reached_scores_by_id"):
        if key not in bank or not isinstance(bank[key], Mapping):
            raise ValueError(f"score bank lacks {key}")
    return bank


def preflight_selection(selection_dir: Path, *, source_manifest: Path, base_candidates: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    frozen_path = selection_dir / "frozen_selection.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    frozen = bcrse.read_json(frozen_path)
    receipt = bcrse.read_json(receipt_path)
    frozen_hash = bcrse.sha256_file(frozen_path)
    if receipt.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("selection receipt hash mismatch")
    for key, value in bcrse.source_hashes().items():
        if frozen.get(key) != value:
            raise ValueError(f"{key} changed")
    if frozen.get("source_manifest_sha256") != bcrse.sha256_file(source_manifest):
        raise ValueError("source manifest hash changed")
    if frozen.get("base_candidates_sha256") != bcrse.sha256_file(base_candidates):
        raise ValueError("base candidates hash changed")
    bcrse.validate_frozen_artifact_hashes(frozen, selection_dir=selection_dir)
    scores = load_score_bank(selection_dir, frozen)
    return frozen, frozen_hash, scores


def selections_from_path(path: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        f"shre_k{k}": {
            "transport_ids": list(path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_k": k,
            "applied_exchanges": int(path["prefix_selections"][str(k)].get("applied_exchanges", min(k, len(path.get("exchange_history", []))))),
        }
        for k in PREFIX_K
    }


def choose_shre_k(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return bcrse.choose_best_k(rows, "shre")


def make_result_dir(root: Path | None, selection_dir: Path) -> Path:
    if root is None:
        root = Path("code/research_propagation/results")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = root / f"shre_development_{selection_dir.name}_{stamp}"
    if target.exists():
        raise FileExistsError(target)
    return target


def validate_replay_inputs(
    frozen: Mapping[str, Any],
    *,
    anchor: str,
    input_manifest: Path,
    calibration_inputs: Path,
    audit_inputs: Path,
) -> dict[str, Any]:
    """Validate all split commitments before model load or NLL replay."""

    checked = bcrse.validate_bcrse_input_manifest(input_manifest, anchor=anchor, verify_non_audit_files=True)
    if frozen.get("input_manifest_sha256") != bcrse.sha256_file(input_manifest):
        raise ValueError("input manifest hash changed")
    bcrse.validate_frozen_nonaudit_inputs(frozen, checked)
    bcrse.validate_supplied_split(checked, "calibration", calibration_inputs, verify_file_hash=True)
    calibration_ids = bcrse.load_two_segment_inputs(calibration_inputs)
    calibration_tensor_sha = bcrse.tensor_sha256(calibration_ids)
    if calibration_tensor_sha != checked["calibration"]["input_ids_tensor_sha256"]:
        raise ValueError("calibration tensor hash mismatch")

    bcrse.validate_supplied_split(checked, "audit", audit_inputs, verify_file_hash=True)
    audit_file_sha = bcrse.sha256_file(audit_inputs)
    expected_audit_sha = frozen.get("expected_audit_inputs_sha256", checked["audit"]["file_sha256"])
    if audit_file_sha != expected_audit_sha:
        raise ValueError("audit file hash differs from frozen commitment")
    audit_ids = bcrse.load_two_segment_inputs(audit_inputs)
    audit_tensor_sha = bcrse.tensor_sha256(audit_ids)
    expected_audit_tensor_sha = frozen.get("expected_audit_input_ids_tensor_sha256", checked["audit"]["input_ids_tensor_sha256"])
    if audit_tensor_sha != expected_audit_tensor_sha or audit_tensor_sha != checked["audit"]["input_ids_tensor_sha256"]:
        raise ValueError("audit tensor hash differs from input manifest commitment")
    return {
        "input_manifest": checked,
        "input_manifest_sha256": bcrse.sha256_file(input_manifest),
        "calibration_inputs_sha256": bcrse.sha256_file(calibration_inputs),
        "calibration_input_ids_tensor_sha256": calibration_tensor_sha,
        "audit_inputs_sha256": audit_file_sha,
        "audit_input_ids_tensor_sha256": audit_tensor_sha,
    }


def evaluate_development(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output = make_result_dir(args.output_root, args.selection_dir)
    frozen, frozen_hash, score_bank = preflight_selection(
        args.selection_dir,
        source_manifest=args.source_manifest,
        base_candidates=args.base_candidates,
    )
    if args.anchor != frozen["anchor"]:
        raise ValueError("anchor differs from frozen selection")
    replay_input_receipt = validate_replay_inputs(
        frozen,
        anchor=args.anchor,
        input_manifest=args.input_manifest,
        calibration_inputs=args.calibration_inputs,
        audit_inputs=args.audit_inputs,
    )
    candidates = load_v1_candidates(args.base_candidates)
    prior_candidates_path = Path(str(frozen["prior_rse_candidates"]))
    expected_prior_candidates_path = Path(str(frozen["prior_rse_selection"])) / "candidates.json"
    if prior_candidates_path.resolve() != expected_prior_candidates_path.resolve():
        raise ValueError("prior RSE candidates path must be prior_rse_selection/candidates.json")
    if bcrse.sha256_file(prior_candidates_path) != frozen["prior_rse_candidates_sha256"]:
        raise ValueError("prior RSE candidates hash changed")
    prior_candidates = bcrse.load_prior_rse_candidates(Path(str(frozen["prior_rse_selection"])))
    by_id = bcrse.merge_candidate_banks(candidates, prior_candidates)
    root_candidates = [candidate.to_root_candidate() for candidate in candidates]
    base_ids = frozen["selections"]["base_k0"]["transport_ids"]
    path_started = time.perf_counter()
    path = state_hull_exchange_path(
        root_candidates,
        base_ids=base_ids,
        anchor_scores_by_id=score_bank["anchor_scores_by_id"],
        base_scores_by_id=score_bank["reached_scores_by_id"],
        prefix_radii=PREFIX_K,
    )
    selections = {
        **selections_from_path(path),
        "base_k0": frozen["selections"]["base_k0"],
        "bc_rse_frozen": frozen["selections"][frozen["chosen_bc"]["label"]],
        "stale_bc_frozen": frozen["selections"][frozen["chosen_stale"]["label"]],
        "prior_rse_k16": frozen["selections"]["prior_rse_k16"],
    }
    path_seconds = time.perf_counter() - path_started
    device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
    model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    singleton_bank, singleton_receipt = bcrse.load_committed_singleton_bank(frozen, source_manifest=args.source_manifest)
    structure_labels = [label for label in selections if label not in ("anchor", "singleton")]
    structure_ok, structure_receipts = bcrse.validate_replay_structure(
        model=model,
        selections=selections,
        labels=structure_labels,
        candidates_by_id=by_id,
    )
    if not structure_ok:
        raise RuntimeError(f"SHRE replay structure validation failed before NLL replay: {structure_receipts}")
    calibration_labels = ["anchor", "base_k0", *(f"shre_k{k}" for k in PREFIX_K), "bc_rse_frozen", "stale_bc_frozen", "prior_rse_k16", "singleton"]
    calibration_rows = bcrse.evaluate_named_selections(
        "calibration",
        labels=calibration_labels,
        selections=selections,
        input_path=args.calibration_inputs,
        model=model,
        device=device,
        candidates_by_id=by_id,
        singleton_bank=singleton_bank,
    )
    chosen = choose_shre_k(calibration_rows)
    # Retrospective, already-seen audit: replay the chosen K only. Do not reselect.
    audit_access_unix = time.time()
    audit_label = chosen["label"]
    audit_labels = ["anchor", "base_k0", audit_label, "bc_rse_frozen", "stale_bc_frozen", "prior_rse_k16", "singleton"]
    audit_rows = bcrse.evaluate_named_selections(
        "audit",
        labels=audit_labels,
        selections=selections,
        input_path=args.audit_inputs,
        model=model,
        device=device,
        candidates_by_id=by_id,
        singleton_bank=singleton_bank,
    )
    counts = {
        "calibration_forwards": bcrse.dedup_physical_forwards(calibration_labels, selections),
        "audit_forwards": bcrse.dedup_physical_forwards(audit_labels, selections),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "candidate_materializations": 0,
        "checkpoint_exports": 0,
    }
    payload = {
        "protocol": PROTOCOL,
        "scope": SCOPE,
        "created_at": utc_now(),
        "selection_dir": str(args.selection_dir),
        "frozen_selection_sha256": frozen_hash,
        "bc_rse_orchestrator_source_sha256": bcrse.sha256_file(Path(bcrse.__file__)),
        "shre_evaluator_source_sha256": bcrse.sha256_file(Path(__file__)),
        "state_hull_exchange_source_sha256": state_hull_source_sha256(),
        "bc_rse_protocol_report": bcrse.PROTOCOL_REPORT,
        "bc_rse_protocol_report_sha256": bcrse.sha256_file(Path(bcrse.PROTOCOL_REPORT)),
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": bcrse.sha256_file(args.source_manifest),
        "input_manifest": str(args.input_manifest),
        "input_manifest_sha256": replay_input_receipt["input_manifest_sha256"],
        "input_manifest_payload": replay_input_receipt["input_manifest"],
        "base_candidates": str(args.base_candidates),
        "base_candidates_sha256": bcrse.sha256_file(args.base_candidates),
        "prior_rse_candidates": str(prior_candidates_path),
        "prior_rse_candidates_sha256": bcrse.sha256_file(prior_candidates_path),
        "score_bank_sha256": frozen["score_bank_sha256"],
        "singleton_receipt": singleton_receipt,
        "state_hull_path": path,
        "selections": selections,
        "structure_ok": structure_ok,
        "structure_receipts": structure_receipts,
        "calibration": calibration_rows,
        "chosen_shre": chosen,
        "audit24_25_seen_retrospective": True,
        "audit_access_unix": audit_access_unix,
        "calibration_inputs_sha256": replay_input_receipt["calibration_inputs_sha256"],
        "calibration_input_ids_tensor_sha256": replay_input_receipt["calibration_input_ids_tensor_sha256"],
        "audit_inputs_sha256": replay_input_receipt["audit_inputs_sha256"],
        "audit_input_ids_tensor_sha256": replay_input_receipt["audit_input_ids_tensor_sha256"],
        "audit_replayed_label": audit_label,
        "audit": audit_rows,
        "audit_reselection_performed": False,
        "counts": counts,
        "timing_seconds": {"path_cpu": path_seconds, "total": time.perf_counter() - started},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "development.json", payload)
    print(json.dumps({"output": str(output), "chosen_shre": chosen, "audit_seen_retrospective": True}, indent=2, sort_keys=True))
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--calibration-inputs", type=Path, required=True)
    parser.add_argument("--audit-inputs", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    parser.set_defaults(func=evaluate_development)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
