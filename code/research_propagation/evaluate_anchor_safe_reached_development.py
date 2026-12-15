"""Retrospective development evaluator for Anchor-Safe Reached Exchange.

ASRE is explicitly non-confirmatory here: calibration22/23 selects only the
ASRE prefix radius, while the already-seen audit24/25 split is replayed once
for the frozen chosen prefix and fixed controls.  No audit reselection is
performed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from research_propagation import evaluate_state_hull_exchange_development as shredev
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.anchor_safe_reached_exchange import anchor_safe_reached_exchange_path
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates


PROTOCOL = "anchor_safe_reached_exchange_development"
PROTOCOL_REPORT = "report/anchor_safe_reached_exchange_development_protocol_20260915-023633.md"
SCOPE = "development retrospective; audit24/25 already seen, non-confirmatory"
PREFIX_K = (0, 1, 2, 4, 8, 16)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def asre_source_sha256() -> str:
    path = Path(__file__).with_name("anchor_safe_reached_exchange.py")
    if not path.is_file():
        raise FileNotFoundError("anchor_safe_reached_exchange.py is required")
    return bcrse.sha256_file(path)


def source_hashes() -> dict[str, str]:
    return {
        "asre_development_evaluator_source_sha256": bcrse.sha256_file(Path(__file__)),
        "asre_core_source_sha256": asre_source_sha256(),
        "shre_development_evaluator_source_sha256": bcrse.sha256_file(Path(shredev.__file__)),
        "bc_rse_orchestrator_source_sha256": bcrse.sha256_file(Path(bcrse.__file__)),
        "asre_protocol_report_sha256": bcrse.sha256_file(Path(PROTOCOL_REPORT)),
        "bc_rse_protocol_report_sha256": bcrse.sha256_file(Path(bcrse.PROTOCOL_REPORT)),
    }


def selections_from_path(path: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        f"asre_k{k}": {
            "transport_ids": list(path["prefix_selections"][str(k)]["transport_ids"]),
            "requested_k": k,
            "applied_exchanges": int(
                path["prefix_selections"][str(k)].get("applied_exchanges", min(k, len(path.get("exchange_history", []))))
            ),
        }
        for k in PREFIX_K
    }


def choose_asre_k(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return bcrse.choose_best_k(rows, "asre")


def make_result_dir(root: Path | None, selection_dir: Path) -> Path:
    if root is None:
        root = Path("code/research_propagation/results")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = root / f"asre_development_{selection_dir.name}_{stamp}"
    if target.exists():
        raise FileExistsError(target)
    return target


def load_shre_development(path: Path, *, frozen: Mapping[str, Any], frozen_hash: str, selection_dir: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = bcrse.read_json(path)
    if payload.get("protocol") != shredev.PROTOCOL:
        raise ValueError("SHRE development protocol mismatch")
    if Path(str(payload.get("selection_dir", ""))).resolve() != selection_dir.resolve():
        raise ValueError("SHRE development selection_dir mismatch")
    expected = {
        "frozen_selection_sha256": frozen_hash,
        "source_manifest_sha256": frozen["source_manifest_sha256"],
        "input_manifest_sha256": frozen["input_manifest_sha256"],
        "base_candidates_sha256": frozen["base_candidates_sha256"],
        "score_bank_sha256": frozen["score_bank_sha256"],
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"SHRE development {key} mismatch")
    chosen = payload.get("chosen_shre")
    selections = payload.get("selections")
    if not isinstance(chosen, Mapping) or not isinstance(selections, Mapping):
        raise ValueError("SHRE development lacks chosen selection")
    label = str(chosen.get("label", ""))
    if label not in selections:
        raise ValueError("SHRE development chosen label missing from selections")
    ids = list(selections[label].get("transport_ids", []))
    if len(ids) != bcrse.DEFAULT_BUDGET_TRANSPORTS or len(set(ids)) != bcrse.DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError("SHRE development chosen selection must contain 128 unique transports")
    return {
        "path": str(path),
        "sha256": bcrse.sha256_file(path),
        "payload": payload,
        "chosen_label": label,
        "selection": {"transport_ids": ids, "source_label": label},
    }


def load_candidates_for_search_and_replay(frozen: Mapping[str, Any], base_candidates: Path) -> tuple[list[Any], dict[str, Any], dict[str, str]]:
    candidates = load_v1_candidates(base_candidates)
    prior_candidates_path = Path(str(frozen["prior_rse_candidates"]))
    expected_prior_candidates_path = Path(str(frozen["prior_rse_selection"])) / "candidates.json"
    if prior_candidates_path.resolve() != expected_prior_candidates_path.resolve():
        raise ValueError("prior RSE candidates path must be prior_rse_selection/candidates.json")
    if bcrse.sha256_file(prior_candidates_path) != frozen["prior_rse_candidates_sha256"]:
        raise ValueError("prior RSE candidates hash changed")
    prior_candidates = bcrse.load_prior_rse_candidates(Path(str(frozen["prior_rse_selection"])))
    merged = bcrse.merge_candidate_banks(candidates, prior_candidates)
    hashes = {
        "base_candidates_sha256": bcrse.sha256_file(base_candidates),
        "prior_rse_candidates": str(prior_candidates_path),
        "prior_rse_candidates_sha256": bcrse.sha256_file(prior_candidates_path),
    }
    return candidates, merged, hashes


def evaluate_development(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output = make_result_dir(args.output_root, args.selection_dir)
    frozen, frozen_hash, score_bank = shredev.preflight_selection(
        args.selection_dir,
        source_manifest=args.source_manifest,
        base_candidates=args.base_candidates,
    )
    if args.anchor != frozen["anchor"]:
        raise ValueError("anchor differs from frozen selection")
    replay_input_receipt = shredev.validate_replay_inputs(
        frozen,
        anchor=args.anchor,
        input_manifest=args.input_manifest,
        calibration_inputs=args.calibration_inputs,
        audit_inputs=args.audit_inputs,
    )
    shre = load_shre_development(
        args.shre_development,
        frozen=frozen,
        frozen_hash=frozen_hash,
        selection_dir=args.selection_dir,
    )
    candidates, candidates_by_id, candidate_hashes = load_candidates_for_search_and_replay(frozen, args.base_candidates)
    root_candidates = [candidate.to_root_candidate() for candidate in candidates]
    base_ids = frozen["selections"]["base_k0"]["transport_ids"]
    path_started = time.perf_counter()
    asre_path = anchor_safe_reached_exchange_path(
        root_candidates,
        base_ids=base_ids,
        anchor_scores_by_id=score_bank["anchor_scores_by_id"],
        base_scores_by_id=score_bank["reached_scores_by_id"],
        prefix_radii=PREFIX_K,
    )
    path_seconds = time.perf_counter() - path_started
    selections = {
        **selections_from_path(asre_path),
        "base_k0": frozen["selections"]["base_k0"],
        "bc_rse_frozen": frozen["selections"][frozen["chosen_bc"]["label"]],
        "stale_bc_frozen": frozen["selections"][frozen["chosen_stale"]["label"]],
        "shre_frozen": shre["selection"],
        "prior_rse_k16": frozen["selections"]["prior_rse_k16"],
    }

    device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
    model = bcrse.load_runtime_model(args.anchor, loader=args.loader, device=device, gptq_backend=args.gptq_backend)
    singleton_bank, singleton_receipt = bcrse.load_committed_singleton_bank(frozen, source_manifest=args.source_manifest)
    structure_labels = [label for label in selections if label not in ("anchor", "singleton")]
    structure_ok, structure_receipts = bcrse.validate_replay_structure(
        model=model,
        selections=selections,
        labels=structure_labels,
        candidates_by_id=candidates_by_id,
    )
    if not structure_ok:
        raise RuntimeError(f"ASRE replay structure validation failed before NLL replay: {structure_receipts}")

    calibration_labels = [
        "anchor",
        "base_k0",
        *(f"asre_k{k}" for k in PREFIX_K),
        "bc_rse_frozen",
        "stale_bc_frozen",
        "shre_frozen",
        "prior_rse_k16",
        "singleton",
    ]
    calibration_rows = bcrse.evaluate_named_selections(
        "calibration",
        labels=calibration_labels,
        selections=selections,
        input_path=args.calibration_inputs,
        model=model,
        device=device,
        candidates_by_id=candidates_by_id,
        singleton_bank=singleton_bank,
    )
    chosen = choose_asre_k(calibration_rows)

    audit_access_unix = time.time()
    audit_label = chosen["label"]
    audit_labels = [
        "anchor",
        "base_k0",
        audit_label,
        "bc_rse_frozen",
        "stale_bc_frozen",
        "shre_frozen",
        "prior_rse_k16",
        "singleton",
    ]
    audit_rows = bcrse.evaluate_named_selections(
        "audit",
        labels=audit_labels,
        selections=selections,
        input_path=args.audit_inputs,
        model=model,
        device=device,
        candidates_by_id=candidates_by_id,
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
        "protocol_report": PROTOCOL_REPORT,
        "scope": SCOPE,
        "created_at": utc_now(),
        "selection_dir": str(args.selection_dir),
        "frozen_selection_sha256": frozen_hash,
        **source_hashes(),
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": bcrse.sha256_file(args.source_manifest),
        "input_manifest": str(args.input_manifest),
        "input_manifest_sha256": replay_input_receipt["input_manifest_sha256"],
        "input_manifest_payload": replay_input_receipt["input_manifest"],
        "base_candidates": str(args.base_candidates),
        **candidate_hashes,
        "score_bank_sha256": frozen["score_bank_sha256"],
        "shre_development": shre["path"],
        "shre_development_sha256": shre["sha256"],
        "shre_chosen_label": shre["chosen_label"],
        "singleton_receipt": singleton_receipt,
        "asre_path": asre_path,
        "selections": selections,
        "structure_ok": structure_ok,
        "structure_receipts": structure_receipts,
        "calibration": calibration_rows,
        "chosen_asre": chosen,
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
    print(json.dumps({"output": str(output), "chosen_asre": chosen, "audit_seen_retrospective": True}, indent=2, sort_keys=True))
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
    parser.add_argument("--shre-development", type=Path, required=True)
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
