"""Retrospective DSST small-bank evaluator.

This is a CPU-only development evaluator for
``report/dsst_small_bank_retrospective_protocol_20260915-134936.md``.  It does
not load a model, access audit tensors, create checkpoints, or modify frozen
artifacts.  It replays ASRE on candidate sub-banks derived from an existing
frozen ASRE confirmation score bank.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from research_propagation import select_anchor_safe_reached_confirmation_aqct as confirmation
from research_propagation.anchor_safe_reached_exchange import anchor_safe_reached_exchange_path
from research_propagation.root_lattice_code_transport import TransportCandidate
from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.state_safe_transport_synthesis import build_compact_transport_bank


PROTOCOL = "dsst_small_bank_retrospective"
PROTOCOL_REPORT = "report/dsst_small_bank_retrospective_protocol_20260915-134936.md"
H_GRID = (128, 256, 512, 1024, 2048)
RANK_CONTROLS = ("reached_first", "anchor_first", "base_mean", "proposal")
MAX_EXCHANGES = 16
TARGET_BUDGET = 128


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return confirmation.bcrse.sha256_file(path)


def source_hashes() -> dict[str, str]:
    base = Path(__file__).with_name
    return {
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
        "evaluator_source_sha256": sha256_file(Path(__file__)),
        "confirmation_selector_source_sha256": sha256_file(Path(confirmation.__file__)),
        "asre_core_source_sha256": sha256_file(base("anchor_safe_reached_exchange.py")),
        "rse_core_source_sha256": sha256_file(base("reached_state_exchange.py")),
    }


def _candidate_rows(payload: Mapping[str, Any], path: Path) -> list[Mapping[str, Any]]:
    for key in ("candidates", "fresh_candidates"):
        rows = payload.get(key)
        if isinstance(rows, list):
            if not rows:
                raise ValueError(f"{path} contains no {key}")
            return rows
    raise ValueError(f"{path} must contain candidates or fresh_candidates")


def load_packed_candidates(path: Path) -> list[PackedTransport]:
    payload = read_json(path)
    return [PackedTransport.from_dict(row) for row in _candidate_rows(payload, path)]


def _geometry_signature(candidate: PackedTransport) -> tuple[Any, ...]:
    return (
        candidate.module,
        candidate.row,
        candidate.group,
        candidate.receiver_col,
        candidate.supplier_col,
        candidate.receiver_direction,
        candidate.supplier_direction,
    )


def merge_candidate_banks(
    base_candidates: Sequence[PackedTransport],
    legacy_candidates: Sequence[PackedTransport],
) -> tuple[dict[str, PackedTransport], dict[str, Any]]:
    merged: dict[str, PackedTransport] = {}
    duplicate_same_geometry = 0
    for rows in (base_candidates, legacy_candidates):
        for candidate in rows:
            existing = merged.get(candidate.id)
            if existing is None:
                merged[candidate.id] = candidate
                continue
            if _geometry_signature(existing) != _geometry_signature(candidate):
                raise ValueError(f"candidate id {candidate.id!r} has conflicting geometry across banks")
            duplicate_same_geometry += 1
    return merged, {
        "base_candidate_count": len(base_candidates),
        "legacy_candidate_count": len(legacy_candidates),
        "union_candidate_count": len(merged),
        "duplicate_same_geometry_count": duplicate_same_geometry,
    }


def packed_to_core(candidate: PackedTransport) -> TransportCandidate:
    return candidate.to_root_candidate()


def load_score_bank(selection_dir: Path, frozen: Mapping[str, Any]) -> dict[str, Any]:
    path = selection_dir / "score_bank.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != frozen.get("score_bank_sha256"):
        raise ValueError("score_bank hash mismatch")
    payload = read_json(path)
    if not isinstance(payload.get("anchor_scores_by_id"), Mapping):
        raise ValueError("score_bank missing anchor_scores_by_id")
    if isinstance(payload.get("base_scores_by_id"), Mapping):
        base_key = "base_scores_by_id"
    elif isinstance(payload.get("reached_scores_by_id"), Mapping):
        base_key = "reached_scores_by_id"
    else:
        raise ValueError("score_bank missing base_scores_by_id/reached_scores_by_id")
    return {
        "anchor_scores_by_id": dict(payload["anchor_scores_by_id"]),
        "base_scores_by_id": dict(payload[base_key]),
        "base_score_key": base_key,
        "raw_protocol": payload.get("protocol"),
    }


def validate_inputs(
    *,
    selection_dir: Path,
    base_candidates: Path,
    legacy_candidates: Path,
) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, Any], dict[str, PackedTransport], dict[str, Any]]:
    frozen, frozen_sha, receipt = confirmation.load_confirmation_frozen(selection_dir)
    if sha256_file(base_candidates) != frozen.get("base_candidates_sha256"):
        raise ValueError("base candidates hash mismatch")
    if str(frozen.get("base_candidates", "")) and Path(str(frozen["base_candidates"])).resolve() != base_candidates.resolve():
        raise ValueError("base candidates path mismatch")
    if sha256_file(legacy_candidates) != frozen.get("legacy_rse_candidates_sha256"):
        raise ValueError("legacy RSE candidates hash mismatch")
    if str(frozen.get("legacy_rse_candidates", "")) and Path(str(frozen["legacy_rse_candidates"])).resolve() != legacy_candidates.resolve():
        raise ValueError("legacy RSE candidates path mismatch")
    score_bank = load_score_bank(selection_dir, frozen)
    selections = frozen.get("selections")
    if not isinstance(selections, Mapping):
        raise ValueError("frozen selection missing selections")
    if "base_k0" not in selections or "asre_k16" not in selections:
        raise ValueError("frozen selection must contain base_k0 and asre_k16")
    chosen = frozen.get("chosen", {}).get("asre", {})
    if chosen.get("label") != "asre_k16" or int(chosen.get("k", -1)) != MAX_EXCHANGES:
        raise ValueError("frozen chosen ASRE must be asre_k16 for DSST retrospective")
    base_rows = load_packed_candidates(base_candidates)
    legacy_rows = load_packed_candidates(legacy_candidates)
    candidates_by_id, merge_receipt = merge_candidate_banks(base_rows, legacy_rows)
    base_ids = [str(item) for item in selections["base_k0"]["transport_ids"]]
    frozen_asre_ids = [str(item) for item in selections["asre_k16"]["transport_ids"]]
    if len(base_ids) != TARGET_BUDGET or len(frozen_asre_ids) != TARGET_BUDGET:
        raise ValueError("base_k0 and asre_k16 must each contain 128 transports")
    missing = [
        candidate_id
        for candidate_id in set(base_ids).union(frozen_asre_ids)
        if candidate_id not in candidates_by_id
        or candidate_id not in score_bank["anchor_scores_by_id"]
        or candidate_id not in score_bank["base_scores_by_id"]
    ]
    if missing:
        raise ValueError(f"frozen selection ids missing candidates or scores: {missing[:3]}")
    return frozen, frozen_sha, receipt, score_bank, candidates_by_id, merge_receipt


def scored_candidates(
    candidates_by_id: Mapping[str, PackedTransport],
    score_bank: Mapping[str, Any],
) -> tuple[dict[str, PackedTransport], dict[str, Any]]:
    anchor_scores = score_bank["anchor_scores_by_id"]
    base_scores = score_bank["base_scores_by_id"]
    scored = {
        candidate_id: candidate
        for candidate_id, candidate in candidates_by_id.items()
        if candidate_id in anchor_scores and candidate_id in base_scores
    }
    return scored, {
        "scored_candidate_count": len(scored),
        "unscored_candidate_count": len(candidates_by_id) - len(scored),
    }


def run_asre(
    candidates: Sequence[TransportCandidate],
    *,
    base_ids: Sequence[str],
    score_bank: Mapping[str, Any],
) -> tuple[dict[str, Any], float]:
    start = time.perf_counter()
    path = anchor_safe_reached_exchange_path(
        list(candidates),
        base_ids=base_ids,
        anchor_scores_by_id=score_bank["anchor_scores_by_id"],
        base_scores_by_id=score_bank["base_scores_by_id"],
        max_exchanges=MAX_EXCHANGES,
        prefix_radii=(0, 16),
    )
    return path, time.perf_counter() - start


def selection_stats(
    path: Mapping[str, Any],
    *,
    base_ids: Sequence[str],
    frozen_asre_ids: Sequence[str],
) -> dict[str, Any]:
    final_ids = [str(item) for item in path["final_transport_ids"]]
    base_set = set(base_ids)
    frozen_set = set(frozen_asre_ids)
    final_set = set(final_ids)
    frozen_additions = frozen_set - base_set
    final_additions = final_set - base_set
    addition_recall = 1.0 if not frozen_additions else len(final_additions & frozen_additions) / len(frozen_additions)
    return {
        "exchange_count": len(path.get("exchange_history", [])),
        "stopped_reason": path.get("stopped_reason"),
        "final_transport_ids": final_ids,
        "final_overlap_with_frozen_asre": len(final_set & frozen_set),
        "final_jaccard_with_frozen_asre": len(final_set & frozen_set) / len(final_set | frozen_set),
        "addition_recall": addition_recall,
        "frozen_addition_count": len(frozen_additions),
        "recovered_frozen_addition_count": len(final_additions & frozen_additions),
        "new_addition_count": len(final_additions),
        "surrogate_sums": path["final_asre_score_sums"],
    }


def _all_sums_strictly_lower_than_base(row: Mapping[str, Any], base_sums: Mapping[str, Any]) -> bool:
    return all(float(after) < float(before) for before, after in zip(base_sums["flat"], row["surrogate_sums"]["flat"]))


def core_candidates(candidates_by_id: Mapping[str, PackedTransport]) -> list[TransportCandidate]:
    return [packed_to_core(candidate) for candidate in candidates_by_id.values()]


def proposal_scores_by_id(candidates_by_id: Mapping[str, PackedTransport]) -> dict[str, float]:
    return {candidate_id: float(candidate.proposal_score) for candidate_id, candidate in candidates_by_id.items()}


def compact_candidates_from_core(payload: Mapping[str, Any]) -> list[TransportCandidate]:
    return [TransportCandidate.from_dict(row) for row in payload["compact_candidates"]]


def evaluate_retrospective(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    frozen, frozen_sha, receipt, score_bank, candidates_by_id, merge_receipt = validate_inputs(
        selection_dir=args.selection_dir,
        base_candidates=args.base_candidates,
        legacy_candidates=args.legacy_candidates,
    )
    scored, score_receipt = scored_candidates(candidates_by_id, score_bank)
    base_ids = [str(item) for item in frozen["selections"]["base_k0"]["transport_ids"]]
    frozen_asre_ids = [str(item) for item in frozen["selections"]["asre_k16"]["transport_ids"]]
    scored_core = core_candidates(scored)
    scored_proposal_scores = proposal_scores_by_id(scored)
    base_sums_path, base_sums_seconds = run_asre(
        [packed_to_core(scored[candidate_id]) for candidate_id in base_ids],
        base_ids=base_ids,
        score_bank=score_bank,
    )
    base_k0_sums = base_sums_path["final_asre_score_sums"]

    base_candidate_scored = {
        candidate.id: candidate
        for candidate in load_packed_candidates(args.base_candidates)
        if candidate.id in score_bank["anchor_scores_by_id"] and candidate.id in score_bank["base_scores_by_id"]
    }
    base_only_path, base_only_seconds = run_asre(core_candidates(base_candidate_scored), base_ids=base_ids, score_bank=score_bank)
    full_path, full_seconds = run_asre(scored_core, base_ids=base_ids, score_bank=score_bank)
    base_only_stats = selection_stats(base_only_path, base_ids=base_ids, frozen_asre_ids=frozen_asre_ids)
    full_stats = selection_stats(full_path, base_ids=base_ids, frozen_asre_ids=frozen_asre_ids)
    base_only_reproduces = set(base_only_stats["final_transport_ids"]) == set(frozen_asre_ids)
    full_reproduces = set(full_stats["final_transport_ids"]) == set(frozen_asre_ids)

    rows: dict[str, dict[str, Any]] = {}
    for control in RANK_CONTROLS:
        for h in H_GRID:
            compact = build_compact_transport_bank(
                scored_core,
                anchor_scores_by_id=score_bank["anchor_scores_by_id"],
                base_scores_by_id=score_bank["base_scores_by_id"],
                base_ids=base_ids,
                top_h=h,
                policy=control,
                proposal_scores_by_id=scored_proposal_scores,
            )
            compact_core_candidates = compact_candidates_from_core(compact)
            path, seconds = run_asre(compact_core_candidates, base_ids=base_ids, score_bank=score_bank)
            stats = selection_stats(path, base_ids=base_ids, frozen_asre_ids=frozen_asre_ids)
            stats.update(
                {
                    "rank_control": control,
                    "h": int(h),
                    "bank_candidate_count": len(compact_core_candidates),
                    "nonbase_bank_candidate_count": len(compact_core_candidates) - len(base_ids),
                    "cpu_seconds": seconds,
                    "candidate_reduction_vs_base_bank": 1.0
                    - (len(compact_core_candidates) / max(1, merge_receipt["base_candidate_count"])),
                    "surrogate_sums_strictly_lower_than_base_k0": _all_sums_strictly_lower_than_base(stats, base_k0_sums),
                    "structure_ok": len(stats["final_transport_ids"]) == TARGET_BUDGET
                    and len(set(stats["final_transport_ids"])) == TARGET_BUDGET,
                    "compact_bank_receipt": compact["receipt"],
                    "compact_bank_diagnostics": compact.get("diagnostics", {}),
                }
            )
            rows[f"{control}_h{h}"] = stats

    gates = retrospective_gates(rows, base_only_reproduces=base_only_reproduces, full_reproduces=full_reproduces)
    payload = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": utc_now(),
        "scope": "retrospective_development_cpu_only_seen_frozen_scores",
        "selection_dir": str(args.selection_dir),
        "frozen_selection_sha256": frozen_sha,
        "freeze_receipt_sha256": sha256_file(args.selection_dir / "freeze_receipt.json"),
        "score_bank_sha256": frozen["score_bank_sha256"],
        "base_candidates": str(args.base_candidates),
        "base_candidates_sha256": sha256_file(args.base_candidates),
        "legacy_candidates": str(args.legacy_candidates),
        "legacy_candidates_sha256": sha256_file(args.legacy_candidates),
        "source_hashes": source_hashes(),
        "input_binding": {
            "source_manifest": frozen.get("source_manifest"),
            "source_manifest_sha256": frozen.get("source_manifest_sha256"),
            "input_manifest": frozen.get("input_manifest"),
            "input_manifest_sha256": frozen.get("input_manifest_sha256"),
            "audit_accessed": False,
        },
        "frozen_binding": {
            "chosen_asre": frozen["chosen"]["asre"],
            "base_k0_count": len(base_ids),
            "frozen_asre_k16_count": len(frozen_asre_ids),
            "receipt_protocol": receipt.get("protocol"),
        },
        "score_bank": {
            "base_score_key": score_bank["base_score_key"],
            "raw_protocol": score_bank["raw_protocol"],
            **score_receipt,
        },
        "candidate_bank": merge_receipt,
        "reference_replay": {
            "base_k0_surrogate_sums": base_k0_sums,
            "base_k0_cpu_seconds": base_sums_seconds,
            "base_only": {**base_only_stats, "cpu_seconds": base_only_seconds, "reproduces_frozen_asre_k16": base_only_reproduces},
            "full_scored_union": {**full_stats, "cpu_seconds": full_seconds, "reproduces_frozen_asre_k16": full_reproduces},
            "legacy_bank_required_for_frozen_reproduction": (not base_only_reproduces) and full_reproduces,
            "legacy_bank_changes_reference_selection": set(base_only_stats["final_transport_ids"]) != set(full_stats["final_transport_ids"]),
        },
        "h_grid": list(H_GRID),
        "rank_controls": list(RANK_CONTROLS),
        "rows": rows,
        "gates": gates,
        "counts": {
            "candidate_materializations": 0,
            "checkpoint_exports": 0,
            "model_loads": 0,
            "gpu_forwards": 0,
        },
    }
    write_json(args.output, payload)
    return payload


def retrospective_gates(
    rows: Mapping[str, Mapping[str, Any]],
    *,
    base_only_reproduces: bool,
    full_reproduces: bool,
) -> dict[str, Any]:
    reached_by_h = {h: rows[f"reached_first_h{h}"] for h in H_GRID}
    proposal_by_h = {h: rows[f"proposal_h{h}"] for h in H_GRID}
    eligible = []
    for h, row in reached_by_h.items():
        eligible_row = (
            h <= 1024
            and int(row["exchange_count"]) == MAX_EXCHANGES
            and int(row["final_overlap_with_frozen_asre"]) >= 124
            and row["surrogate_sums_strictly_lower_than_base_k0"] is True
            and float(row["candidate_reduction_vs_base_bank"]) >= 0.90
        )
        if eligible_row:
            eligible.append(h)
    best_h = min(eligible) if eligible else None
    proposal_comparison: dict[str, Any] | None = None
    if best_h is not None:
        reached = reached_by_h[best_h]
        proposal = proposal_by_h[best_h]
        proposal_comparison = {
            "h": best_h,
            "reached_overlap": reached["final_overlap_with_frozen_asre"],
            "proposal_overlap": proposal["final_overlap_with_frozen_asre"],
            "reached_addition_recall": reached["addition_recall"],
            "proposal_addition_recall": proposal["addition_recall"],
            "reached_not_worse_than_proposal": (
                int(reached["final_overlap_with_frozen_asre"]) >= int(proposal["final_overlap_with_frozen_asre"])
                and float(reached["addition_recall"]) >= float(proposal["addition_recall"])
            ),
            "reached_strictly_better_than_proposal": (
                int(reached["final_overlap_with_frozen_asre"]) > int(proposal["final_overlap_with_frozen_asre"])
                or float(reached["addition_recall"]) > float(proposal["addition_recall"])
            ),
        }
    checks = {
        "base_only_reproduces_frozen_asre": bool(base_only_reproduces),
        "full_scored_union_reproduces_frozen_asre": bool(full_reproduces),
        "reached_first_common_h_le_1024_candidate_exists": best_h is not None,
        "reached_first_at_h_not_worse_than_proposal": bool(
            proposal_comparison and proposal_comparison["reached_not_worse_than_proposal"]
        ),
    }
    return {
        "passed_single_model_development_components": all(checks.values()),
        "checks": checks,
        "best_reached_first_h_le_1024": best_h,
        "proposal_comparison_at_best_h": proposal_comparison,
        "note": "The protocol's final development threshold is cross-model; this single-model evaluator records per-model components.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--legacy-candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path under code/research_propagation/results")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = evaluate_retrospective(args)
    print(json.dumps({"output": str(args.output), "gates": payload["gates"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
