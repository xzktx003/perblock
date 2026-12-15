"""CPU-only CIRO motivation retrospective over existing development artifacts.

This evaluator does not claim that the implicit full-root oracle has already
run.  It asks a narrower question: inside the previously materialized AQCT
candidate universe, does robust per-row routing recover the strong PEX support,
and does it beat proposal-first or uniform-module routing under a matched bank?
No model, CUDA device, calibration split, or hidden audit tensor is opened.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


PROTOCOL = "ciro_materialized_development_retrospective_v1"
MODULE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=False)
    (path / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def candidate_rank_key(row: Mapping[str, Any]) -> tuple[float, float, str]:
    folds = row.get("fold_linear")
    if not isinstance(folds, Sequence) or isinstance(folds, (str, bytes)) or len(folds) != 2:
        raise ValueError("every candidate must have exactly two fold_linear values")
    left, right = float(folds[0]), float(folds[1])
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("fold_linear values must be finite")
    return (max(left, right), (left + right) / 2.0, str(row["id"]))


def strict_safe(row: Mapping[str, Any]) -> bool:
    folds = row["fold_linear"]
    return float(folds[0]) < 0.0 and float(folds[1]) < 0.0


def row_key(row: Mapping[str, Any]) -> tuple[str, int]:
    return (str(row["module"]), int(row["row"]))


def module_suffix(module: str) -> str:
    matches = [suffix for suffix in MODULE_SUFFIXES if module.endswith(f".{suffix}") or module == suffix]
    if len(matches) != 1:
        raise ValueError(f"unsupported or ambiguous module suffix: {module}")
    return matches[0]


def row_oracles(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, int], dict[str, Any]] = {}
    ids: set[str] = set()
    for raw in candidates:
        row = dict(raw)
        candidate_id = str(row["id"])
        if candidate_id in ids:
            raise ValueError(f"duplicate candidate id: {candidate_id}")
        ids.add(candidate_id)
        candidate_rank_key(row)
        if not strict_safe(row):
            continue
        key = row_key(row)
        previous = best.get(key)
        if previous is None or candidate_rank_key(row) < candidate_rank_key(previous):
            best[key] = row
    return sorted(best.values(), key=candidate_rank_key)


def proposal_first_bank(
    candidates: Sequence[Mapping[str, Any]],
    *,
    retain: int,
    budget: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def proposal_key(row: Mapping[str, Any]) -> tuple[float, str]:
        value = float(row["proposal_score"])
        if not math.isfinite(value):
            raise ValueError("proposal_score must be finite")
        return (value, str(row["id"]))

    bank = [dict(row) for row in sorted(candidates, key=proposal_key)[:retain]]
    selected = row_oracles(bank)[:budget]
    if len(selected) != budget:
        raise ValueError("proposal-first bank cannot fill the strict-safe exact budget")
    return bank, selected


def uniform_module_bank(
    roots: Sequence[Mapping[str, Any]],
    *,
    retain: int,
    budget: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for root in roots:
        suffix = module_suffix(str(root["module"]))
        by_type.setdefault(suffix, []).append(dict(root))
    types = sorted(by_type)
    if not types:
        raise ValueError("uniform-module control has no module types")
    quota, remainder = divmod(retain, len(types))
    bank: list[dict[str, Any]] = []
    kept: set[str] = set()
    for index, suffix in enumerate(types):
        local_cap = quota + (1 if index < remainder else 0)
        for root in sorted(by_type[suffix], key=candidate_rank_key)[:local_cap]:
            bank.append(root)
            kept.add(str(root["id"]))
    if len(bank) < retain:
        for root in sorted(roots, key=candidate_rank_key):
            if str(root["id"]) in kept:
                continue
            bank.append(dict(root))
            kept.add(str(root["id"]))
            if len(bank) == retain:
                break
    bank = sorted(bank, key=candidate_rank_key)
    selected = bank[:budget]
    if len(selected) != budget:
        raise ValueError("uniform-module bank cannot fill the strict-safe exact budget")
    return bank, selected


def selected_metrics(rows: Sequence[Mapping[str, Any]], *, layer_count: int) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "ids": [],
            "ids_sha256": json_sha256([]),
            "module_counts": {},
            "layer_band_counts": {},
            "fold_sums": [0.0, 0.0],
            "R": 0.0,
            "U": 0.0,
        }
    ids = [str(row["id"]) for row in rows]
    module_counts = Counter(module_suffix(str(row["module"])) for row in rows)
    band_counts: Counter[str] = Counter()
    for row in rows:
        match = LAYER_PATTERN.search(str(row["module"]))
        if match is None:
            raise ValueError(f"cannot parse layer from {row['module']}")
        layer = int(match.group(1))
        third = min(2, (3 * layer) // layer_count)
        band_counts[("early", "mid", "late")[third]] += 1
    fold0 = sum(float(row["fold_linear"][0]) for row in rows)
    fold1 = sum(float(row["fold_linear"][1]) for row in rows)
    return {
        "count": len(rows),
        "ids": ids,
        "ids_sha256": json_sha256(ids),
        "module_counts": dict(sorted(module_counts.items())),
        "layer_band_counts": dict(sorted(band_counts.items())),
        "fold_sums": [fold0, fold1],
        "R": max(fold0, fold1),
        "U": sum(max(float(row["fold_linear"][0]), float(row["fold_linear"][1])) for row in rows),
    }


def reference_metrics(selected: Sequence[Mapping[str, Any]], references: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    selected_ids = {str(row["id"]) for row in selected}
    result: dict[str, Any] = {}
    for label, raw_ids in references.items():
        ids = {str(item) for item in raw_ids}
        overlap = sorted(selected_ids.intersection(ids))
        result[label] = {
            "reference_count": len(ids),
            "overlap_count": len(overlap),
            "recall": len(overlap) / len(ids) if ids else None,
            "overlap_ids_sha256": json_sha256(overlap),
        }
    return result


def extract_references(aqct_summary: Mapping[str, Any], asre: Mapping[str, Any], scst: Mapping[str, Any]) -> dict[str, list[str]]:
    selected = aqct_summary.get("selected")
    if not isinstance(selected, Mapping) or not isinstance(selected.get("linear"), Sequence):
        raise ValueError("AQCT summary missing selected.linear")
    chosen = asre.get("chosen", {}).get("asre", {})
    label = str(chosen.get("label", ""))
    selection = asre.get("selections", {}).get(label, {})
    if not label or not isinstance(selection, Mapping):
        raise ValueError("ASRE selection missing chosen asre label")
    return {
        "pex_linear_base": [str(item) for item in selected["linear"]],
        "old_asre": [str(item) for item in selection.get("transport_ids", [])],
        "scst_cold_base": [str(item) for item in scst.get("cold_core_result", {}).get("selected_ids", [])],
        "scst_cold_asre": [str(item) for item in scst.get("asre_path", {}).get("final_transport_ids", [])],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    sources = {
        "candidates": Path(args.candidates),
        "aqct_summary": Path(args.aqct_summary),
        "asre_selection": Path(args.asre_selection),
        "scst_result": Path(args.scst_result),
    }
    payload = read_json(sources["candidates"])
    candidates = payload.get("candidates") if isinstance(payload, Mapping) else None
    if not isinstance(candidates, list):
        raise ValueError("candidate artifact must contain a candidates list")
    roots = row_oracles(candidates)
    if len(roots) < args.retain or args.retain < args.budget:
        raise ValueError("row-oracle universe cannot fill retain/budget")
    robust_bank = roots[: args.retain]
    robust_selected = robust_bank[: args.budget]
    proposal_bank, proposal_selected = proposal_first_bank(candidates, retain=args.retain, budget=args.budget)
    uniform_bank, uniform_selected = uniform_module_bank(roots, retain=args.retain, budget=args.budget)
    references = extract_references(
        read_json(sources["aqct_summary"]),
        read_json(sources["asre_selection"]),
        read_json(sources["scst_result"]),
    )
    max_layer = max(int(LAYER_PATTERN.search(str(row["module"])).group(1)) for row in candidates)
    layer_count = max_layer + 1
    routes = {
        "robust_row_oracle_top_b": robust_selected,
        "robust_row_oracle_bank": robust_bank,
        "uniform_module_top_b": uniform_selected,
        "uniform_module_bank": uniform_bank,
        "proposal_first_top_b": proposal_selected,
        "proposal_first_bank": proposal_bank,
    }
    route_results = {
        label: {
            **selected_metrics(rows, layer_count=layer_count),
            "reference_overlap": reference_metrics(rows, references),
        }
        for label, rows in routes.items()
    }
    delta_signs = Counter(
        "zero" if float(row["receiver_delta_bf16"]) == 0.0 else "positive" if float(row["receiver_delta_bf16"]) > 0 else "negative"
        for row in candidates
    )
    exact_zero_count = sum(
        float(row["receiver_delta_bf16"]) + float(row["supplier_delta_bf16"]) == 0.0 for row in candidates
    )
    return {
        "protocol": PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "existing_materialized_development_universe_only",
        "not_a_full_root_oracle_result": True,
        "hidden_audit_accessed": False,
        "budget": int(args.budget),
        "retain": int(args.retain),
        "candidate_count": len(candidates),
        "strict_safe_row_oracle_count": len(roots),
        "layer_count": layer_count,
        "receiver_delta_sign_counts": dict(sorted(delta_signs.items())),
        "exact_zero_transport_count": exact_zero_count,
        "references": {label: {"count": len(ids), "ids_sha256": json_sha256(list(ids))} for label, ids in references.items()},
        "routes": route_results,
        "sources": {
            label: {"path": str(path), "sha256": sha256_file(path)} for label, path in sources.items()
        },
        "source_sha256": sha256_file(Path(__file__)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--aqct-summary", required=True)
    parser.add_argument("--asre-selection", required=True)
    parser.add_argument("--scst-result", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--retain", type=int, default=512)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    result = run(args)
    write_json(output_dir, result)
    print(json.dumps({"output": str(output_dir / "result.json"), "protocol": PROTOCOL}, sort_keys=True))


if __name__ == "__main__":
    main()
