"""Direct-record-budget retrospective for CIRO-V2 development routing.

The primary comparison gives CIRO, uniform-module, and proposal-first routes
the same 128 materialized records.  A uniform-module 512-record route is
reported only as a four-times-larger support upper bound.  This is a CPU-only
retrospective over an already materialized development universe, not a model
quality evaluation or full-root result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping

from research_propagation.evaluate_ciro_materialized_retrospective import (
    LAYER_PATTERN,
    PROTOCOL as SOURCE_PROTOCOL,
    candidate_rank_key,
    extract_references,
    json_sha256,
    read_json,
    reference_metrics,
    row_oracles,
    selected_metrics,
    sha256_file,
    uniform_module_bank,
)


PROTOCOL = "ciro_direct_record_budget_retrospective_v1"


def _proposal_direct(candidates: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def key(row: Mapping[str, Any]) -> tuple[float, str]:
        score = float(row["proposal_score"])
        if not math.isfinite(score):
            raise ValueError("proposal_score must be finite")
        return (score, str(row["id"]))

    bank = [dict(row) for row in sorted(candidates, key=key)[:budget]]
    return bank, row_oracles(bank)[:budget]


def _route_payload(
    rows: list[dict[str, Any]],
    *,
    references: Mapping[str, list[str]],
    layer_count: int,
    persistent_records: int,
    budget: int,
) -> dict[str, Any]:
    return {
        **selected_metrics(rows, layer_count=layer_count),
        "reference_overlap": reference_metrics(rows, references),
        "persistent_materialized_records": persistent_records,
        "exact_budget_filled": len(rows) == budget,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_paths = {
        "candidates": Path(args.candidates),
        "aqct_summary": Path(args.aqct_summary),
        "asre_selection": Path(args.asre_selection),
        "scst_result": Path(args.scst_result),
    }
    raw = read_json(source_paths["candidates"])
    candidates = raw.get("candidates") if isinstance(raw, Mapping) else None
    if not isinstance(candidates, list):
        raise ValueError("candidate artifact must contain candidates list")
    candidates = [dict(row) for row in candidates]
    roots = row_oracles(candidates)
    budget = int(args.budget)
    upper_records = int(args.upper_records)
    if budget <= 0 or upper_records < budget or len(roots) < upper_records:
        raise ValueError("invalid budget/upper-record capacity")
    robust = roots[:budget]
    _uniform_bank, uniform = uniform_module_bank(roots, retain=budget, budget=budget)
    proposal_bank, proposal = _proposal_direct(candidates, budget)
    _upper_bank, uniform_upper = uniform_module_bank(roots, retain=upper_records, budget=budget)
    references = extract_references(
        read_json(source_paths["aqct_summary"]),
        read_json(source_paths["asre_selection"]),
        read_json(source_paths["scst_result"]),
    )
    max_layer = max(int(LAYER_PATTERN.search(str(row["module"])).group(1)) for row in candidates)
    layer_count = max_layer + 1
    routes = {
        "ciro_direct": _route_payload(
            robust,
            references=references,
            layer_count=layer_count,
            persistent_records=budget,
            budget=budget,
        ),
        "uniform_direct": _route_payload(
            uniform,
            references=references,
            layer_count=layer_count,
            persistent_records=budget,
            budget=budget,
        ),
        "proposal_direct": _route_payload(
            proposal,
            references=references,
            layer_count=layer_count,
            persistent_records=len(proposal_bank),
            budget=budget,
        ),
        "uniform_4x_upper": _route_payload(
            uniform_upper,
            references=references,
            layer_count=layer_count,
            persistent_records=upper_records,
            budget=budget,
        ),
    }
    ciro_u = float(routes["ciro_direct"]["U"])
    uniform_u = float(routes["uniform_direct"]["U"])
    upper_u = float(routes["uniform_4x_upper"]["U"])
    gates = {
        "ciro_exact_budget": routes["ciro_direct"]["exact_budget_filled"],
        "uniform_exact_budget": routes["uniform_direct"]["exact_budget_filled"],
        "ciro_U_strictly_better_than_uniform_direct": ciro_u < uniform_u,
        "ciro_recovers_full_pex_linear_base": (
            routes["ciro_direct"]["reference_overlap"]["pex_linear_base"]["overlap_count"] == budget
        ),
        "proposal_direct_underfill_recorded": not routes["proposal_direct"]["exact_budget_filled"],
        "ciro_matches_uniform_4x_U": ciro_u == upper_u,
        "ciro_matches_uniform_4x_ids": routes["ciro_direct"]["ids"] == routes["uniform_4x_upper"]["ids"],
    }
    passed = all(bool(value) for value in gates.values())
    return {
        "protocol": PROTOCOL,
        "source_protocol": SOURCE_PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "gates": gates,
        "budget": budget,
        "upper_records": upper_records,
        "scope": "existing_materialized_development_universe_only",
        "not_a_full_root_oracle_result": True,
        "not_a_model_quality_result": True,
        "hidden_audit_accessed": False,
        "routes": routes,
        "candidate_count": len(candidates),
        "strict_safe_row_oracle_count": len(roots),
        "references": {label: {"count": len(ids), "ids_sha256": json_sha256(ids)} for label, ids in references.items()},
        "sources": {label: {"path": str(path), "sha256": sha256_file(path)} for label, path in source_paths.items()},
        "source_sha256": sha256_file(Path(__file__)),
    }


def write_result(output_dir: Path, result: Mapping[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "result.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--aqct-summary", required=True)
    parser.add_argument("--asre-selection", required=True)
    parser.add_argument("--scst-result", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--upper-records", type=int, default=512)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    path = write_result(Path(args.output_dir), result)
    print(json.dumps({"output": str(path), "passed": result["passed"], "protocol": PROTOCOL}, sort_keys=True))


if __name__ == "__main__":
    main()
