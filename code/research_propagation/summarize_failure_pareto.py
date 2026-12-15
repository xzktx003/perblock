#!/usr/bin/env python3
"""Summarize completed RAUBA runs into a failure-rate/Pareto audit table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


RUNS = [
    {
        "model": "Qwen3-8B",
        "budget": "B1",
        "run": "code/research_propagation/results/rcca_budget_curve_qwen3_8b_fixed_b1_20260928-1745/run/result_summary.json",
        "wiki": 11.0913460,
        "c4": 16.6558448,
        "macro": 0.6880311,
    },
    {
        "model": "Qwen3-8B",
        "budget": "B2",
        "run": "code/research_propagation/results/rcca_budget_curve_qwen3_8b_fixed_b2_20260928-1810/run/result_summary.json",
        "wiki": 11.0913460,
        "c4": 16.6558448,
        "macro": 0.6880311,
    },
    {
        "model": "Qwen3-8B",
        "budget": "B3",
        "run": "code/research_propagation/results/rcca_fixed_budget3_conservative_qwen3_8b_20260928-1930/run/result_summary.json",
        "wiki": 11.0913460,
        "c4": 16.6558448,
        "macro": 0.6880311,
    },
    {
        "model": "Qwen3-8B",
        "budget": "B4",
        "run": "code/research_propagation/results/rcca_budget_curve_qwen3_8b_fixed_b4_20260928-1840/run/result_summary.json",
        "wiki": 11.070567261317183,
        "c4": 16.779258389615297,
        "macro": 0.6872425343592939,
    },
    {
        "model": "Qwen3-14B",
        "budget": "B1",
        "run": "code/research_propagation/results/rcca_budget_curve_qwen3_14b_fixed_b1_20260928-1745/run/result_summary.json",
        "wiki": 9.623706706252301,
        "c4": 14.955713734227215,
        "macro": 0.7208479041012913,
    },
    {
        "model": "Qwen3-14B",
        "budget": "B2",
        "run": "code/research_propagation/results/rcca_budget_curve_qwen3_14b_fixed_b2_20260928-1810/run/result_summary.json",
        "wiki": 9.597706818738818,
        "c4": 14.929850737146865,
        "macro": 0.7208870961942367,
    },
    {
        "model": "Qwen3-14B",
        "budget": "B3",
        "run": "code/research_propagation/results/rcca_fixed_budget3_conservative_qwen3_14b_20260928-2100/run/result_summary.json",
        "wiki": 9.597706818738818,
        "c4": 14.929850737146865,
        "macro": 0.7208870961942367,
    },
    {
        "model": "Qwen3-4B-Instruct-2507",
        "budget": "legacy-adapter-B4",
        "run": "code/research_propagation/results/rauba_legacy_adapter_qwen3_4b_20260928/fixed_budget4_retry/run/result_summary.json",
        "wiki": 12.097689350693779,
        "c4": 18.773556543685814,
        "macro": 0.6513022443463189,
    },
    {
        "model": "Llama-3.1-8B",
        "budget": "B3",
        "run": "code/research_propagation/results/rauba_llama31_8b_current_afs_cba_20260928/fixed_budget3/run/result_summary.json",
        "wiki": 8.683537809359045,
        "c4": 14.13790342991182,
        "macro": 0.6270049502941952,
    },
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_candidates = 0
    accepted_candidates = 0
    rejected_candidates = 0
    undecided_candidates = 0
    fallback_runs = 0
    for spec in RUNS:
        path = ROOT / spec["run"]
        payload = _load(path)
        cost = payload.get("cost", {})
        traces = payload.get("candidate_level_traces", [])
        run_accepted = 0
        run_rejected = 0
        run_undecided = 0
        for trace in traces:
            total_candidates += 1
            steps = trace.get("steps", [])
            final = steps[-1] if steps else {}
            decision = final.get("candidate_level_decision", final.get("decision"))
            if decision == "accept":
                run_accepted += 1
                accepted_candidates += 1
            elif decision == "reject":
                run_rejected += 1
                rejected_candidates += 1
            else:
                run_undecided += 1
                undecided_candidates += 1
        materialized = payload.get("materialized_blocks") or []
        fallback = not materialized
        fallback_runs += int(fallback)
        rows.append(
            {
                "model": spec["model"],
                "budget": spec["budget"],
                "candidate_constructions": int(cost.get("candidate_constructions", 0)),
                "validation_fold_scores": int(cost.get("validation_fold_scores", 0)),
                "candidate_construction_seconds": float(cost.get("candidate_construction_seconds", 0.0)),
                "elapsed_seconds": float(cost.get("elapsed_seconds", 0.0)),
                "accepted_blocks": payload.get("accepted_blocks", []),
                "materialized_blocks": materialized,
                "fallback_to_anchor": fallback,
                "candidate_accept_count": run_accepted,
                "candidate_reject_count": run_rejected,
                "candidate_undecided_count": run_undecided,
                "wikitext2_ppl": spec["wiki"],
                "c4_ppl": spec["c4"],
                "six_task_macro": spec["macro"],
            }
        )
    return {
        "method": "RAUBA-failure-rate-pareto-audit-v1",
        "selection_metrics_read_after_freeze": True,
        "seed_ablation": False,
        "runs": rows,
        "aggregate": {
            "run_count": len(rows),
            "fallback_run_count": fallback_runs,
            "fallback_run_rate": fallback_runs / len(rows),
            "candidate_count": total_candidates,
            "candidate_accept_count": accepted_candidates,
            "candidate_reject_count": rejected_candidates,
            "candidate_undecided_count": undecided_candidates,
            "candidate_reject_rate": rejected_candidates / total_candidates if total_candidates else 0.0,
        },
        "interpretation": (
            "This is a frozen-artifact audit, not a new selection policy. "
            "PPL and task values are joined only after selection summaries are read."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "code/research_propagation/results/failure_pareto_summary_20260928.json",
    )
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
