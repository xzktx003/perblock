"""Evaluate pre-registered FMCR PPL gates with paired segment evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from research_propagation.analyze_sfcp import action_comparison, compare_ppl, pareto_better
from research_propagation.probe_option_action_response import sha256_file


MAIN = "postwo_majorized_full_teacher"
CONTROLS = (
    "preo_full_teacher",
    "local_full_teacher",
    "postwo_majorized_sink_teacher",
)


def analyze(selection_dir: Path, ppl_summary_path: Path) -> dict[str, Any]:
    frozen_path = selection_dir / "frozen_selection.json"
    selection_summary_path = selection_dir / "summary.json"
    selection_audit_path = selection_dir / "audit.json"
    frozen = json.loads(frozen_path.read_text())
    selection_summary = json.loads(selection_summary_path.read_text())
    selection_audit = json.loads(selection_audit_path.read_text())
    ppl = json.loads(ppl_summary_path.read_text())
    frozen_hash = sha256_file(frozen_path)
    if ppl["protocol"]["frozen_selection_sha256"] != frozen_hash:
        raise ValueError("PPL summary frozen-selection hash mismatch")
    if selection_audit["frozen_selection_sha256"] != frozen_hash:
        raise ValueError("selection receipt frozen-selection hash mismatch")
    states = {
        "anchor": ppl["state_results"]["anchor"]["ppl"],
        **{
            alias: ppl["state_results"][unique]["ppl"]
            for alias, unique in ppl["aliases"].items()
        },
    }
    scalar = {
        name: {dataset: float(row[dataset]["perplexity"]) for dataset in ("wiki", "c4")}
        for name, row in states.items()
    }
    comparisons = {
        f"{MAIN}_vs_{other}": {
            dataset: compare_ppl(states[MAIN][dataset], states[other][dataset])
            for dataset in ("wiki", "c4")
        }
        for other in ("anchor", *CONTROLS)
    }
    pareto = {control: pareto_better(scalar[MAIN], scalar[control]) for control in CONTROLS}
    math_fields = (
        "construction_selected_score_matches_direct_surrogate",
        "audit_selected_score_matches_direct_surrogate",
        "construction_true_delta_le_surrogate",
        "audit_true_delta_le_surrogate",
    )
    math_gate = all(bool(selection_audit.get(field)) for field in math_fields)
    audit_objective = selection_summary["selected_objectives"]["audit"][MAIN]
    audit_gate = float(audit_objective["true"]) < 0 and float(audit_objective["surrogate"]) < 0
    quality_gate = scalar[MAIN]["wiki"] <= scalar["anchor"]["wiki"] * 1.01
    run_six = math_gate and audit_gate and quality_gate and all(pareto.values())
    return {
        "sources": {
            "selection": str(selection_dir),
            "frozen_selection_sha256": frozen_hash,
            "selection_summary_sha256": sha256_file(selection_summary_path),
            "selection_audit_sha256": sha256_file(selection_audit_path),
            "ppl_summary": str(ppl_summary_path),
            "ppl_summary_sha256": sha256_file(ppl_summary_path),
        },
        "scope": "descriptive paired normal intervals over fixed language segments; no seed ablation or model-level uncertainty",
        "ppl": scalar,
        "comparisons": comparisons,
        "action_comparisons": {
            f"{MAIN}_vs_{control}": action_comparison(frozen, MAIN, control)
            for control in CONTROLS
        },
        "gates": {
            "math_receipts": math_gate,
            "audit_true_and_surrogate_negative": audit_gate,
            "wiki_within_anchor_plus_1pct": quality_gate,
            **{f"pareto_vs_{name}": value for name, value in pareto.items()},
            "run_six_tasks": run_six,
            "run_sequential_exact_stage2": run_six,
        },
        "decision": "advance" if run_six else "stop_before_six_and_sequential_control",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--ppl-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.selection, args.ppl_summary)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
