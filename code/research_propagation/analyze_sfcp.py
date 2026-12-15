"""Audit SFCP gates and action differences without rerunning a model."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from research_propagation.analyze_code_atom_confirmation import paired_differences
from research_propagation.probe_option_action_response import module_layer, sha256_file


MAIN = "attention_sink_teacher"
CONTROLS = ("local_sink_teacher", "attention_position1_teacher")


def compare_ppl(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_rows, right_rows = left["segment_results"], right["segment_results"]
    identity = lambda rows: [(row["segment"], row["tokens"], row["input_sha256"]) for row in rows]
    if identity(left_rows) != identity(right_rows):
        raise ValueError("PPL segment identities differ")
    differences = [
        lhs["nll_sum"] / lhs["tokens"] - rhs["nll_sum"] / rhs["tokens"]
        for lhs, rhs in zip(left_rows, right_rows)
    ]
    result = paired_differences(differences)
    result["ppl_relative_change"] = math.expm1(result["mean"])
    result["ppl_relative_normal_approx_95_interval"] = [
        math.expm1(value) for value in result["normal_approx_95_interval"]
    ]
    return result


def pareto_better(main: dict[str, float], control: dict[str, float]) -> bool:
    return all(main[name] <= control[name] for name in ("wiki", "c4")) and any(
        main[name] < control[name] for name in ("wiki", "c4")
    )


def id_to_action(layout: list[dict[str, Any]]) -> dict[int, tuple[str, int, int]]:
    result: dict[int, tuple[str, int, int]] = {}
    for entry in layout:
        start = int(entry["start"])
        for offset, (index, direction) in enumerate(zip(entry["indices"], entry["directions"])):
            result[start + offset] = (str(entry["module"]), int(index), int(direction))
    return result


def action_comparison(frozen: dict[str, Any], left: str, right: str) -> dict[str, Any]:
    actions = id_to_action(frozen["layout"])
    left_actions = {actions[int(index)] for index in frozen["selections"][left]["global_ids"]}
    right_actions = {actions[int(index)] for index in frozen["selections"][right]["global_ids"]}
    left_coordinates = {(module, index): direction for module, index, direction in left_actions}
    right_coordinates = {(module, index): direction for module, index, direction in right_actions}
    shared_coordinates = set(left_coordinates) & set(right_coordinates)
    return {
        "identical_actions": len(left_actions & right_actions),
        "shared_coordinates": len(shared_coordinates),
        "opposite_directions": sum(
            left_coordinates[key] != right_coordinates[key] for key in shared_coordinates
        ),
        "left_only": len(left_actions - right_actions),
        "right_only": len(right_actions - left_actions),
        "left_layer_histogram": dict(sorted(Counter(module_layer(row[0]) for row in left_actions).items())),
        "right_layer_histogram": dict(sorted(Counter(module_layer(row[0]) for row in right_actions).items())),
    }


def analyze(selection_dir: Path, ppl_summary_path: Path) -> dict[str, Any]:
    frozen_path = selection_dir / "frozen_selection.json"
    selection_summary_path = selection_dir / "summary.json"
    audit_path = selection_dir / "audit.json"
    frozen = json.loads(frozen_path.read_text())
    selection_summary = json.loads(selection_summary_path.read_text())
    audit = json.loads(audit_path.read_text())
    ppl = json.loads(ppl_summary_path.read_text())
    if ppl["protocol"]["frozen_selection_sha256"] != sha256_file(frozen_path):
        raise ValueError("PPL run does not reference this frozen selection")
    if audit.get("frozen_selection_sha256") != sha256_file(frozen_path):
        raise ValueError("selection receipt hash mismatch")
    states = {
        "anchor": ppl["state_results"]["anchor"]["ppl"],
        **{
            alias: ppl["state_results"][unique]["ppl"]
            for alias, unique in ppl["aliases"].items()
        },
    }
    scalar_ppl = {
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
    main_audit_change = float(selection_summary["rule_objective_changes"]["audit"][MAIN])
    control_gates = {
        control: pareto_better(scalar_ppl[MAIN], scalar_ppl[control]) for control in CONTROLS
    }
    quality_gate = scalar_ppl[MAIN]["wiki"] <= 1.01 * scalar_ppl["anchor"]["wiki"]
    return {
        "sources": {
            "selection": str(selection_dir),
            "frozen_selection_sha256": sha256_file(frozen_path),
            "selection_summary_sha256": sha256_file(selection_summary_path),
            "selection_audit_sha256": sha256_file(audit_path),
            "ppl_summary": str(ppl_summary_path),
            "ppl_summary_sha256": sha256_file(ppl_summary_path),
        },
        "scope": "descriptive paired normal intervals over fixed language segments; no seed ablation or model-level uncertainty",
        "ppl": scalar_ppl,
        "comparisons": comparisons,
        "action_comparisons": {
            f"{MAIN}_vs_{control}": action_comparison(frozen, MAIN, control)
            for control in CONTROLS
        },
        "gates": {
            "phase_b_audit_objective_negative": main_audit_change < 0,
            "wiki_within_anchor_plus_1pct": quality_gate,
            "pareto_vs_local_sink_teacher": control_gates["local_sink_teacher"],
            "pareto_vs_attention_position1_teacher": control_gates["attention_position1_teacher"],
            "run_six_tasks": main_audit_change < 0 and quality_gate and all(control_gates.values()),
        },
        "decision": "advance_to_six_tasks" if main_audit_change < 0 and quality_gate and all(control_gates.values()) else "stop_before_six_tasks",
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
