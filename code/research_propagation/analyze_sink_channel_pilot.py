"""Synthesize the frozen sink-channel pilot against matched code controls."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file

from research_propagation.paired_quality_intervals import (
    METRICS,
    bootstrap_binary_difference,
    interval,
    paired_differences,
)
from research_propagation.probe_option_action_response import sha256_file


def state_for_alias(summary: dict[str, Any], alias: str) -> dict[str, Any]:
    key = summary.get("aliases", {}).get(alias)
    if key not in summary.get("state_results", {}):
        raise ValueError(f"missing PPL state for alias {alias!r}")
    return summary["state_results"][key]


def selected_physical_tuples(frozen: dict[str, Any], layout: list[dict[str, Any]], rule: str) -> list[tuple[str, int, int]]:
    ids = [int(value) for value in frozen["selections"][rule]["global_ids"]]
    result = []
    for global_id in ids:
        for row in layout:
            if int(row["start"]) <= global_id < int(row["stop"]):
                offset = global_id - int(row["start"])
                result.append((str(row["module"]), int(row["indices"][offset]), int(row["directions"][offset])))
                break
        else:
            raise ValueError(f"global id outside layout: {global_id}")
    if len(result) != len(ids):
        raise ValueError("selected tuple count mismatch")
    return result


def load_sample_rows(root: Path, task: str) -> list[dict[str, Any]]:
    path = root / "samples" / f"{task}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_six(left: Path, right: Path, *, repeats: int, rng: np.random.Generator) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    draws, points = [], []
    for task, metric in METRICS.items():
        difference = paired_differences(load_sample_rows(left, task), load_sample_rows(right, task), metric)
        samples = bootstrap_binary_difference(difference, rng, repeats)
        draws.append(samples)
        points.append(float(difference.mean()))
        tasks[task] = {
            "n": len(difference),
            "difference_pp": 100 * float(difference.mean()),
            "ci95_pp": interval(100 * samples),
            "left_only_correct": int((difference == 1).sum()),
            "right_only_correct": int((difference == -1).sum()),
        }
    macro_draws = 100 * np.mean(draws, axis=0)
    return {"tasks": tasks, "macro": {"difference_pp": 100 * float(np.mean(points)), "ci95_pp": interval(macro_draws)}}


def paired_ppl(left: dict[str, Any], right: dict[str, Any], *, repeats: int, rng: np.random.Generator) -> dict[str, Any]:
    result = {}
    for dataset in ("wiki", "c4"):
        a, b = left["ppl"][dataset], right["ppl"][dataset]
        x, y = a["segment_results"], b["segment_results"]
        if len(x) != len(y) or not x:
            raise ValueError("PPL segments must be nonempty and matched")
        for lrow, rrow in zip(x, y):
            if any(lrow[key] != rrow[key] for key in ("segment", "tokens", "input_sha256")):
                raise ValueError("PPL segment identities differ")
        differences = np.asarray([(lrow["nll_sum"] - rrow["nll_sum"]) / lrow["tokens"] for lrow, rrow in zip(x, y)])
        samples = differences[rng.integers(0, len(differences), size=(repeats, len(differences)))].mean(axis=1)
        result[dataset] = {
            "left_ppl": float(a["perplexity"]), "right_ppl": float(b["perplexity"]),
            "left_minus_right_nll": float(differences.mean()), "ci95_nll": interval(samples),
            "left_relative_ppl_change_percent": float(100 * np.expm1(differences.mean())),
            "ci95_relative_ppl_percent": interval(100 * np.expm1(samples)),
        }
    return result


def primary_scores(path: Path) -> dict[str, Any]:
    data = json.loads((path / "six_tasks_full.json").read_text())
    return {
        "macro": float(data["macro_average_accuracy"]),
        "tasks": {task: float(row["primary_score"]) for task, row in data["task_metrics"].items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-selection", type=Path, required=True)
    parser.add_argument("--new-six", type=Path, required=True)
    parser.add_argument("--new-ppl", type=Path, required=True)
    parser.add_argument("--old-selection", type=Path, required=True)
    parser.add_argument("--old-responses", type=Path, required=True)
    parser.add_argument("--old-six", type=Path, required=True)
    parser.add_argument("--old-ppl", type=Path, required=True)
    parser.add_argument("--anchor-six", type=Path, required=True)
    parser.add_argument("--bitwidth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repeats < 100:
        raise ValueError("at least 100 bootstrap repetitions required")

    new_summary = json.loads((args.new_selection / "summary.json").read_text())
    new_frozen = json.loads((args.new_selection / "frozen_selection.json").read_text())
    old_selection_summary = json.loads((args.old_selection / "summary.json").read_text())
    old_frozen = json.loads((args.old_selection / "frozen_selection.json").read_text())
    old_response_summary = json.loads((args.old_responses / "summary.json").read_text())
    new_ppl_summary = json.loads((args.new_ppl / "summary.json").read_text())
    old_ppl_summary = json.loads((args.old_ppl / "summary.json").read_text())
    bitwidth = json.loads(args.bitwidth.read_text())

    new_state = state_for_alias(new_ppl_summary, "sink_channel_task_ce")
    old_state = state_for_alias(old_ppl_summary, "static")
    anchor_state = new_ppl_summary["state_results"]["anchor"]
    new_tuples = selected_physical_tuples(new_frozen, new_frozen["layout"], "sink_channel_task_ce")
    old_tuples = selected_physical_tuples(old_frozen, old_response_summary["layout"], "task_ce_gradient")

    channel_tensors = load_file(str(args.new_selection / "channel_stats.safetensors"), device="cpu")
    construction = channel_tensors["construction_score"].double()
    audit = channel_tensors["audit_score"].double()
    construction_rank = sorted(range(construction.numel()), key=lambda i: (-float(construction[i]), i))
    audit_rank = sorted(range(audit.numel()), key=lambda i: (-float(audit[i]), i))
    chosen = int(new_frozen["chosen_channel"])

    rng = np.random.default_rng(20260914)
    quality = {
        "new": primary_scores(args.new_six),
        "unrestricted_task_ce": primary_scores(args.old_six),
        "anchor": primary_scores(args.anchor_six),
        "new_vs_unrestricted_task_ce_paired": paired_six(args.new_six, args.old_six, repeats=args.repeats, rng=rng),
        "new_vs_anchor_paired": paired_six(args.new_six, args.anchor_six, repeats=args.repeats, rng=rng),
        "ppl_new_vs_unrestricted_task_ce": paired_ppl(new_state, old_state, repeats=args.repeats, rng=rng),
        "ppl_new_vs_anchor": paired_ppl(new_state, anchor_state, repeats=args.repeats, rng=rng),
    }
    new_seconds = float(new_summary["timing_seconds"]["total"])
    old_seconds = float(old_response_summary["timing_seconds"]["total"]) + float(old_selection_summary["timing_seconds"]["total"])
    result = {
        "protocol": {
            "repeats": args.repeats, "bootstrap_seed": 20260914,
            "interpretation": "exploratory paired document/segment bootstrap; no training-seed ablation; no multiplicity correction",
            "inputs_sha256": {
                key: sha256_file(path) for key, path in {
                    "new_frozen": args.new_selection / "frozen_selection.json",
                    "new_six": args.new_six / "six_tasks_full.json",
                    "new_ppl": args.new_ppl / "summary.json",
                    "old_frozen": args.old_selection / "frozen_selection.json",
                    "old_six": args.old_six / "six_tasks_full.json",
                    "old_ppl": args.old_ppl / "summary.json",
                    "anchor_six": args.anchor_six / "six_tasks_full.json",
                }.items()
            },
        },
        "quality": quality,
        "cost": {
            "new_selector_seconds": new_seconds,
            "implemented_unrestricted_task_ce_pipeline_seconds": old_seconds,
            "relative_reduction_percent": 100 * (1 - new_seconds / old_seconds),
            "new_candidate_checkpoints": int(new_summary["protocol"]["candidate_checkpoints"]),
            "new_candidate_evaluations": int(new_summary["protocol"]["evaluations"]),
        },
        "structure": {
            "chosen_channel": chosen, "construction_rank": construction_rank.index(chosen) + 1,
            "audit_rank": audit_rank.index(chosen) + 1,
            "top10_construction": construction_rank[:10], "top10_audit": audit_rank[:10],
            "top10_overlap": len(set(construction_rank[:10]) & set(audit_rank[:10])),
            "physical_overlap_with_unrestricted_task_ce": len(set(new_tuples) & set(old_tuples)),
            "new_layer_histogram": dict(sorted(Counter(int(name.split(".")[2]) for name, _index, _direction in new_tuples).items())),
        },
        "storage": {
            "effective_average_bits": float(bitwidth["algorithmic"]["effective_average_bits"]),
            "selected_existing_codes": len(new_tuples), "extra_runtime_parameters": 0,
            "note": "editing existing packed qcodes leaves payload element counts and effective average bitwidth unchanged",
        },
        "decision_scope": "single-model frozen pilot; effectiveness/cost evidence, not yet an ICLR-level novelty or cross-model claim",
    }
    args.output.mkdir(parents=True)
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"quality": {"new": quality["new"], "task_ce": quality["unrestricted_task_ce"],
                                   "new_vs_task_ce_macro": quality["new_vs_unrestricted_task_ce_paired"]["macro"]},
                      "cost": result["cost"], "structure": result["structure"], "storage": result["storage"]}, indent=2))


if __name__ == "__main__":
    main()
