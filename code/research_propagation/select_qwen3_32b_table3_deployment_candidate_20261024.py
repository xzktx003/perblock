#!/usr/bin/env python3
"""Select a Qwen3-32B deployment checkpoint using frozen CIRS evidence only.

The selection rule is fixed before reading quality metrics: maximize the number
of CIRS-accepted blocks, then keep the earliest configuration in the frozen
queue. Test-set PPL/accuracy values are never ranking inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key] = value
    return out


def queue_labels(queue_file: Path, dispatch_root: Path) -> list[str]:
    labels: list[str] = []
    for line in queue_file.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 3 or not fields[2].strip():
            continue
        marker = dispatch_root / f"{fields[2].strip()}.launched"
        if not marker.is_file():
            continue
        label = parse_kv(marker).get("label")
        if label:
            labels.append(label)
    return labels


def candidate_record(result_root: Path, label: str, order: int) -> dict[str, Any] | None:
    run_dir = result_root / label
    run_summary_path = run_dir / "run" / "result_summary.json"
    quality_summary_path = run_dir / "quality" / "result_summary.json"
    composition_path = run_dir / "quality" / "quality" / "final" / "composition_manifest.json"
    final_model = run_dir / "quality" / "quality" / "final" / "model"
    six_tasks_path = final_model.parent / "six_tasks_full.json"
    if not all(path.is_file() for path in (run_summary_path, quality_summary_path, composition_path, six_tasks_path)):
        return None

    run_summary = read_json(run_summary_path)
    composition = read_json(composition_path)
    quality = read_json(quality_summary_path)
    six_tasks = read_json(six_tasks_path)
    accepted = sorted(int(value) for value in run_summary.get("accepted_blocks", []))
    if not accepted or accepted != sorted(int(value) for value in composition.get("accepted_blocks", [])):
        return None
    if run_summary.get("selection_frozen_before_quality") is not True:
        return None
    if run_summary.get("quality_metrics_read") is not False or run_summary.get("heldout_or_test_read") is not False:
        return None
    if quality.get("status") != "complete":
        return None
    if six_tasks.get("complete") is not True or int(six_tasks.get("completed_tasks", 0)) != 6:
        return None
    if not (final_model / "config.json").is_file():
        return None
    return {
        "label": label,
        "order": order,
        "accepted_blocks": accepted,
        "accepted_block_count": len(accepted),
        "run_summary": str(run_summary_path),
        "quality_summary": str(quality_summary_path),
        "composition_manifest": str(composition_path),
        "model_path": str(final_model.resolve()),
        "effective_average_bits": float(quality["effective_average_bits"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--dispatch-root", type=Path, required=True)
    parser.add_argument("--queue-file", type=Path, required=True)
    parser.add_argument("--canary-label", required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--anchor-effective-bits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    labels = [args.canary_label, *queue_labels(args.queue_file, args.dispatch_root)]
    ordered_labels = list(dict.fromkeys(labels))
    candidates = [
        row for order, label in enumerate(ordered_labels)
        if (row := candidate_record(args.results_root, label, order)) is not None
    ]
    candidates.sort(key=lambda row: (-row["accepted_block_count"], row["order"], row["label"]))
    chosen = candidates[0] if candidates else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    anchor_bits = read_json(args.anchor_effective_bits)
    anchor_algorithm = anchor_bits.get("packed_checkpoint") or anchor_bits.get("algorithmic")
    if not isinstance(anchor_algorithm, dict) or "effective_average_bits" not in anchor_algorithm:
        raise ValueError("anchor effective-bitwidth audit is incomplete")
    anchor_spec = {
        "label": "Qwen3-32B AutoRound W3G128 anchor",
        "path": str(args.anchor.resolve()),
        "accepted_blocks": [],
        "representation": "packed",
        "comparison_group": "table3_qwen3_32b",
        "effective_bitwidth": float(anchor_algorithm["effective_average_bits"]),
        "model": "Qwen3-32B",
        "method": "AutoRound anchor",
    }
    specs = [anchor_spec]
    if chosen:
        specs.append({
            "label": f"Qwen3-32B SPCR ({chosen['label']})",
            "path": chosen["model_path"],
            "accepted_blocks": chosen["accepted_blocks"],
            "representation": "packed",
            "comparison_group": "table3_qwen3_32b",
            "effective_bitwidth": chosen["effective_average_bits"],
            "model": "Qwen3-32B",
            "method": "fused SPCR",
        })

    selection = {
        "status": "selected" if chosen else "anchor_only_no_complete_accepted_candidate",
        "selection_rule": "maximize CIRS-accepted block count; break ties by the frozen queue order (canary first)",
        "selection_inputs": ["CIRS accepted-block set", "frozen queue order"],
        "quality_metrics_used_for_selection": False,
        "test_metrics_used_for_selection": False,
        "eligible_candidates": candidates,
        "selected_candidate": chosen,
        "table3_anchor_spec": anchor_spec,
        "model_specs_path": str((args.output_dir / "model_specs.json").resolve()),
    }
    (args.output_dir / "model_specs.json").write_text(
        json.dumps(specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": selection["status"], "selected": chosen, "specs": len(specs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
