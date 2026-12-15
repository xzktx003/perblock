#!/usr/bin/env python3
"""Score a frozen candidate-free Qwen3-14B routing pilot against historical TCAP labels.

This is retrospective analysis only: the target TCAP labels were already exposed
in prior development reports. It does not train or materialize quantized blocks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def resolved(path: str) -> str:
    return str(Path(path).resolve())


def validate_alignment(features: dict[str, Any], labels: dict[str, Any], controls: dict[str, Any]) -> list[int]:
    for field in ("source", "anchor"):
        if resolved(features[field]) != resolved(labels[field]):
            raise ValueError(f"feature/label {field} mismatch")
        if resolved(features[field]) != resolved(controls[field]):
            raise ValueError(f"feature/control {field} mismatch")
    if features.get("dataset") != "wikitext-2-raw-v1:train":
        raise ValueError("unexpected feature dataset")
    if int(features.get("seqlen", -1)) != 2048 or int(features.get("segments", -1)) != 4:
        raise ValueError("expected four 2048-token train segments")
    feature_records = features.get("records", [])
    label_records = labels.get("records", [])
    if len(feature_records) != 4 or len(label_records) != 4:
        raise ValueError("expected four feature and label records")
    feature_hashes = [row["input_sha256"] for row in feature_records]
    label_hashes = [row["task_input_sha256"] for row in label_records]
    control_hashes = controls.get("task_context_input_hashes", [])
    if feature_hashes != label_hashes or feature_hashes != control_hashes:
        raise ValueError("feature, label, and control input hashes do not match")
    feature_rows = features.get("summary", [])
    label_rows = labels.get("summary", [])
    control_rows = controls.get("summary", [])
    block_sets = [{int(row["block"]) for row in rows} for rows in (feature_rows, label_rows, control_rows)]
    if not block_sets or any(block_set != block_sets[0] for block_set in block_sets[1:]):
        raise ValueError("feature/label/control block universes differ")
    blocks = sorted(block_sets[0])
    if blocks != list(range(len(blocks))):
        raise ValueError("block IDs must be contiguous and zero based")
    for rows in (feature_rows, label_rows, control_rows):
        for row in rows:
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    finite(value, key)
    return blocks


def rank(rows: list[dict[str, Any]], field: str, *, descending: bool) -> list[int]:
    by_block = {int(row["block"]): row for row in rows}
    return sorted(
        by_block,
        key=lambda block: (
            -finite(by_block[block][field], field) if descending else finite(by_block[block][field], field),
            block,
        ),
    )


def summarize_route(
    name: str,
    ordering: list[int],
    labels: dict[int, dict[str, Any]],
    *,
    budget: int,
    official_positive_blocks: set[int],
    mean_positive_blocks: set[int],
    oracle_top: set[int],
) -> dict[str, Any]:
    selected = ordering[:budget]
    score_sum = sum(float(labels[block]["acquisition_score"]) for block in selected)
    mean_gain_sum = sum(float(labels[block]["mean_nll_gain"]) for block in selected)
    return {
        "method": name,
        "selected_blocks": selected,
        "official_strict_positive_selected": len(set(selected) & official_positive_blocks),
        "official_strict_positive_total": len(official_positive_blocks),
        "official_strict_positive_recall": (
            len(set(selected) & official_positive_blocks) / len(official_positive_blocks)
            if official_positive_blocks
            else None
        ),
        "raw_mean_gain_positive_selected": len(set(selected) & mean_positive_blocks),
        "selected_acquisition_score_sum": score_sum,
        "selected_mean_nll_gain_sum": mean_gain_sum,
        "overlap_with_tcap_oracle_top_k": len(set(selected) & oracle_top),
    }


def evaluate(
    features: dict[str, Any],
    labels_json: dict[str, Any],
    controls: dict[str, Any],
    *,
    budget: int = 6,
) -> dict[str, Any]:
    blocks = validate_alignment(features, labels_json, controls)
    if budget <= 0 or budget > len(blocks):
        raise ValueError("budget must be within the block universe")
    feature_rows = features["summary"]
    label_rows = labels_json["summary"]
    control_rows = controls["summary"]
    labels = {int(row["block"]): row for row in label_rows}
    official_positive = {block for block in blocks if finite(labels[block]["acquisition_score"], "acquisition_score") > 0}
    mean_positive = {block for block in blocks if finite(labels[block]["mean_nll_gain"], "mean_nll_gain") > 0}
    oracle_order = rank(label_rows, "acquisition_score", descending=True)
    oracle_top = set(oracle_order[:budget])
    rankings = {
        "signed_taylor": rank(feature_rows, "predicted_nll_improvement", descending=True),
        "qir": rank(feature_rows, "qir_score", descending=True),
        "local_error_low_mse": rank(control_rows, "local_error_mse", descending=False),
        "riub": rank(control_rows, "repair_upper_bound_mean", descending=True),
        "v37": rank(control_rows, "v37_acquisition_score", descending=True),
        "late_layer": sorted(blocks, key=lambda block: (-block, block)),
        "tcap_oracle": oracle_order,
    }
    routes = [
        summarize_route(
            name,
            ordering,
            labels,
            budget=budget,
            official_positive_blocks=official_positive,
            mean_positive_blocks=mean_positive,
            oracle_top=oracle_top,
        )
        for name, ordering in rankings.items()
    ]
    return {
        "evaluation": "retrospective_candidate_free_route_gate0",
        "target_labels_historically_exposed": True,
        "budget": budget,
        "block_count": len(blocks),
        "official_positive_rule": "TCAP acquisition_score > 0 (mean NLL gain minus one-fold standard error)",
        "raw_positive_rule": "TCAP mean_nll_gain > 0",
        "official_positive_count": len(official_positive),
        "raw_mean_gain_positive_count": len(mean_positive),
        "feature_elapsed_seconds": float(features["elapsed_seconds"]),
        "feature_peak_cuda_allocated_bytes": int(features["peak_cuda_allocated_bytes"]),
        "routes": routes,
        "new_candidate_generated": False,
        "quantized_weight_updated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=6)
    args = parser.parse_args()
    result = evaluate(read_json(args.features), read_json(args.labels), read_json(args.controls), budget=args.budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
