#!/usr/bin/env python3
"""Fail-closed evaluator for the frozen Qwen3-8B CRPG quality gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from research_propagation.evaluate_tfqc_tied_global_perm_full_quality_gate0b4_20260918_174407 import (
    EXPECTED_TASKS,
    _paired_ppl_inputs,
    _ppl_protocol,
    _ppl_change_percent,
    _six_task_protocol,
)


EXPECTED_CONTEXTS = ("bf16_source", "w3_anchor")
EXPECTED_PROJECTIONS_PER_CONTEXT = 180
EXPECTED_PROFILE_VIEWS = 360
EXPECTED_GROUP_SIZE = 128
EXPECTED_GROUP_COUNT = 32
EXPECTED_HIDDEN_SIZE = EXPECTED_GROUP_SIZE * EXPECTED_GROUP_COUNT
EXPECTED_CALIBRATION_DATASET = "wikitext-2-raw-v1:train"
EXPECTED_CALIBRATION_SEGMENTS = 8
EXPECTED_SEQLEN = 2048

MAX_WIKI_REGRESSION_VS_SCALAR_PERCENT = 0.25
MAX_C4_REGRESSION_VS_SCALAR_PERCENT = 0.25
MIN_ARC_MEAN_GAIN_VS_SCALAR_POINTS = 0.5
MIN_MACRO_DELTA_VS_SCALAR_POINTS = -0.25
MINIMUM_MEAN_PPL_GAIN_VS_ANCHOR_PERCENT = 0.1


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _compact_list_sha256(values: list[int]) -> str:
    payload = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _manifest_checks(manifest: dict[str, Any], *, expected_physical_gpu: str) -> dict[str, bool]:
    order = manifest.get("order")
    labels = manifest.get("group_labels")
    context_hashes = manifest.get("context_sample_sha256s")
    groups_valid = (
        isinstance(labels, list)
        and len(labels) == EXPECTED_HIDDEN_SIZE
        and all(isinstance(label, int) and 0 <= label < EXPECTED_GROUP_COUNT for label in labels)
        and all(labels.count(group) == EXPECTED_GROUP_SIZE for group in range(EXPECTED_GROUP_COUNT))
    )
    order_valid = (
        isinstance(order, list)
        and len(order) == EXPECTED_HIDDEN_SIZE
        and all(isinstance(channel, int) for channel in order)
        and sorted(order) == list(range(EXPECTED_HIDDEN_SIZE))
    )
    hash_checks = (
        order_valid
        and manifest.get("order_sha256") == _compact_list_sha256(order)
        and manifest.get("group_labels_sha256") == _compact_list_sha256(labels)
    )
    input_hashes_valid = (
        isinstance(context_hashes, dict)
        and set(context_hashes) == set(EXPECTED_CONTEXTS)
        and all(
            isinstance(context_hashes.get(context), list)
            and len(context_hashes[context]) == EXPECTED_CALIBRATION_SEGMENTS
            and all(_valid_sha256(digest) for digest in context_hashes[context])
            for context in EXPECTED_CONTEXTS
        )
        and context_hashes.get("bf16_source") == context_hashes.get("w3_anchor")
    )
    return {
        "method_id": manifest.get("method_id") == "context-risk-profile-grouping-v1",
        "model": manifest.get("model") == "Qwen3-8B",
        "fixed_context_states": tuple(manifest.get("context_states", ())) == EXPECTED_CONTEXTS,
        "projection_and_view_counts": (
            manifest.get("projection_count") == EXPECTED_PROJECTIONS_PER_CONTEXT
            and manifest.get("profile_view_count") == EXPECTED_PROFILE_VIEWS
        ),
        "calibration_protocol": (
            manifest.get("calibration_dataset") == EXPECTED_CALIBRATION_DATASET
            and manifest.get("calibration_segments") == EXPECTED_CALIBRATION_SEGMENTS
            and manifest.get("seqlen") == EXPECTED_SEQLEN
            and manifest.get("input_tokens") == EXPECTED_CALIBRATION_SEGMENTS * EXPECTED_SEQLEN
        ),
        "balanced_128_channel_groups": (
            manifest.get("hidden_size") == EXPECTED_HIDDEN_SIZE
            and manifest.get("group_size") == EXPECTED_GROUP_SIZE
            and manifest.get("group_count") == EXPECTED_GROUP_COUNT
            and groups_valid
        ),
        "complete_deterministic_order": (
            order_valid and manifest.get("deterministic") is True and manifest.get("seed_ablation") is False
        ),
        "selection_hashes_valid": bool(hash_checks),
        "new_group_partition": (
            isinstance(manifest.get("changed_group_count_vs_scalar_order"), int)
            and manifest.get("changed_group_count_vs_scalar_order") >= 1
            and _valid_sha256(manifest.get("scalar_group_partition_sha256"))
            and _valid_sha256(manifest.get("candidate_group_partition_sha256"))
            and manifest.get("scalar_group_partition_sha256") != manifest.get("candidate_group_partition_sha256")
        ),
        "same_calibration_inputs_in_both_contexts": bool(input_hashes_valid),
        "complete_residual_transform": (
            manifest.get("permutation_applied_to_all_residual_space_paths") is True
            and manifest.get("permutation_applied_to_embedding_and_lm_head") is True
            and manifest.get("embedding_head_remain_same_parameter") is False
        ),
        "physical_gpu": manifest.get("physical_gpu") == expected_physical_gpu,
    }


def _relative_change(reference: dict[str, Any], candidate: dict[str, Any]) -> float | None:
    return _ppl_change_percent(reference, candidate)


def _task_delta_points(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for task in EXPECTED_TASKS:
        reference_score = _finite(reference.get("task_metrics", {}).get(task, {}).get("primary_score"))
        candidate_score = _finite(candidate.get("task_metrics", {}).get(task, {}).get("primary_score"))
        if reference_score is None or candidate_score is None:
            return {}
        deltas[task] = 100.0 * (candidate_score - reference_score)
    return deltas


def evaluate_gate0d1(
    *,
    full_quality_gate: dict[str, Any],
    candidate_wiki: dict[str, Any],
    candidate_c4: dict[str, Any],
    candidate_six: dict[str, Any],
    scalar_wiki: dict[str, Any],
    scalar_c4: dict[str, Any],
    scalar_six: dict[str, Any],
    selection_manifest: dict[str, Any],
    expected_physical_gpu: str = "1",
) -> dict[str, Any]:
    manifest_checks = _manifest_checks(selection_manifest, expected_physical_gpu=expected_physical_gpu)

    candidate_wiki_ok = _ppl_protocol(
        candidate_wiki,
        dataset="wikitext-2-raw-v1:test",
        min_segments=100,
        expected_physical_gpu=expected_physical_gpu,
    )
    scalar_wiki_ok = _ppl_protocol(
        scalar_wiki,
        dataset="wikitext-2-raw-v1:test",
        min_segments=100,
        expected_physical_gpu="1",
    )
    candidate_c4_ok = _ppl_protocol(
        candidate_c4,
        dataset="allenai/c4:validation",
        exact_segments=128,
        expected_physical_gpu=expected_physical_gpu,
    )
    scalar_c4_ok = _ppl_protocol(
        scalar_c4,
        dataset="allenai/c4:validation",
        exact_segments=128,
        expected_physical_gpu="1",
    )
    candidate_six_ok = _six_task_protocol(candidate_six, expected_physical_gpu=expected_physical_gpu)
    scalar_six_ok = _six_task_protocol(scalar_six, expected_physical_gpu="1")

    wiki_vs_scalar = _relative_change(scalar_wiki, candidate_wiki)
    c4_vs_scalar = _relative_change(scalar_c4, candidate_c4)
    wiki_vs_anchor = _finite(
        full_quality_gate.get("metrics", {}).get("wikitext2_test", {}).get("candidate_change_percent")
    )
    c4_vs_anchor = _finite(
        full_quality_gate.get("metrics", {}).get("c4_validation", {}).get("candidate_change_percent")
    )
    mean_ppl_change_vs_anchor = (
        (wiki_vs_anchor + c4_vs_anchor) / 2.0 if wiki_vs_anchor is not None and c4_vs_anchor is not None else None
    )

    task_deltas = _task_delta_points(scalar_six, candidate_six) if candidate_six_ok and scalar_six_ok else {}
    macro_delta = sum(task_deltas.values()) / len(EXPECTED_TASKS) if len(task_deltas) == len(EXPECTED_TASKS) else None
    arc_mean_delta = (
        (task_deltas["arc_challenge"] + task_deltas["arc_easy"]) / 2.0
        if len(task_deltas) == len(EXPECTED_TASKS)
        else None
    )

    checks = {
        "full_quality_gate_passed": full_quality_gate.get("passed") is True,
        "mean_wikitext_c4_ppl_gain_vs_anchor": (
            mean_ppl_change_vs_anchor is not None
            and mean_ppl_change_vs_anchor <= -MINIMUM_MEAN_PPL_GAIN_VS_ANCHOR_PERCENT
        ),
        "candidate_and_scalar_wikitext_protocols": candidate_wiki_ok and scalar_wiki_ok,
        "candidate_and_scalar_wikitext_hashes_match": (
            candidate_wiki_ok and scalar_wiki_ok and _paired_ppl_inputs(scalar_wiki, candidate_wiki)
        ),
        "candidate_and_scalar_c4_protocols": candidate_c4_ok and scalar_c4_ok,
        "candidate_and_scalar_c4_hashes_match": (
            candidate_c4_ok and scalar_c4_ok and _paired_ppl_inputs(scalar_c4, candidate_c4)
        ),
        "candidate_and_scalar_six_task_protocols": candidate_six_ok and scalar_six_ok,
        "candidate_and_scalar_task_definitions_match": (
            candidate_six_ok
            and scalar_six_ok
            and all(
                candidate_six["task_metrics"][task]["num_examples"] == scalar_six["task_metrics"][task]["num_examples"]
                and candidate_six["task_metrics"][task]["primary_metric"]
                == scalar_six["task_metrics"][task]["primary_metric"]
                for task in EXPECTED_TASKS
            )
        ),
        "arc_c_e_mean_gain_vs_scalar": (
            arc_mean_delta is not None and arc_mean_delta >= MIN_ARC_MEAN_GAIN_VS_SCALAR_POINTS
        ),
        "macro_delta_vs_scalar_within_limit": (
            macro_delta is not None and macro_delta >= MIN_MACRO_DELTA_VS_SCALAR_POINTS
        ),
        "wiki_ppl_vs_scalar_within_limit": (
            wiki_vs_scalar is not None and wiki_vs_scalar <= MAX_WIKI_REGRESSION_VS_SCALAR_PERCENT
        ),
        "c4_ppl_vs_scalar_within_limit": (
            c4_vs_scalar is not None and c4_vs_scalar <= MAX_C4_REGRESSION_VS_SCALAR_PERCENT
        ),
    }
    checks.update(manifest_checks)

    return {
        "gate": "TFQC-Gate-0D1-context-risk-profile-grouping",
        "passed": all(checks.values()),
        "thresholds": {
            "minimum_mean_wikitext_c4_ppl_gain_vs_anchor_percent": (MINIMUM_MEAN_PPL_GAIN_VS_ANCHOR_PERCENT),
            "minimum_arc_c_e_mean_gain_vs_scalar_points": MIN_ARC_MEAN_GAIN_VS_SCALAR_POINTS,
            "minimum_macro_delta_vs_scalar_points": MIN_MACRO_DELTA_VS_SCALAR_POINTS,
            "max_wiki_ppl_regression_vs_scalar_percent": MAX_WIKI_REGRESSION_VS_SCALAR_PERCENT,
            "max_c4_ppl_regression_vs_scalar_percent": MAX_C4_REGRESSION_VS_SCALAR_PERCENT,
        },
        "checks": checks,
        "metrics": {
            "candidate_wiki_ppl_change_vs_anchor_percent": wiki_vs_anchor,
            "candidate_c4_ppl_change_vs_anchor_percent": c4_vs_anchor,
            "mean_wiki_c4_ppl_change_vs_anchor_percent": mean_ppl_change_vs_anchor,
            "candidate_wiki_ppl_change_vs_scalar_percent": wiki_vs_scalar,
            "candidate_c4_ppl_change_vs_scalar_percent": c4_vs_scalar,
            "arc_c_e_mean_gain_vs_scalar_points": arc_mean_delta,
            "macro_accuracy_delta_vs_scalar_points": macro_delta,
            "per_task_delta_vs_scalar_points": task_deltas,
            "candidate_effective_bpw": (full_quality_gate.get("metrics", {}).get("candidate_effective_bpw")),
            "effective_bpw_gap_vs_anchor": (full_quality_gate.get("metrics", {}).get("effective_bpw_gap")),
        },
        "manifest_checks": manifest_checks,
        "scope_limit": (
            "Passing is one Qwen3-8B optimization result on previously used public evaluation sets. "
            "It is not independent confirmation, an SOTA claim, or evidence of ICLR-level novelty."
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-quality-gate", type=Path, required=True)
    parser.add_argument("--candidate-wiki", type=Path, required=True)
    parser.add_argument("--candidate-c4", type=Path, required=True)
    parser.add_argument("--candidate-six", type=Path, required=True)
    parser.add_argument("--scalar-wiki", type=Path, required=True)
    parser.add_argument("--scalar-c4", type=Path, required=True)
    parser.add_argument("--scalar-six", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-physical-gpu", default="1")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = evaluate_gate0d1(
        full_quality_gate=_read(args.full_quality_gate),
        candidate_wiki=_read(args.candidate_wiki),
        candidate_c4=_read(args.candidate_c4),
        candidate_six=_read(args.candidate_six),
        scalar_wiki=_read(args.scalar_wiki),
        scalar_c4=_read(args.scalar_c4),
        scalar_six=_read(args.scalar_six),
        selection_manifest=_read(args.selection_manifest),
        expected_physical_gpu=args.expected_physical_gpu,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
