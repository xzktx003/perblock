"""Validate the frozen PSR-TA candidate-acquisition Gate-0 receipt."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


POSITIVE_BLOCKS = (8, 29, 33, 34)
REQUIRED_DEPTH = 36
REQUIRED_K = 6
MAX_SCREEN_SECONDS = 100.0


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("probe receipt must contain a JSON object")
    return payload


def _rank(rows: list[dict[str, Any]], field: str, *, lower_is_better: bool = False) -> list[int]:
    values = []
    for row in rows:
        value = float(row[field])
        if not math.isfinite(value):
            raise ValueError(f"non-finite control score: {field}")
        values.append((int(row["block"]), value))
    return [
        block
        for block, _value in sorted(
            values,
            key=lambda item: (
                item[1] if lower_is_better else -item[1],
                item[0],
            ),
        )
    ]


def evaluate(probe: dict[str, Any]) -> dict[str, Any]:
    if probe.get("method") != "RAUBA-projected-single-ray-task-acquisition-v1":
        raise ValueError("unexpected probe method")
    if probe.get("validation_or_test_input") is not None:
        raise ValueError("Gate-0 must be train-only")

    configuration = probe.get("configuration", {})
    audit = probe.get("audit", {})
    cost = probe.get("cost", {})
    rows = probe.get("summary")
    if not isinstance(rows, list) or len(rows) != REQUIRED_DEPTH:
        raise ValueError("probe must contain exactly 36 block rows")
    block_ids = [int(row["block"]) for row in rows]
    if block_ids != list(range(REQUIRED_DEPTH)):
        raise ValueError("block rows must be complete and ordered from 0 through 35")
    if (
        int(configuration.get("segments", -1)) != 4
        or int(configuration.get("seqlen", -1)) != 2048
        or int(configuration.get("selected_count", -1)) != REQUIRED_K
        or configuration.get("selection_method") != "single_ray"
        or int(configuration.get("bits", -1)) != 3
        or int(configuration.get("group_size", -1)) != 128
        or configuration.get("reconstruction_dataset") != "NeelNanda/pile-10k:train"
        or configuration.get("task_dataset") != "wikitext-2-raw-v1:train"
        or configuration.get("single_ray_tangent_type")
        != "projected_qdq_delta_after_direct_sign_mean_reconstruction_gradient_step"
    ):
        raise ValueError("probe configuration does not match frozen PSR-TA protocol")

    ranked = _rank(rows, "single_ray_score")
    expected_selected = ranked[:REQUIRED_K]
    selected = [int(block) for block in probe.get("selected_blocks", [])]
    if sorted(selected) != sorted(expected_selected) or len(selected) != REQUIRED_K:
        raise ValueError("probe selected blocks do not match the frozen single-ray ranking")

    controls = {
        "riub": _rank(rows, "repair_upper_bound_mean")[:REQUIRED_K],
        "local_error": _rank(rows, "local_error_mse", lower_is_better=True)[:REQUIRED_K],
        "v37_matched_context": _rank(rows, "v37_acquisition_score")[:REQUIRED_K],
    }
    positive_hits = sorted(set(selected).intersection(POSITIVE_BLOCKS))

    finite_fields = (
        "single_ray_score",
        "single_ray_mean_gain",
        "single_ray_standard_error",
        "repair_upper_bound_mean",
        "local_error_mse",
        "v37_acquisition_score",
    )
    finite = all(math.isfinite(float(row[field])) for row in rows for field in finite_fields)
    each_projection_diagnostic_valid = all(
        isinstance(row.get("single_ray_qdq_projected_modules"), list)
        and len(row["single_ray_qdq_projected_modules"]) > 0
        and math.isfinite(float(row["single_ray_delta_l2_norm"]))
        and all(
            math.isfinite(float(module.get("alpha", float("nan"))))
            and math.isfinite(float(module.get("candidate_ratio", float("nan"))))
            and math.isfinite(float(module.get("projected_ratio", float("nan"))))
            and float(module["candidate_ratio"]) >= 0.0
            and float(module["projected_ratio"]) <= 0.10 + 1.0e-6
            and float(module["projected_ratio"]) >= 0.0
            for module in row["single_ray_qdq_projected_modules"]
        )
        for row in rows
    )
    rows_by_block = {int(row["block"]): row for row in rows}
    selected_have_sampled_deployed_delta = all(
        any(
            float(module.get("projected_ratio", 0.0)) > 0.0
            for module in rows_by_block[block]["single_ray_qdq_projected_modules"]
        )
        for block in selected
    )
    transient_steps = int(audit.get("transient_sign_step_and_qdq_projection_evaluations", -1))
    screen_seconds = float(cost.get("elapsed_seconds", float("nan")))
    audit_passed = (
        audit.get("optimizer_updates_executed") == 0
        and transient_steps == REQUIRED_DEPTH
        and audit.get("updated_candidate_block_forwards") == 0
        and audit.get("packed_candidate_weights_written") == 0
        and audit.get("model_checkpoint_written") is False
        and audit.get("validation_or_test_read") is False
        and audit.get("training_segments_only") is True
    )
    checks = {
        "top6_recalls_all_frozen_development_positives": len(positive_hits) == len(POSITIVE_BLOCKS),
        "screen_within_100_seconds": math.isfinite(screen_seconds) and screen_seconds <= MAX_SCREEN_SECONDS,
        "selection_differs_from_each_same_probe_control": all(
            set(selected) != set(control) for control in controls.values()
        ),
        "all_scores_finite": finite,
        "all_layers_have_valid_qdq_projection_diagnostics": each_projection_diagnostic_valid,
        "selected_blocks_have_nonzero_sampled_deployed_qdq_displacement": selected_have_sampled_deployed_delta,
        "audit_matches_one_transient_step_per_layer_without_candidate_forward_or_export": audit_passed,
        "frozen_configuration_matches": True,
    }
    return {
        "schema_version": "rauba_psrta_gate0_v2",
        "method": probe["method"],
        "positive_blocks": list(POSITIVE_BLOCKS),
        "selected_blocks": selected,
        "positive_hits": positive_hits,
        "positive_recall": len(positive_hits) / len(POSITIVE_BLOCKS),
        "same_probe_controls": controls,
        "screen_seconds": screen_seconds,
        "screen_limit_seconds": MAX_SCREEN_SECONDS,
        "transient_projected_parameter_states": transient_steps,
        "selected_blocks_with_nonzero_sampled_deployed_qdq_displacement": {
            str(block): any(
                float(module.get("projected_ratio", 0.0)) > 0.0
                for module in rows_by_block[block]["single_ray_qdq_projected_modules"]
            )
            for block in selected
        },
        "checks": checks,
        "gate0_passed": all(checks.values()),
        "interpretation": (
            "Gate-0 is a development-only acquisition kill-test. A pass permits a separately "
            "timed exact-TCAP/CIRS comparison; it does not demonstrate final quality, held-out "
            "generalization, deployment savings, or ICLR-level novelty."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = evaluate(_load(args.probe))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
