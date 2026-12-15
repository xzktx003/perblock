#!/usr/bin/env python3
"""Validate completion and evidence integrity for the FQSS-TCAP kill gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "fqss_tcap_qwen3_8b_gate_aggregate_v1"
VALID_OUTCOMES = {
    "killed_recall",
    "killed_exact_tcap",
    "killed_cost",
    "killed_cirs",
    "killed_quality",
    "completed_quality",
    "infrastructure_error",
}
REQUIRED_CODE_HASHES = {
    "fqss_runner",
    "tcap_probe",
    "cirs_runner",
    "composer",
    "ppl_evaluator",
    "accuracy_evaluator",
    "bitwidth_auditor",
    "protocol",
}


def _read_json(path: str | Path) -> Mapping[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"required evidence file is missing: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"evidence must be a JSON object: {file_path}")
    return payload


def _validate_result(experiment_path: Path) -> dict[str, Any]:
    result = _read_json(experiment_path)
    failures: list[str] = []
    outcome = str(result.get("outcome", ""))
    if result.get("schema_version") != SCHEMA_VERSION:
        failures.append("aggregate schema version mismatch")
    if outcome not in VALID_OUTCOMES:
        failures.append(f"unknown outcome: {outcome!r}")
    if result.get("status") != outcome:
        failures.append("status and outcome differ")
    if outcome == "infrastructure_error" or result.get("infrastructure_failure") is True:
        failures.append("infrastructure failure is not a validated scientific outcome")

    hashes = result.get("hashes")
    if not isinstance(hashes, Mapping):
        failures.append("missing source hash manifest")
        hashes = {}
    for key in ("source_config_sha256", "anchor_config_sha256", "launcher_sha256"):
        if not isinstance(hashes.get(key), str) or not hashes[key]:
            failures.append(f"missing hash: {key}")
    code_hashes = hashes.get("code_sha256")
    if not isinstance(code_hashes, Mapping) or REQUIRED_CODE_HASHES - set(code_hashes):
        failures.append("incomplete code/protocol hash manifest")
    elif any(not isinstance(value, str) or not value for value in code_hashes.values()):
        failures.append("one or more source files were not hashed")

    fqss_summary = result.get("fqss")
    fqss_payload: Mapping[str, Any] | None = None
    if isinstance(fqss_summary, Mapping) and isinstance(fqss_summary.get("path"), str):
        try:
            fqss_payload = _read_json(fqss_summary["path"])
        except (ValueError, json.JSONDecodeError) as exc:
            failures.append(str(exc))
    else:
        failures.append("missing FQSS result reference")
    if fqss_payload is not None:
        if fqss_payload.get("schema_version") != "fqss_tcap_recall_screen_v1":
            failures.append("FQSS result schema version mismatch")
        top8 = fqss_payload.get("fqss", {})
        blocks = top8.get("top8_blocks", [])
        hits = top8.get("top8_hits", [])
        if len(blocks) != 8 or len(set(blocks)) != 8 or int(fqss_payload.get("layer_score_count", 0)) != 36:
            failures.append("FQSS did not record eight unique choices from all 36 layers")
        if len(hits) != len(set(hits)) or not set(hits).issubset({8, 29, 33, 34}):
            failures.append("FQSS recall evidence is malformed")
        audit = fqss_payload.get("audit", {})
        if (
            int(audit.get("checkpoint_writes", -1)) != 0
            or int(audit.get("validation_or_test_reads", -1)) != 0
            or int(audit.get("parent_candidates_materialized", -1)) != 0
            or int(audit.get("deployable_candidate_training_steps", -1)) != 0
        ):
            failures.append("FQSS candidate/data audit violates the frozen prefilter protocol")
        if fqss_payload.get("gpu", {}).get("exactly_one_visible_gpu") is not True:
            failures.append("FQSS result does not prove exactly one visible GPU")

    recall = int(fqss_summary.get("top8_hit_count", -1)) if isinstance(fqss_summary, Mapping) else -1
    stage_status = result.get("stages", {})
    exact_summary = result.get("exact_tcap", {})
    exact_payload: Mapping[str, Any] | None = None
    if isinstance(exact_summary, Mapping) and isinstance(exact_summary.get("path"), str):
        exact_path = Path(exact_summary["path"])
        if exact_path.is_file():
            try:
                exact_payload = _read_json(exact_path)
            except (ValueError, json.JSONDecodeError) as exc:
                failures.append(str(exc))
    cirs_summary = result.get("cirs", {})
    cirs_payload: Mapping[str, Any] | None = None
    if isinstance(cirs_summary, Mapping) and isinstance(cirs_summary.get("selection_path"), str):
        cirs_path = Path(cirs_summary["selection_path"])
        if cirs_path.is_file():
            try:
                cirs_payload = _read_json(cirs_path)
            except (ValueError, json.JSONDecodeError) as exc:
                failures.append(str(exc))

    if outcome == "killed_recall":
        if recall >= 4 or stage_status.get("exact_tcap") != "not_reached":
            failures.append("recall kill outcome contradicts recorded stages")
    elif outcome == "killed_exact_tcap":
        if recall != 4 or exact_payload is None or exact_payload.get("selected_blocks"):
            failures.append("exact-TCAP kill outcome contradicts recorded evidence")
    elif outcome == "killed_cost":
        if recall != 4 or cirs_payload is None:
            failures.append("cost kill outcome is missing recall or CIRS evidence")
        elapsed = result.get("prep_to_cirs_wall_seconds")
        budget = float(result.get("prep_to_cirs_budget_seconds", 0.0))
        if elapsed is None or float(elapsed) <= budget:
            failures.append("cost kill outcome did not exceed its frozen budget")
    elif outcome == "killed_cirs":
        if recall != 4 or exact_payload is None or cirs_payload is None:
            failures.append("CIRS kill outcome is missing upstream evidence")
        elapsed = result.get("prep_to_cirs_wall_seconds")
        budget = float(result.get("prep_to_cirs_budget_seconds", 0.0))
        accepted = [] if cirs_payload is None else [int(value) for value in cirs_payload.get("accepted_blocks", [])]
        if elapsed is None or float(elapsed) > budget or (accepted and 8 in accepted):
            failures.append("CIRS kill outcome contradicts time or accepted-block evidence")
    elif outcome in {"killed_quality", "completed_quality"}:
        accepted = [] if cirs_payload is None else [int(value) for value in cirs_payload.get("accepted_blocks", [])]
        elapsed = result.get("prep_to_cirs_wall_seconds")
        budget = float(result.get("prep_to_cirs_budget_seconds", 0.0))
        quality_summary = result.get("quality", {})
        gate = quality_summary.get("quality_gate", {}) if isinstance(quality_summary, Mapping) else {}
        gate_payload = gate.get("payload") if isinstance(gate, Mapping) else None
        if recall != 4 or exact_payload is None or cirs_payload is None or 8 not in accepted:
            failures.append("quality-stage outcome lacks passing recall/exact/CIRS evidence")
        if elapsed is None or float(elapsed) > budget:
            failures.append("quality-stage outcome violates the preparation-time budget")
        required_quality_files = (
            "wikitext2_ppl_full",
            "c4_ppl_128x2048",
            "six_tasks_full",
            "effective_bitwidth",
            "quality_gate",
        )
        quality_payloads: dict[str, Mapping[str, Any]] = {}
        for name in required_quality_files:
            entry = quality_summary.get(name) if isinstance(quality_summary, Mapping) else None
            if not isinstance(entry, Mapping) or entry.get("reached") is not True:
                failures.append(f"quality-stage artifact was not recorded: {name}")
                continue
            path = entry.get("path")
            if not isinstance(path, str):
                failures.append(f"quality-stage artifact path is missing: {name}")
                continue
            try:
                artifact = _read_json(path)
            except (ValueError, json.JSONDecodeError) as exc:
                failures.append(str(exc))
                continue
            actual_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if entry.get("sha256") != actual_sha256:
                failures.append(f"quality-stage artifact hash mismatch: {name}")
            quality_payloads[name] = artifact

        wiki = quality_payloads.get("wikitext2_ppl_full", {})
        c4 = quality_payloads.get("c4_ppl_128x2048", {})
        six = quality_payloads.get("six_tasks_full", {})
        bits = quality_payloads.get("effective_bitwidth", {})
        expected_tasks = {
            "arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"
        }
        identities = {
            "wikitext2_dataset": wiki.get("dataset") == "wikitext-2-raw-v1:test",
            "wikitext2_seqlen": wiki.get("seqlen") == 2048,
            "c4_dataset": c4.get("dataset") == "allenai/c4:validation",
            "c4_seqlen": c4.get("seqlen") == 2048,
            "c4_segments": c4.get("segments") == 128,
            "c4_tokens": c4.get("tokens") == 128 * 2048,
            "six_task_complete": six.get("complete") is True,
            "six_task_completed_count": six.get("completed_tasks") == 6,
            "six_task_exact_set": set(six.get("tasks", [])) == expected_tasks
                and set(six.get("task_metrics", {})) == expected_tasks,
        }
        if not isinstance(gate_payload, Mapping):
            failures.append("quality gate JSON payload is missing")
        else:
            if any(not passed for passed in identities.values()):
                failures.append("quality artifacts do not match frozen dataset/task identities")
            if gate_payload.get("identity_checks") != identities:
                failures.append("quality gate did not record the independently verified artifact identities")
            baselines = {
                "wikitext2_ppl": 11.184046,
                "c4_ppl": 16.779006,
                "six_task_macro": 0.689843,
                "effective_bits": 5.101838,
            }
            try:
                algorithmic = bits.get("algorithmic") or {}
                packed = bits.get("packed_checkpoint") or {}
                effective_bits = float(
                    algorithmic["effective_average_bits"]
                    if algorithmic.get("effective_average_bits") is not None
                    else packed["effective_average_bits"]
                )
                actual_metrics = {
                    "wikitext2_ppl": float(wiki["perplexity"]),
                    "c4_ppl": float(c4["perplexity"]),
                    "six_task_macro": float(six["macro_average_accuracy"]),
                    "effective_bits": effective_bits,
                }
                expected_passes = {
                    "wikitext2_ppl": actual_metrics["wikitext2_ppl"] <= baselines["wikitext2_ppl"] * 1.01,
                    "c4_ppl": actual_metrics["c4_ppl"] <= baselines["c4_ppl"] * 1.01,
                    "six_task_macro": actual_metrics["six_task_macro"] >= baselines["six_task_macro"] - 0.005,
                    "effective_bits": abs(actual_metrics["effective_bits"] - baselines["effective_bits"]) <= 0.001,
                }
                expected_gate_passed = all(expected_passes.values())
                recorded_metrics = gate_payload.get("metrics", {})
                recorded_passes = {
                    name: bool(recorded_metrics.get(name, {}).get("passed"))
                    for name in expected_passes
                }
                if gate_payload.get("baselines") != baselines or recorded_passes != expected_passes:
                    failures.append("recorded quality metrics/baselines do not match the underlying artifact values")
                if gate_payload.get("passed") is not expected_gate_passed:
                    failures.append("quality gate pass flag contradicts independently recomputed thresholds")
                if outcome == "completed_quality" and not expected_gate_passed:
                    failures.append("completed_quality outcome lacks a passing metric gate")
                elif outcome == "killed_quality" and expected_gate_passed:
                    failures.append("killed_quality outcome contradicts passing metric thresholds")
            except (KeyError, TypeError, ValueError) as exc:
                failures.append(f"could not independently recompute quality gate: {exc}")

    valid = not failures
    method_passed = outcome == "completed_quality" and valid
    return {
        "status": "passed" if valid else "failed",
        "passed": valid,
        "method_gate_status": "passed" if method_passed else ("negative" if valid else "unvalidated"),
        "outcome": outcome,
        "summary": (
            f"Experiment artifact validated; scientific outcome={outcome}."
            if valid
            else "Experiment artifact failed validation; do not treat it as scientific evidence."
        ),
        "experiment_result_path": str(experiment_path.resolve()),
        "experiment_result_sha256": hashlib.sha256(experiment_path.read_bytes()).hexdigest(),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = _validate_result(args.experiment_result)
    except Exception as exc:  # malformed evidence is itself a validator failure
        result = {
            "status": "failed",
            "passed": False,
            "method_gate_status": "unvalidated",
            "summary": "Experiment artifact could not be validated.",
            "experiment_result_path": str(args.experiment_result.resolve()),
            "failures": [f"{type(exc).__name__}: {exc}"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
