#!/usr/bin/env python3
"""Validate the serialized tied BF16 permutation before W3 quantization."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


EXPECTED_DATASET = "wikitext-2-raw-v1:validation"
EXPECTED_SEQLEN = 2048
EXPECTED_SEGMENTS = 8
EXPECTED_TOKENS = EXPECTED_SEGMENTS * (EXPECTED_SEQLEN - 1)
EXPECTED_ORDER_SHA256 = "17c61ec08454df5f059f471187fc66a0e72657b349501e0bddabed0b82d98e3f"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_ppl(result: Mapping[str, Any]) -> dict[str, bool]:
    checks = {
        "dataset": result.get("dataset") == EXPECTED_DATASET,
        "seqlen": result.get("seqlen") == EXPECTED_SEQLEN,
        "segments": result.get("segments") == EXPECTED_SEGMENTS,
        "tokens": result.get("tokens") == EXPECTED_TOKENS,
        "dtype": result.get("dtype") == "bfloat16",
        "loader": result.get("loader") == "transformers",
        "physical_gpu": str(result.get("physical_gpu")) == "1",
    }
    rows = result.get("segment_results")
    structure_ok = isinstance(rows, list) and len(rows) == EXPECTED_SEGMENTS
    if structure_ok:
        structure_ok = all(
            isinstance(row, Mapping)
            and row.get("segment") == index
            and row.get("tokens") == EXPECTED_SEQLEN - 1
            and isinstance(row.get("input_sha256"), str)
            and SHA256_PATTERN.fullmatch(row["input_sha256"]) is not None
            and _finite_positive(row.get("nll_sum"))
            for index, row in enumerate(rows)
        )
    checks["segment_structure"] = structure_ok
    mean_nll = result.get("mean_nll")
    ppl = result.get("perplexity")
    metrics_ok = _finite_positive(mean_nll) and _finite_positive(ppl)
    checks["finite_metrics"] = metrics_ok
    checks["ppl_matches_mean_nll"] = (
        metrics_ok and math.isclose(math.exp(mean_nll), ppl, rel_tol=1e-6, abs_tol=1e-9)
    )
    return checks


def evaluate_roundtrip(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    export_manifest: Mapping[str, Any],
    *,
    max_ppl_increase_percent: float = 0.1,
) -> dict[str, Any]:
    baseline_checks = _validate_ppl(baseline)
    candidate_checks = _validate_ppl(candidate)
    baseline_rows = baseline.get("segment_results", [])
    candidate_rows = candidate.get("segment_results", [])
    same_windows = (
        isinstance(baseline_rows, list)
        and isinstance(candidate_rows, list)
        and len(baseline_rows) == len(candidate_rows) == EXPECTED_SEGMENTS
        and all(
            isinstance(base, Mapping)
            and isinstance(permuted, Mapping)
            and base.get("input_sha256") == permuted.get("input_sha256")
            for base, permuted in zip(baseline_rows, candidate_rows, strict=True)
        )
    )
    candidate_ppl = candidate.get("perplexity")
    baseline_ppl = baseline.get("perplexity")
    relative_change = None
    if _finite_positive(candidate_ppl) and _finite_positive(baseline_ppl):
        relative_change = (candidate_ppl / baseline_ppl - 1.0) * 100.0

    checks = {
        "baseline_protocol": all(baseline_checks.values()),
        "candidate_protocol": all(candidate_checks.values()),
        "same_token_windows": same_windows,
        "permutation_matches_frozen_gate0b2": (
            export_manifest.get("permutation_order_sha256") == EXPECTED_ORDER_SHA256
        ),
        "serialized_embedding_head_tie": (
            export_manifest.get("serialized_config_tie_word_embeddings") is True
            and export_manifest.get("serialized_embedding_head_tensor_key_count") == 1
            and export_manifest.get("roundtrip_config_tied") is True
            and export_manifest.get("roundtrip_same_parameter") is True
            and export_manifest.get("roundtrip_same_storage") is True
        ),
        "within_ppl_limit": (
            relative_change is not None and relative_change <= max_ppl_increase_percent
        ),
    }
    return {
        "gate": "TFQC-Gate-0B3-tied-global-permutation-BF16-roundtrip",
        "passed": all(checks.values()),
        "thresholds": {
            "max_relative_ppl_increase_percent": max_ppl_increase_percent,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "tokens": EXPECTED_TOKENS,
            "dtype": "bfloat16",
            "physical_gpu": "1",
        },
        "checks": checks,
        "baseline_checks": baseline_checks,
        "candidate_checks": candidate_checks,
        "metrics": {
            "baseline_ppl": baseline_ppl,
            "permuted_roundtrip_ppl": candidate_ppl,
            "relative_ppl_change_percent": relative_change,
        },
        "scope_limit": (
            "This is only an export and BF16 round-trip gate for one fixed permutation. "
            "It does not establish W3 quality, effective-bpw matching, or novelty."
        ),
    }


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ppl", type=Path, required=True)
    parser.add_argument("--candidate-ppl", type=Path, required=True)
    parser.add_argument("--export-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ppl-increase-percent", type=float, default=0.1)
    args = parser.parse_args()
    result = evaluate_roundtrip(
        _read_json(args.baseline_ppl),
        _read_json(args.candidate_ppl),
        _read_json(args.export_manifest),
        max_ppl_increase_percent=args.max_ppl_increase_percent,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
