#!/usr/bin/env python3
"""Matched-bpw short PPL screen for QuaRot→AutoRound W3 initialization."""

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
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_ppl(result: Mapping[str, Any], physical_gpu: str) -> dict[str, bool]:
    checks = {
        "dataset": result.get("dataset") == EXPECTED_DATASET,
        "seqlen": result.get("seqlen") == EXPECTED_SEQLEN,
        "segments": result.get("segments") == EXPECTED_SEGMENTS,
        "tokens": result.get("tokens") == EXPECTED_TOKENS,
        "dtype": result.get("dtype") == "bfloat16",
        "loader": result.get("loader") == "transformers",
        "physical_gpu": str(result.get("physical_gpu")) == physical_gpu,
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
    perplexity = result.get("perplexity")
    metrics_ok = _finite_positive(mean_nll) and _finite_positive(perplexity)
    checks["finite_metrics"] = metrics_ok
    checks["ppl_matches_mean_nll"] = (
        metrics_ok
        and math.isclose(math.exp(mean_nll), perplexity, rel_tol=1e-6, abs_tol=1e-9)
    )
    return checks


def _validate_audit(audit: Mapping[str, Any]) -> tuple[dict[str, bool], float | None]:
    assumptions = audit.get("assumptions", {})
    checks = {
        "nominal_w3g128_assumptions": (
            assumptions.get("weight_bits") == 3
            and assumptions.get("group_size") == 128
            and assumptions.get("scale_bits_per_group") == 16
            and assumptions.get("zero_bits_per_group") == 0
            and assumptions.get("unquantized_parameter_bits") == 16
        )
    }
    packed = audit.get("packed_checkpoint")
    bpw = packed.get("effective_average_bits") if isinstance(packed, Mapping) else None
    checks["packed_bpw_available"] = _finite_positive(bpw)
    return checks, float(bpw) if _finite_positive(bpw) else None


def _validate_quant_config(config: Mapping[str, Any]) -> dict[str, bool]:
    bit_value = config.get("bits", config.get("wbits"))
    group_size = config.get("group_size")
    symmetric = config.get("sym", config.get("symmetric"))
    return {
        "w3": bit_value == 3,
        "g128": group_size == 128,
        "symmetric": symmetric is True,
    }


def evaluate_matched_pair(
    anchor_ppl: Mapping[str, Any],
    candidate_ppl: Mapping[str, Any],
    anchor_audit: Mapping[str, Any],
    candidate_audit: Mapping[str, Any],
    anchor_quant_config: Mapping[str, Any],
    candidate_quant_config: Mapping[str, Any],
    *,
    physical_gpu: str = "0",
    max_relative_ppl_increase_percent: float = 1.0,
    max_bpw_gap: float = 0.05,
) -> dict[str, Any]:
    anchor_ppl_checks = _validate_ppl(anchor_ppl, physical_gpu)
    candidate_ppl_checks = _validate_ppl(candidate_ppl, physical_gpu)
    anchor_audit_checks, anchor_bpw = _validate_audit(anchor_audit)
    candidate_audit_checks, candidate_bpw = _validate_audit(candidate_audit)
    anchor_config_checks = _validate_quant_config(anchor_quant_config)
    candidate_config_checks = _validate_quant_config(candidate_quant_config)

    anchor_rows = anchor_ppl.get("segment_results", [])
    candidate_rows = candidate_ppl.get("segment_results", [])
    same_windows = (
        isinstance(anchor_rows, list)
        and isinstance(candidate_rows, list)
        and len(anchor_rows) == EXPECTED_SEGMENTS
        and len(candidate_rows) == EXPECTED_SEGMENTS
        and all(
            isinstance(anchor_row, Mapping)
            and isinstance(candidate_row, Mapping)
            and anchor_row.get("input_sha256") == candidate_row.get("input_sha256")
            for anchor_row, candidate_row in zip(anchor_rows, candidate_rows, strict=True)
        )
    )

    relative_ppl_change: float | None = None
    if _finite_positive(anchor_ppl.get("perplexity")) and _finite_positive(
        candidate_ppl.get("perplexity")
    ):
        relative_ppl_change = (
            candidate_ppl["perplexity"] / anchor_ppl["perplexity"] - 1.0
        ) * 100.0

    bpw_gap: float | None = None
    if anchor_bpw is not None and candidate_bpw is not None:
        bpw_gap = abs(candidate_bpw - anchor_bpw)

    checks = {
        "anchor_ppl_protocol": all(anchor_ppl_checks.values()),
        "candidate_ppl_protocol": all(candidate_ppl_checks.values()),
        "anchor_audit_protocol": all(anchor_audit_checks.values()),
        "candidate_audit_protocol": all(candidate_audit_checks.values()),
        "anchor_quantization_metadata": all(anchor_config_checks.values()),
        "candidate_quantization_metadata": all(candidate_config_checks.values()),
        "same_validation_token_windows": same_windows,
        "effective_bpw_within_limit": bpw_gap is not None and bpw_gap <= max_bpw_gap,
        "candidate_ppl_within_limit": (
            relative_ppl_change is not None
            and relative_ppl_change <= max_relative_ppl_increase_percent
        ),
    }
    return {
        "gate": "TFQC-Gate-0B0-QuaRot-AutoRound-W3G128-matched-screen",
        "passed": all(checks.values()),
        "thresholds": {
            "max_relative_ppl_increase_percent": max_relative_ppl_increase_percent,
            "max_effective_bpw_gap": max_bpw_gap,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "scored_tokens": EXPECTED_TOKENS,
            "dtype": "bfloat16",
            "physical_gpu": physical_gpu,
        },
        "checks": checks,
        "anchor_ppl_checks": anchor_ppl_checks,
        "candidate_ppl_checks": candidate_ppl_checks,
        "anchor_audit_checks": anchor_audit_checks,
        "candidate_audit_checks": candidate_audit_checks,
        "anchor_quantization_checks": anchor_config_checks,
        "candidate_quantization_checks": candidate_config_checks,
        "metrics": {
            "anchor_ppl": anchor_ppl.get("perplexity"),
            "candidate_ppl": candidate_ppl.get("perplexity"),
            "relative_ppl_change_percent": relative_ppl_change,
            "anchor_effective_average_bits": anchor_bpw,
            "candidate_effective_average_bits": candidate_bpw,
            "absolute_effective_bpw_gap": bpw_gap,
        },
        "scope_limit": (
            "This gate validates only a matched-bpw QuaRot→AutoRound W3 initialization "
            "on a short WikiText-2 validation screen. It is not a TFQC training result, "
            "full-corpus evaluation, six-task result, SOTA claim, or novelty evidence."
        ),
    }


def _load_quant_config(model_dir: Path) -> dict[str, Any]:
    for filename in ("quantization_config.json", "config.json"):
        path = model_dir / filename
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        nested = payload.get("quantization_config")
        config = nested if isinstance(nested, dict) else payload
        if "bits" in config or "wbits" in config:
            return config
    raise FileNotFoundError(f"No W3 quantization metadata found under {model_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-ppl", type=Path, required=True)
    parser.add_argument("--candidate-ppl", type=Path, required=True)
    parser.add_argument("--anchor-audit", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--anchor-model", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="0")
    parser.add_argument("--max-relative-ppl-increase-percent", type=float, default=1.0)
    parser.add_argument("--max-bpw-gap", type=float, default=0.05)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def main() -> None:
    args = parse_args()
    result = evaluate_matched_pair(
        _read_json(args.anchor_ppl),
        _read_json(args.candidate_ppl),
        _read_json(args.anchor_audit),
        _read_json(args.candidate_audit),
        _load_quant_config(args.anchor_model),
        _load_quant_config(args.candidate_model),
        physical_gpu=args.physical_gpu,
        max_relative_ppl_increase_percent=args.max_relative_ppl_increase_percent,
        max_bpw_gap=args.max_bpw_gap,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
