#!/usr/bin/env python3
"""Compare paired AutoRound W3 models at matched packed effective bitwidth."""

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
EXPECTED_AUTOROUND_COMMIT = "09a92c5e6476730163182744aff3da129b9e2773"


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
    ppl = result.get("perplexity")
    metrics_ok = _finite_positive(mean_nll) and _finite_positive(ppl)
    checks["finite_metrics"] = metrics_ok
    checks["ppl_matches_mean_nll"] = (
        metrics_ok and math.isclose(math.exp(mean_nll), ppl, rel_tol=1e-6, abs_tol=1e-9)
    )
    return checks


def _validate_audit(audit: Mapping[str, Any]) -> tuple[dict[str, bool], float | None]:
    assumptions = audit.get("assumptions")
    if not isinstance(assumptions, Mapping):
        assumptions = {}
    checks = {
        "symmetric_w3g128_assumptions": (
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
    bits = config.get("bits", config.get("wbits"))
    return {
        "w3": bits == 3,
        "g128": config.get("group_size") == 128,
        "symmetric": config.get("sym", config.get("symmetric")) is True,
    }


def evaluate_w3_pair(
    paired_baseline_ppl: Mapping[str, Any],
    permuted_candidate_ppl: Mapping[str, Any],
    historical_anchor_ppl: Mapping[str, Any],
    paired_baseline_audit: Mapping[str, Any],
    permuted_candidate_audit: Mapping[str, Any],
    historical_anchor_audit: Mapping[str, Any],
    paired_baseline_config: Mapping[str, Any],
    permuted_candidate_config: Mapping[str, Any],
    historical_anchor_config: Mapping[str, Any],
    export_manifest: Mapping[str, Any],
    roundtrip_gate: Mapping[str, Any],
    *,
    max_candidate_vs_historical_anchor_percent: float = 1.0,
    max_bpw_gap: float = 0.05,
    min_relative_ppl_improvement_percent: float = 0.1,
) -> dict[str, Any]:
    baseline_ppl_checks = _validate_ppl(paired_baseline_ppl, "1")
    candidate_ppl_checks = _validate_ppl(permuted_candidate_ppl, "1")
    history_ppl_checks = _validate_ppl(historical_anchor_ppl, "1")
    baseline_audit_checks, baseline_bpw = _validate_audit(paired_baseline_audit)
    candidate_audit_checks, candidate_bpw = _validate_audit(permuted_candidate_audit)
    history_audit_checks, history_bpw = _validate_audit(historical_anchor_audit)
    baseline_config_checks = _validate_quant_config(paired_baseline_config)
    candidate_config_checks = _validate_quant_config(permuted_candidate_config)
    history_config_checks = _validate_quant_config(historical_anchor_config)

    rows = [
        paired_baseline_ppl.get("segment_results", []),
        permuted_candidate_ppl.get("segment_results", []),
        historical_anchor_ppl.get("segment_results", []),
    ]
    same_windows = (
        all(isinstance(item, list) and len(item) == EXPECTED_SEGMENTS for item in rows)
        and all(
            isinstance(base, Mapping)
            and isinstance(candidate, Mapping)
            and isinstance(history, Mapping)
            and base.get("input_sha256") == candidate.get("input_sha256") == history.get("input_sha256")
            for base, candidate, history in zip(*rows, strict=True)
        )
    )

    def relative_change(candidate: Mapping[str, Any], control: Mapping[str, Any]) -> float | None:
        candidate_ppl = candidate.get("perplexity")
        control_ppl = control.get("perplexity")
        if not _finite_positive(candidate_ppl) or not _finite_positive(control_ppl):
            return None
        return (candidate_ppl / control_ppl - 1.0) * 100.0

    def bpw_gap(left: float | None, right: float | None) -> float | None:
        return abs(left - right) if left is not None and right is not None else None

    candidate_vs_baseline = relative_change(permuted_candidate_ppl, paired_baseline_ppl)
    candidate_vs_history = relative_change(permuted_candidate_ppl, historical_anchor_ppl)
    baseline_vs_history = relative_change(paired_baseline_ppl, historical_anchor_ppl)
    baseline_candidate_bpw_gap = bpw_gap(baseline_bpw, candidate_bpw)
    candidate_history_bpw_gap = bpw_gap(candidate_bpw, history_bpw)

    export_ok = (
        export_manifest.get("auto_round_commit") == EXPECTED_AUTOROUND_COMMIT
        and export_manifest.get("roundtrip_config_tied") is True
        and export_manifest.get("roundtrip_same_parameter") is True
        and export_manifest.get("roundtrip_same_storage") is True
        and export_manifest.get("serialized_embedding_head_tensor_key_count") == 1
    )
    checks = {
        "export_roundtrip_preserves_tied_storage": export_ok,
        "roundtrip_bf16_gate_passed": roundtrip_gate.get("passed") is True,
        "baseline_ppl_protocol": all(baseline_ppl_checks.values()),
        "candidate_ppl_protocol": all(candidate_ppl_checks.values()),
        "historical_anchor_ppl_protocol": all(history_ppl_checks.values()),
        "baseline_packed_w3_audit": all(baseline_audit_checks.values()),
        "candidate_packed_w3_audit": all(candidate_audit_checks.values()),
        "historical_anchor_packed_w3_audit": all(history_audit_checks.values()),
        "baseline_w3g128_metadata": all(baseline_config_checks.values()),
        "candidate_w3g128_metadata": all(candidate_config_checks.values()),
        "historical_anchor_w3g128_metadata": all(history_config_checks.values()),
        "same_validation_token_windows": same_windows,
        "paired_effective_bpw_within_limit": (
            baseline_candidate_bpw_gap is not None
            and baseline_candidate_bpw_gap <= max_bpw_gap
        ),
        "candidate_effective_bpw_matches_historical_anchor": (
            candidate_history_bpw_gap is not None and candidate_history_bpw_gap <= max_bpw_gap
        ),
        "candidate_improves_paired_w3_control": (
            candidate_vs_baseline is not None
            and candidate_vs_baseline <= -min_relative_ppl_improvement_percent
        ),
        "candidate_within_historical_anchor_quality_limit": (
            candidate_vs_history is not None
            and candidate_vs_history <= max_candidate_vs_historical_anchor_percent
        ),
    }
    return {
        "gate": "TFQC-Gate-0B3-tied-global-permutation-AutoRound-W3G128-paired",
        "passed": all(checks.values()),
        "thresholds": {
            "minimum_ppl_improvement_vs_same_run_percent": min_relative_ppl_improvement_percent,
            "maximum_candidate_ppl_increase_vs_historical_anchor_percent": (
                max_candidate_vs_historical_anchor_percent
            ),
            "maximum_effective_bpw_gap": max_bpw_gap,
            "dataset": EXPECTED_DATASET,
            "seqlen": EXPECTED_SEQLEN,
            "segments": EXPECTED_SEGMENTS,
            "tokens": EXPECTED_TOKENS,
            "dtype": "bfloat16",
            "physical_gpu": "1",
        },
        "checks": checks,
        "baseline_ppl_checks": baseline_ppl_checks,
        "candidate_ppl_checks": candidate_ppl_checks,
        "historical_anchor_ppl_checks": history_ppl_checks,
        "baseline_audit_checks": baseline_audit_checks,
        "candidate_audit_checks": candidate_audit_checks,
        "historical_anchor_audit_checks": history_audit_checks,
        "baseline_quant_config_checks": baseline_config_checks,
        "candidate_quant_config_checks": candidate_config_checks,
        "historical_anchor_quant_config_checks": history_config_checks,
        "metrics": {
            "paired_baseline_ppl": paired_baseline_ppl.get("perplexity"),
            "permuted_candidate_ppl": permuted_candidate_ppl.get("perplexity"),
            "historical_anchor_ppl": historical_anchor_ppl.get("perplexity"),
            "candidate_relative_to_paired_baseline_percent": candidate_vs_baseline,
            "candidate_relative_to_historical_anchor_percent": candidate_vs_history,
            "paired_baseline_relative_to_historical_anchor_percent": baseline_vs_history,
            "paired_baseline_effective_average_bits": baseline_bpw,
            "permuted_candidate_effective_average_bits": candidate_bpw,
            "historical_anchor_effective_average_bits": history_bpw,
            "paired_baseline_candidate_bpw_gap": baseline_candidate_bpw_gap,
            "candidate_historical_anchor_bpw_gap": candidate_history_bpw_gap,
        },
        "scope_limit": (
            "This paired gate tests only one deterministic global permutation on Qwen3-4B W3/G128. "
            "It is not a full six-task evaluation, cross-model result, C4 result, training result, "
            "speed benchmark, or evidence of ICLR-level novelty."
        ),
    }


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _load_quant_config(model_dir: Path) -> dict[str, Any]:
    for filename in ("quantization_config.json", "config.json"):
        path = model_dir / filename
        if not path.is_file():
            continue
        payload = _read_json(path)
        nested = payload.get("quantization_config")
        config = nested if isinstance(nested, dict) else payload
        if "bits" in config or "wbits" in config:
            return config
    raise FileNotFoundError(f"no W3 quantization metadata found under {model_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "paired-baseline-ppl",
        "permuted-candidate-ppl",
        "historical-anchor-ppl",
        "paired-baseline-audit",
        "permuted-candidate-audit",
        "historical-anchor-audit",
        "paired-baseline-model",
        "permuted-candidate-model",
        "historical-anchor-model",
        "export-manifest",
        "roundtrip-gate",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--max-candidate-vs-historical-anchor-percent", type=float, default=1.0)
    parser.add_argument("--max-bpw-gap", type=float, default=0.05)
    parser.add_argument("--min-relative-ppl-improvement-percent", type=float, default=0.1)
    args = parser.parse_args()

    result = evaluate_w3_pair(
        _read_json(args.paired_baseline_ppl),
        _read_json(args.permuted_candidate_ppl),
        _read_json(args.historical_anchor_ppl),
        _read_json(args.paired_baseline_audit),
        _read_json(args.permuted_candidate_audit),
        _read_json(args.historical_anchor_audit),
        _load_quant_config(args.paired_baseline_model),
        _load_quant_config(args.permuted_candidate_model),
        _load_quant_config(args.historical_anchor_model),
        _read_json(args.export_manifest),
        _read_json(args.roundtrip_gate),
        max_candidate_vs_historical_anchor_percent=(
            args.max_candidate_vs_historical_anchor_percent
        ),
        max_bpw_gap=args.max_bpw_gap,
        min_relative_ppl_improvement_percent=args.min_relative_ppl_improvement_percent,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
