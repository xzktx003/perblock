from __future__ import annotations

from pathlib import Path

import pytest

from research_propagation import benchmark_a1_only_exact_replay as bench
from research_propagation import benchmark_ciro_batched_oracle as helper


def _receipt(*, tight_rows: int = 0) -> dict:
    return {
        "selected_count": bench.v7_benchmark.BUDGET,
        "max_persistent_root_records": bench.v7_benchmark.MAX_PERSISTENT_ROOT_RECORDS,
        "rows_pruned": 36,
        "rows_total": 256,
        "cheap_endpoint_reductions": 600_000,
        "tight_endpoint_reductions": 0,
        "tight_evaluated_rows": tight_rows,
        "tight_pruned_rows": 0,
        "a3_used": False,
        "materialized_pairs0": True,
        "materialized_pair_tensors": 0,
        "materialized_models": 0,
        "strict_safe_only": True,
        "exact_top_b_claimed": True,
    }


def _benchmark(
    *,
    full_median: float = 1.0,
    v7_median: float = 0.98,
    a1_median: float = 1.0 / 1.06,
    a1_tight_rows: int = 0,
) -> dict:
    values = lambda median: {"values": [median * 0.99, median, median * 1.01, median]}
    receipt = _receipt()
    a1_receipt = _receipt(tight_rows=a1_tight_rows)
    return {
        "full_v4_wall_seconds": values(full_median),
        "v7_wall_seconds": values(v7_median),
        "a1_only_wall_seconds": values(a1_median),
        "speedup_full_v4_over_a1_only_median": full_median / a1_median,
        "speedup_v7_over_a1_only_median": v7_median / a1_median,
        "a1_only_pruning_ratio": 36 / 256,
        "a1_only_endpoint_reductions": 600_000,
        "exactness": {
            "v7_vs_full_v4": {"passed": True},
            "a1_only_vs_full_v4": {"passed": True},
        },
        "full_v4_receipt": receipt,
        "v7_receipt": receipt,
        "a1_only_receipt": a1_receipt,
    }


def test_protocol_sequence_is_balanced_and_fixed() -> None:
    assert bench.WARMUP_SEQUENCE == ("full_v4", "v7", "a1_only")
    assert len(bench.TIMED_SEQUENCE) == 12
    assert {label: bench.TIMED_SEQUENCE.count(label) for label in set(bench.TIMED_SEQUENCE)} == {
        "full_v4": 4,
        "v7": 4,
        "a1_only": 4,
    }


def test_cli_rejects_any_physical_gpu_except_protocol_gpu0() -> None:
    with pytest.raises(SystemExit):
        bench.build_parser().parse_args(["--physical-gpu", "2"])


def test_gate_positive_and_scale_diagnostic_thresholds() -> None:
    positive = bench.evaluate_gate(_benchmark())
    assert positive["status"] == "positive_gate"
    assert positive["larger_row_scale_diagnostic_authorized_only"] is True

    too_slow_vs_v7 = bench.evaluate_gate(_benchmark(v7_median=0.90))
    assert too_slow_vs_v7["status"] == "positive_gate"
    assert too_slow_vs_v7["larger_row_scale_diagnostic_authorized_only"] is False


def test_gate_fails_when_a1_still_runs_a3_or_misses_speedup() -> None:
    used_a3 = bench.evaluate_gate(_benchmark(a1_tight_rows=1))
    assert used_a3["status"] == "negative_result"
    assert "a1_only_must_not_evaluate_a3" in used_a3["failed_criteria"]

    too_slow = bench.evaluate_gate(_benchmark(a1_median=1.0))
    assert too_slow["status"] == "negative_result"
    assert "a1_only_speedup_over_full_v4_ge_1.05" in too_slow["failed_criteria"]


def test_source_manifest_detects_changed_file(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text("fixed\n", encoding="utf-8")
    manifest = {
        "source_hashes": {
            "sample": {"path": str(source), "sha256": helper.sha256_file(source)},
        }
    }
    bench.verify_source_manifest(manifest)

    source.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source hash mismatch: sample"):
        bench.verify_source_manifest(manifest)
