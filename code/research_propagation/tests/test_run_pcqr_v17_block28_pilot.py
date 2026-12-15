from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from research_propagation.pcqr_v17_fold_certified_projection import VERSION as V17_CORE_VERSION  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_v11_fold_adapter import ADAPTER_VERSION as V17_ADAPTER_VERSION  # type: ignore[import-untyped]
from research_propagation.run_pcqr_v17_block28_pilot import (  # type: ignore[import-untyped]
    CONSTRUCTION_AUDIT_FOLD_IDS,
    CONSTRUCTION_DEV_FOLD_IDS,
    MODULE_UNIVERSE,
    PilotConfig,
    protocol_manifest,
    run_cpu_preflight,
)


def test_cpu_preflight_binds_disjoint_real_row_hashes_and_versions() -> None:
    result = run_cpu_preflight()

    assert result.status == "pass"
    assert result.mode == "cpu_synthetic_preflight"
    assert result.module_order == MODULE_UNIVERSE
    assert result.protocol_manifest["adapter_version"] == V17_ADAPTER_VERSION
    assert result.protocol_manifest["core_version"] == V17_CORE_VERSION
    assert result.cost_counters.candidate_checkpoint_bytes == 0
    assert result.cost_counters.temporary_checkpoint_bytes == 0
    assert result.cost_counters.cuda_allocated_peak_bytes == 0
    assert result.cost_counters.cuda_reserved_peak_bytes == 0

    for record in (*result.module_records, result.cap_probe):
        dev, audit = record.fold_bindings
        assert dev.fold_ids == CONSTRUCTION_DEV_FOLD_IDS
        assert audit.fold_ids == CONSTRUCTION_AUDIT_FOLD_IDS
        assert set(dev.fold_ids).isdisjoint(audit.fold_ids)
        assert tuple(fold_id for fold_id, _hashes in dev.row_tensor_hashes) == CONSTRUCTION_DEV_FOLD_IDS
        assert tuple(fold_id for fold_id, _hashes in audit.row_tensor_hashes) == CONSTRUCTION_AUDIT_FOLD_IDS
        assert dev.statistics_hash != audit.statistics_hash
        assert dev.accumulator_summary["reconstruction_folds"] == 2
        assert dev.accumulator_summary["terminal_folds"] == 2
        assert audit.accumulator_summary["reconstruction_folds"] == 1
        assert audit.accumulator_summary["terminal_folds"] == 1
        assert record.adapter_version == V17_ADAPTER_VERSION
        assert record.core_version == V17_CORE_VERSION
        assert len(record.certificate_hash) == 64
        assert len(record.fold_certificate_hash) == 64


def test_cpu_preflight_covers_strict_improvement_safe_fallback_and_frontier_cap() -> None:
    result = run_cpu_preflight()
    by_case = {record.case: record for record in result.module_records}

    strict = by_case["strict_dev_improvement"]
    assert strict.fold_status == "optimal"
    assert strict.selected_dev_cost < strict.incumbent_dev_cost
    assert strict.audit_gap_to_incumbent <= 0.0
    assert strict.selected_code_indices == (2,)
    assert strict.selected_scale_group_indices == (1,)

    fallback = by_case["audit_safe_incumbent_fallback"]
    assert fallback.fold_status == "incumbent_fallback"
    assert fallback.fallback_reason == "no_strictly_better_certified_dev_solution"
    assert fallback.selected_dev_cost == pytest.approx(fallback.incumbent_dev_cost)
    assert fallback.selected_audit_cost == pytest.approx(fallback.incumbent_audit_cost)
    assert fallback.audit_gap_to_incumbent == pytest.approx(0.0)
    assert fallback.selected_scale_group_indices == ()

    cap = result.cap_probe
    assert cap.fold_status == "frontier_cap_fallback"
    assert cap.fallback_reason == "frontier_state_hard_cap_exceeded"
    assert cap.selected_dev_cost == pytest.approx(cap.incumbent_dev_cost)
    assert cap.selected_audit_cost == pytest.approx(cap.incumbent_audit_cost)
    assert max(cap.frontier_counts) > cap.max_frontier_states
    assert "approx" not in json.dumps(dataclasses.asdict(cap), sort_keys=True).lower()


def test_protocol_manifest_locks_frontier_policy_and_output_dir(tmp_path: Path) -> None:
    manifest = protocol_manifest(PilotConfig(enforce_code_output_root=False))

    assert manifest["construction_split"]["development_fold_ids"] == CONSTRUCTION_DEV_FOLD_IDS
    assert manifest["construction_split"]["audit_fold_ids"] == CONSTRUCTION_AUDIT_FOLD_IDS
    assert "must not be reported as approximate optimal" in manifest["frontier_cap_policy"]
    assert len(manifest["protocol_manifest_hash"]) == 64

    outside = Path.cwd().parent / "outside_v17_block28_test"
    with pytest.raises(ValueError, match="code/"):
        run_cpu_preflight(PilotConfig(), outside)

    inside = tmp_path / "inside"
    result = run_cpu_preflight(PilotConfig(enforce_code_output_root=False), inside)
    saved = json.loads((inside / "preflight_result.json").read_text(encoding="utf-8"))
    assert saved["status"] == result.status
    assert saved["cap_probe"]["fold_status"] == "frontier_cap_fallback"
