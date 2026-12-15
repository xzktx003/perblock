from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from research_propagation.pcqr_v16_v11_adapter import ADAPTER_VERSION as V16_ADAPTER_VERSION  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_fold_certified_projection import VERSION as V17_CORE_VERSION  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_v11_fold_adapter import ADAPTER_VERSION as V17_ADAPTER_VERSION  # type: ignore[import-untyped]
from research_propagation.pcqr_v18_fold_dominance_precertificate import (  # type: ignore[import-untyped]
    VERSION as V18_PRECERTIFICATE_VERSION,
)
from research_propagation.run_pcqr_v17_statistics_gate_b import (  # type: ignore[import-untyped]
    CONSTRUCTION_AUDIT_FOLD_IDS,
    CONSTRUCTION_DEV_FOLD_IDS,
    FULL_FORWARD_BACKWARD_PASSES,
    MODULE_UNIVERSE,
    StatisticsGateBConfig,
    main,
    protocol_manifest,
    run_cpu_preflight,
)


def test_cpu_preflight_binds_real_statistics_split_and_artifact_policy() -> None:
    result = run_cpu_preflight()

    assert result.status == "pass"
    assert result.mode == "cpu_synthetic_preflight"
    assert result.module_order == MODULE_UNIVERSE
    assert result.cost_counters.cuda_allocated_peak_bytes == 0
    assert result.cost_counters.cuda_reserved_peak_bytes == 0
    assert result.cost_counters.candidate_checkpoint_bytes == 0
    assert result.cost_counters.temporary_checkpoint_bytes == 0
    assert result.cost_counters.hard_materialized_patch_bytes == 0
    assert result.cost_counters.full_model_replays == 0

    for record in result.module_records:
        assert record.dev_binding.fold_ids == CONSTRUCTION_DEV_FOLD_IDS
        assert record.audit_binding.fold_ids == CONSTRUCTION_AUDIT_FOLD_IDS
        assert set(record.dev_binding.fold_ids).isdisjoint(record.audit_binding.fold_ids)
        assert tuple(fold_id for fold_id, _ in record.dev_binding.row_tensor_hashes) == CONSTRUCTION_DEV_FOLD_IDS
        assert tuple(fold_id for fold_id, _ in record.audit_binding.row_tensor_hashes) == CONSTRUCTION_AUDIT_FOLD_IDS
        assert record.dev_binding.statistics_hash != record.audit_binding.statistics_hash
        assert record.dev_binding.statistics_summary["reconstruction_folds"] == 2
        assert record.dev_binding.statistics_summary["terminal_folds"] == 2
        assert record.audit_binding.statistics_summary["reconstruction_folds"] == 1
        assert record.audit_binding.statistics_summary["terminal_folds"] == 1
        assert len(record.dev_binding.metric_hash) == 64
        assert len(record.audit_binding.metric_hash) == 64
        assert len(record.dev_binding.mgda_hash) == 64
        assert len(record.audit_binding.mgda_hash) == 64


def test_v18_skip_survivor_and_mgda_reject_are_explicit() -> None:
    result = run_cpu_preflight()
    by_case = {record.case: record for record in result.module_records}

    skip = by_case["certified_skip_from_real_statistics"]
    assert skip.status == "ok"
    assert skip.v18_decision == "certified_skip"
    assert skip.v17_ran_dp is False
    assert skip.method_comparison.v17_status == "certified_skip_incumbent"
    assert skip.method_comparison.v17_certificate_hash is None
    assert skip.method_comparison.v11_dev_route_hash is not None
    assert skip.method_comparison.v16_dev_joint_hash is not None
    assert skip.method_comparison.support_jaccard_v11_v17 == pytest.approx(1.0)
    assert skip.method_comparison.scale_support_jaccard_v11_v17 == pytest.approx(1.0)
    assert skip.profile_count > 0

    survivor = by_case["survivor_runs_v17"]
    assert survivor.status == "ok"
    assert survivor.v18_decision == "survivor"
    assert survivor.v17_ran_dp is True
    assert survivor.method_comparison.v17_certificate_hash is not None
    assert survivor.method_comparison.v17_selected_dev_cost is not None
    assert survivor.method_comparison.v17_incumbent_dev_cost is not None
    assert survivor.method_comparison.v17_selected_dev_cost < survivor.method_comparison.v17_incumbent_dev_cost
    assert survivor.method_comparison.support_jaccard_v11_v16 is not None
    assert survivor.method_comparison.support_jaccard_v11_v17 is not None
    assert survivor.method_comparison.scale_support_jaccard_v11_v16 is not None
    assert survivor.method_comparison.scale_support_jaccard_v11_v17 is not None

    reject = by_case["mgda_rejected"]
    assert reject.status == "mgda_rejected"
    assert reject.v18_decision is None
    assert reject.v17_ran_dp is False
    assert reject.method_comparison.v11_dev_route_hash is None
    assert reject.method_comparison.v16_dev_joint_hash is None
    assert reject.reject_reason is not None
    assert "MGDA rejected" in reject.reject_reason


def test_protocol_manifest_locks_gate_b_contract_and_versions(tmp_path: Path) -> None:
    manifest = protocol_manifest(StatisticsGateBConfig(enforce_code_output_root=False))

    assert manifest["v16_adapter_version"] == V16_ADAPTER_VERSION
    assert manifest["v17_adapter_version"] == V17_ADAPTER_VERSION
    assert manifest["v17_core_version"] == V17_CORE_VERSION
    assert manifest["v18_precertificate_version"] == V18_PRECERTIFICATE_VERSION
    assert manifest["full_forward_backward_passes"] == FULL_FORWARD_BACKWARD_PASSES
    assert manifest["full_model_replays"] == 0
    assert manifest["artifact_policy"]["hard_materialize_or_apply_qparams"] is False
    assert manifest["artifact_policy"]["candidate_checkpoint_bytes"] == 0
    assert manifest["construction_split"]["development_fold_ids"] == CONSTRUCTION_DEV_FOLD_IDS
    assert manifest["construction_split"]["audit_fold_ids"] == CONSTRUCTION_AUDIT_FOLD_IDS
    assert len(manifest["protocol_manifest_hash"]) == 64

    inside = tmp_path / "inside"
    result = run_cpu_preflight(StatisticsGateBConfig(enforce_code_output_root=False), inside)
    saved = json.loads((inside / "preflight_result.json").read_text(encoding="utf-8"))
    assert saved["status"] == result.status
    assert saved["module_records"][0]["v18_decision"] == "certified_skip"

    outside = Path.cwd().parent / "outside_v17_statistics_gate_b_test"
    with pytest.raises(ValueError, match="code/"):
        run_cpu_preflight(StatisticsGateBConfig(), outside)


def test_cli_default_and_preflight_do_not_require_cuda_or_touch_cuda(tmp_path: Path) -> None:
    assert main([]) == 0
    output_dir = tmp_path / "cli_preflight"
    assert main(["--preflight-only", "--output-dir", str(output_dir)]) == 0
    saved = json.loads((output_dir / "preflight_result.json").read_text(encoding="utf-8"))
    assert saved["cost_counters"]["cuda_allocated_peak_bytes"] == 0
    assert saved["cost_counters"]["candidate_checkpoint_bytes"] == 0
    assert "approx" not in json.dumps(dataclasses.asdict(run_cpu_preflight()), sort_keys=True).lower()

    with pytest.raises(ValueError, match="--protocol"):
        main(["--cuda", "--output-dir", str(tmp_path / "cuda_without_protocol")])
