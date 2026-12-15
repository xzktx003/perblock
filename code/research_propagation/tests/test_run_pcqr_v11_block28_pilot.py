from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    MaterializedSlice,
    SliceState,
    terminal_weight_gradients,
)
from research_propagation.pcqr_v11_global_plan import build_global_route_plan
from research_propagation.pcqr_v11_global_transaction import materialize_route_certificate
from research_propagation.run_pcqr_v11_block28_pilot import (
    CONSTRUCTION_SEGMENTS,
    FULL_FORWARD_BACKWARD_PASSES,
    LOGICAL_CUDA_DEVICE,
    MODEL_NAME,
    MODULE_UNIVERSE,
    PHYSICAL_GPU,
    PROTOCOL_AMENDMENT,
    TERMINAL_REDUCTION,
    TERMINAL_TOLERANCE,
    TOP_M,
    LiveStreamingFoldCollector,
    PilotConfig,
    _build_synthetic_universe,
    _identity_kwargs,
    _make_sparse_patch,
    control_diagnostics_from_scalars,
    control_diagnostics_from_routes,
    finalize_result_stable,
    insufficient_eligible_result,
    metric_dual_norm,
    prepare_exclusive_output_dir,
    protocol_manifest,
    route_from_patch_payload,
    run_cpu_preflight,
    run_cuda_pilot,
    source_manifest,
    source_manifest_hash,
    terminal_weight_grad_from_qparam_gradient,
    validate_protocol_manifest,
    validate_sparse_patch,
)


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state() -> SliceState:
    anchor = AnchorW3(
        codes=torch.tensor([[3, 2, 4, 3]], dtype=torch.int64),
        scales=torch.tensor([[1.0, -0.5]], dtype=torch.float32),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
        deployment_dtype=torch.float32,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone(current))


def test_protocol_freezes_block28_universe_v2_tolerance_and_cost_constraints() -> None:
    manifest = protocol_manifest()

    assert manifest["model"] == MODEL_NAME == "Qwen3-4B-Instruct-2507"
    assert manifest["protocol_amendment"] == PROTOCOL_AMENDMENT
    assert tuple(manifest["module_universe"]) == MODULE_UNIVERSE
    assert MODULE_UNIVERSE == (
        "model.layers.28.self_attn.q_proj",
        "model.layers.28.self_attn.k_proj",
        "model.layers.28.self_attn.v_proj",
        "model.layers.28.self_attn.o_proj",
        "model.layers.28.mlp.gate_proj",
        "model.layers.28.mlp.up_proj",
        "model.layers.28.mlp.down_proj",
    )
    assert manifest["top_m"] == TOP_M == 2
    assert tuple(manifest["construction_segments"]) == CONSTRUCTION_SEGMENTS == (4, 5, 6)
    assert manifest["terminal_reduction"] == TERMINAL_REDUCTION == "mean"
    assert manifest["terminal_tolerance"] == TERMINAL_TOLERANCE == 0.004987541511038968
    assert manifest["kernel_audit_atol"] == 0.02
    assert manifest["kernel_audit_rtol"] == 0.02
    assert manifest["full_forward_backward_passes"] == FULL_FORWARD_BACKWARD_PASSES == 3
    assert manifest["physical_gpu"] == PHYSICAL_GPU == "2"
    assert manifest["logical_cuda_device"] == LOGICAL_CUDA_DEVICE == "cuda:0"
    assert manifest["hard_constraints"]["candidate_checkpoint_bytes"] == 0
    assert manifest["hard_constraints"]["temporary_checkpoint_bytes"] == 0
    assert manifest["hard_constraints"]["controls_not_materialized"] is True
    validate_protocol_manifest(manifest)


def test_source_manifest_hash_binds_actual_source_files() -> None:
    manifest = source_manifest()
    assert {"runner", "streaming_statistics", "global_plan", "global_transaction", "module_router", "base_loader_helper"}.issubset(manifest)
    assert {
        "v1_preregistered_protocol_json",
        "v1_preregistered_protocol_report",
        "v2_protocol_amendment_json",
        "v2_protocol_amendment_report",
    }.issubset(manifest)
    assert all(len(value) == 64 for key, value in manifest.items() if key != "protocol_amendment")
    assert len(source_manifest_hash()) == 64


def test_cpu_preflight_builds_all_streaming_certificates_and_marks_counts_simulated() -> None:
    result = run_cpu_preflight()

    assert result.mode == "cpu_synthetic_preflight"
    assert result.status == "global_commit"
    assert result.module_order == MODULE_UNIVERSE
    assert len(result.route_certificate_hashes) == len(MODULE_UNIVERSE)
    assert len(result.streaming_statistics_hashes) == len(MODULE_UNIVERSE)
    assert len(result.selected_modules) == TOP_M
    assert result.receipt.selected_modules == result.selected_modules
    assert result.receipt.counts.materializations == TOP_M
    assert result.receipt.candidate_checkpoint_bytes == 0
    assert result.receipt.temporary_checkpoint_bytes == 0
    assert len(result.plan_hash) == 64
    assert len(result.certificate_manifest_hash) == 64
    assert result.preflight_count_semantics["kind"] == "synthetic_cpu_protocol_contract_not_formal_measurement"
    assert result.preflight_count_semantics["contract_full_forward_backward_passes"] == 3

    costs = result.cost_counters
    assert costs.full_forward_backward_passes == 0
    assert costs.full_model_replays == 0
    assert costs.candidate_checkpoint_bytes == 0
    assert costs.temporary_checkpoint_bytes == 0
    assert costs.cuda_allocated_peak_bytes == 0
    assert costs.cuda_reserved_peak_bytes == 0
    assert costs.accumulator_bytes > 0
    assert costs.route_json_bytes > 0
    assert costs.patch_json_bytes > 0
    assert costs.route_certificate_json_bytes > 0


def test_control_diagnostics_freeze_budget_matched_top2_without_randomness() -> None:
    diagnostics = control_diagnostics_from_scalars(
        {
            "m0": {"local_error": 4.0, "terminal_norm": 1.0, "bound_product": 2.0},
            "m1": {"local_error": 1.0, "terminal_norm": 5.0, "bound_product": 5.0},
            "m2": {"local_error": 9.0, "terminal_norm": 2.0, "bound_product": 6.0},
        },
        fixed_o_proj="m1",
    )
    assert diagnostics["top2"]["local_error"] == ("m2", "m0")
    assert diagnostics["top2"]["terminal_norm"] == ("m1", "m2")
    assert diagnostics["top2"]["bound_product"] == ("m2", "m1")
    assert diagnostics["fixed_o_proj"] == "m1"
    assert len(diagnostics["control_manifest_hash"]) == 64


def test_terminal_weight_grad_reconstruction_matches_core_gradient() -> None:
    state = _state()
    terminal_weight_grad = torch.tensor([[0.2, -0.1, 0.3, -0.4]], dtype=torch.float32)
    qparam_grad = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    reconstructed = terminal_weight_grad_from_qparam_gradient(state, qparam_grad)
    assert torch.allclose(reconstructed, terminal_weight_grad)


def test_live_streaming_collector_streams_folds_and_tracks_x_cache_bytes() -> None:
    state = _state()
    collector = LiveStreamingFoldCollector.create(states={"m0": state}, fp_weights={"m0": torch.zeros_like(state.current.hard_weight)})
    x0 = torch.eye(4, dtype=torch.float32)
    x1 = torch.ones((2, 4), dtype=torch.float32)
    collector.add_forward_fold("m0", x0)
    collector.add_backward_fold("m0", torch.ones_like(state.current.hard_weight), token_count=x0.shape[0])
    collector.assert_fold_counts(1)
    collector.add_forward_fold("m0", x1)
    collector.add_backward_fold("m0", torch.zeros_like(state.current.hard_weight), token_count=x1.shape[0])
    collector.assert_fold_counts(2)

    expected_cache_bytes = x0.numel() * x0.element_size() + x1.numel() * x1.element_size()
    assert collector.temporary_x_cache_peak_bytes == expected_cache_bytes
    assert collector.terminal_grad_retained_bytes == 0
    assert collector.accumulators["m0"].reconstruction_folds == 2
    assert collector.accumulators["m0"].terminal_folds == 2


def test_control_diagnostics_use_metric_dual_norm_and_eligible_filtering() -> None:
    from research_propagation.pareto_code_proximal_refinement import ArrowheadPullbackMetric

    metric = ArrowheadPullbackMetric(
        d=torch.tensor([[[4.0, 1.0]]]),
        c=torch.tensor([[[0.0, 0.0]]]),
        a=torch.tensor([[1.0]]),
        group_size=2,
    )
    gradient = torch.tensor([4.0, 0.0, 0.0])
    assert metric_dual_norm(gradient, metric) == pytest.approx(2.0)
    assert float(torch.linalg.vector_norm(gradient).item()) == pytest.approx(4.0)

    diagnostics = control_diagnostics_from_routes(
        {
            "eligible_high": {"eligible": True, "local_error": 1.0, "terminal_norm": 2.0, "bound_product": 2.0},
            "ineligible": {"eligible": False, "local_error": 99.0, "terminal_norm": 99.0, "bound_product": 99.0},
            "eligible_low": {"eligible": True, "local_error": 2.0, "terminal_norm": 1.0, "bound_product": 1.414},
        }
    )
    assert diagnostics["eligible_modules"] == ("eligible_high", "eligible_low")
    assert "ineligible" not in diagnostics["top2"]["local_error"]


def test_sparse_patch_replays_selected_routes_to_receipt_hashes() -> None:
    states, routes, _accumulators = _build_synthetic_universe()
    plan = build_global_route_plan(
        routes,
        route_states=states,
        expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
        module_order=tuple(states),
        top_m=TOP_M,
        require_projected_common_descent=True,
        **_identity_kwargs(),
    )
    receipt = run_cpu_preflight().receipt
    patch = _make_sparse_patch(plan, receipt, routes=routes, formal_identity={"test": "synthetic"})

    assert len(patch["patch_selfhash"]) == 64
    assert tuple(payload["module_name"] for payload in patch["route_universe"]) == tuple(states)
    assert patch["route_universe_hash"] == receipt.route_universe_hash
    assert patch["selected_route_hash"] == receipt.selected_route_hash
    assert patch["streaming_statistics_manifest_hash"]
    assert tuple(name for name, _hash in patch["streaming_statistics_hashes"]) == tuple(states)
    universe_by_name = {payload["module_name"]: payload for payload in patch["route_universe"]}
    assert all(
        payload == universe_by_name[payload["module_name"]]
        for payload in patch["selected_route_payloads"]
    )
    validate_sparse_patch(patch, states=states)
    materialized_hashes = dict(receipt.materialized_hashes)
    for payload in patch["selected_route_payloads"]:
        route = route_from_patch_payload(payload)
        materialized = materialize_route_certificate(states[route.module_name], route)
        assert states[route.module_name].full_hash(materialized) == materialized_hashes[route.module_name]


def test_insufficient_eligible_branch_is_reject_not_hardfail() -> None:
    _states, routes, _accumulators = _build_synthetic_universe()
    noneligible = tuple(
        dataclasses.replace(
            route,
            routable=False,
            projected_reconstruction_linear_delta=1.0,
            projected_terminal_linear_delta=1.0,
        )
        for route in routes
    )
    result = insufficient_eligible_result(routes=noneligible, top_m=TOP_M)
    assert result["status"] == "reject"
    assert result["failure"] == "insufficient_eligible"
    assert result["eligible_modules"] == ()


def test_stable_finalizer_selfhash_and_bytes_are_recomputable() -> None:
    result = {
        "status": "hard_fail",
        "artifact_bytes": {"candidate_checkpoint": 0, "temporary_checkpoint": 0},
        "cost_counters": {"result_json_bytes": 0},
    }
    finalized = finalize_result_stable(result)
    without_selfhash = {key: value for key, value in finalized.items() if key != "selfhash"}
    from research_propagation.run_pcqr_v102_single_module import canonical_json_hash

    assert finalized["selfhash"] == canonical_json_hash(without_selfhash)
    assert finalized["artifact_bytes"]["receipt_json"] == finalized["cost_counters"]["result_json_bytes"]
    assert finalized["artifact_bytes"]["receipt_json"] == len(
        json.dumps(without_selfhash, indent=2, sort_keys=True, default=str).encode("utf-8")
    ) + 1


def test_protocol_validator_rejects_drift() -> None:
    manifest = protocol_manifest()
    changed = {**manifest, "top_m": 3}

    with pytest.raises(ValueError, match="Top-M"):
        validate_protocol_manifest(changed)

    changed = {**manifest, "terminal_tolerance": 1e-4}
    with pytest.raises(ValueError, match="terminal tolerance"):
        validate_protocol_manifest(changed)


def test_output_directory_must_be_under_code_by_default() -> None:
    with pytest.raises(ValueError, match="code/"):
        prepare_exclusive_output_dir(Path.cwd().parent / "outside_v11_gate_c", PilotConfig())


def test_cuda_pilot_rejects_bad_environment_with_hard_fail_receipt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    out = tmp_path / "bad_env"
    result = run_cuda_pilot(PilotConfig(enforce_code_output_root=False), out)

    assert result["status"] == "hard_fail"
    assert "CUDA_VISIBLE_DEVICES" in result["failure"]
    assert result["artifact_bytes"]["candidate_checkpoint"] == 0
    assert result["artifact_bytes"]["temporary_checkpoint"] == 0
    assert len(result["selfhash"]) == 64
    saved = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert saved["selfhash"] == result["selfhash"]
