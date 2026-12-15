from __future__ import annotations

import copy
import hashlib
from typing import Any

import pytest

from research_propagation.validate_pcqr_v11_gate_c_receipt import (  # type: ignore[import-untyped]
    FULL_FORWARD_BACKWARD_PASSES,
    PATCH_FORMAT,
    RECEIPT_VERSION,
    ROUTE_UNIVERSE_MODULES,
    TERMINAL_TOLERANCE,
    TOP_M,
    canonical_json_hash,
    json_artifact_nbytes,
    patch_selfhash,
    receipt_hash,
    result_selfhash,
    route_certificate_hash,
    _routing_protocol_hash,
    validate_v11_gate_c_receipt,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _source_manifest() -> dict[str, str]:
    return {
        "runner": _sha("runner"),
        "streaming_statistics": _sha("streaming_statistics"),
        "global_plan": _sha("global_plan"),
        "global_transaction": _sha("global_transaction"),
        "module_router": _sha("module_router"),
        "base_loader_helper": _sha("base_loader_helper"),
        "runner_test": _sha("runner_test"),
        "v1_preregistered_protocol_json": _sha("v1_json"),
        "v1_preregistered_protocol_report": _sha("v1_report"),
        "v2_protocol_amendment_json": _sha("v2_json"),
        "v2_protocol_amendment_report": _sha("v2_report"),
        "protocol_amendment": "air_pcqr_v11_block28_gate_c_v2_preregistered",
    }


def _protocol() -> dict[str, Any]:
    return {
        "runner_version": "air_pcqr_v11_block28_gate_c_runner_v2",
        "protocol_amendment": "air_pcqr_v11_block28_gate_c_v2_preregistered",
        "model": "Qwen3-4B-Instruct-2507",
        "quantization_backbone": "w3_gptq_packed",
        "block_index": 28,
        "module_universe": list(ROUTE_UNIVERSE_MODULES),
        "top_m": TOP_M,
        "construction_segments": [4, 5, 6],
        "construction_manifest": "/frozen/construction.json",
        "construction_file_sha256": _sha("construction-file"),
        "construction_tensor_sha256": _sha("construction-tensor"),
        "construction_shape": [3, 2048],
        "anchor_model_dir": "/models/anchor",
        "fp_model_dir": "/models/fp",
        "routing_limits": {
            "max_code_flips": 24,
            "max_flip_fraction": 0.01,
            "max_scale_groups": 16,
            "max_scale_fraction": 0.01,
            "max_abs_log_scale_step": 0.125,
            "scale_alpha": 1.0,
        },
        "require_projected_common_descent": True,
        "terminal_reduction": "mean",
        "terminal_tolerance": TERMINAL_TOLERANCE,
        "damping": 1e-6,
        "abs_norm_eps": 1e-12,
        "rel_norm_eps": 0.0,
        "kernel_audit_atol": 0.02,
        "kernel_audit_rtol": 0.02,
        "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
        "full_model_replay_budget": 1,
        "physical_gpu": "2",
        "logical_cuda_device": "cuda:0",
        "hard_constraints": {
            "one_physical_gpu_only": True,
            "candidate_checkpoint_bytes": 0,
            "temporary_checkpoint_bytes": 0,
            "selected_materialized_once": True,
            "restore_qparams_on_exit": True,
            "fallback_success_forbidden": True,
            "controls_not_materialized": True,
        },
    }


def _route(index: int, name: str, delta: float, *, routable: bool = True) -> dict[str, Any]:
    route = {
        "router_version": "air_pcqr_v11_pre_hard_qdq_router_v1",
        "module_name": name,
        "source_current_hash": _sha(f"source-{name}"),
        "anchor_spec_hash": _sha(f"anchor-{name}"),
        "limits": {
            "max_code_flips": 24,
            "max_flip_fraction": 0.01,
            "max_scale_groups": 16,
            "max_scale_fraction": 0.01,
            "max_abs_log_scale_step": 0.125,
            "scale_alpha": 1.0,
        },
        "code_budget": 2,
        "scale_budget": 2,
        "selected_code_indices": [index, index + 10],
        "selected_code_directions": [1, -1],
        "selected_scale_group_indices": [index],
        "selected_scale_log_steps": [-0.01 * (index + 1)],
        "selected_scale_storage_values": [1.0 + index],
        "selected_scale_storage_dtype": "torch.float16",
        "touched_code_budget_boundary": True,
        "touched_scale_budget_boundary": False,
        "target_step_hash": _sha(f"target-{name}"),
        "projected_qparam_step_hash": _sha(f"projected-{name}"),
        "realized_scale_step_hash": _sha(f"realized-{name}"),
        "scale_costs_hash": _sha(f"costs-{name}"),
        "zero_objective": 1.0,
        "surrogate_trial_objective": 1.0 + delta,
        "surrogate_objective_delta": delta,
        "selected_increment_delta": delta,
        "continuous_reconstruction_linear_delta": -0.1,
        "continuous_terminal_linear_delta": -0.1,
        "projected_reconstruction_linear_delta": -0.01,
        "projected_terminal_linear_delta": -0.01,
        "mgda_reason": "test",
        "mgda_lambda": 0.5,
        "mgda_direction_hash": _sha(f"direction-{name}"),
        "mgda_combined_gradient_hash": _sha(f"combined-{name}"),
        "code_coordinate_count": 100,
        "scale_coordinate_count": 100,
        "statistics_reduction_contract": "fold_streaming_fp32_sum_statistics_v1:terminal_fold_mean",
        "routing_statistics_hash": _sha(f"stats-{name}"),
        "routable": routable,
        "reject_reason": None if routable else "surrogate_objective_not_improved",
        "certificate_hash": "",
    }
    route["certificate_hash"] = route_certificate_hash(route)
    return route


def _selected_record(rank: int, route: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": rank,
        "module_name": route["module_name"],
        "route_certificate_hash": route["certificate_hash"],
        "source_current_hash": route["source_current_hash"],
        "anchor_spec_hash": route["anchor_spec_hash"],
        "surrogate_objective_delta_hex": float(route["surrogate_objective_delta"]).hex(),
        "selected_code_events": len(route["selected_code_indices"]),
        "selected_scale_events": len(route["selected_scale_group_indices"]),
    }


def _finalize_result(result: dict[str, Any]) -> dict[str, Any]:
    artifact = result["artifact_bytes"]
    cost = result["cost_counters"]
    for _ in range(12):
        artifact["receipt_json"] = json_artifact_nbytes({key: value for key, value in result.items() if key != "selfhash"})
        cost["result_json_bytes"] = artifact["receipt_json"]
        next_hash = result_selfhash(result)
        if result.get("selfhash") == next_hash:
            return result
        result["selfhash"] = next_hash
    raise AssertionError("test result selfhash did not converge")


def _case() -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = _protocol()
    routes = [_route(index, name, -0.10 + index * 0.01) for index, name in enumerate(ROUTE_UNIVERSE_MODULES)]
    selected = sorted(
        routes,
        key=lambda route: (
            route["surrogate_objective_delta"],
            route["module_name"],
            route["source_current_hash"],
            route["certificate_hash"],
        ),
    )[:TOP_M]
    selected_names = [route["module_name"] for route in selected]
    route_universe_hash = canonical_json_hash(tuple(routes))
    selected_route_hash = canonical_json_hash(tuple(_selected_record(rank, route) for rank, route in enumerate(selected)))
    streaming_statistics_hashes = [
        [route["module_name"], route["routing_statistics_hash"]] for route in routes
    ]
    streaming_statistics_manifest_hash = canonical_json_hash(
        tuple(tuple(item) for item in streaming_statistics_hashes)
    )
    plan_hash = _sha("plan")
    materialized_hashes = [[name, _sha(f"materialized-{name}")] for name in selected_names]
    receipt = {
        "receipt_version": RECEIPT_VERSION,
        "status": "global_commit",
        "plan_hash": plan_hash,
        "route_universe_hash": route_universe_hash,
        "selected_route_hash": selected_route_hash,
        "selected_modules": selected_names,
        "pre_module_hashes": [[name, _sha(f"pre-{name}")] for name in selected_names],
        "snapshotted_modules": selected_names,
        "materialized_hashes": materialized_hashes,
        "hard_gate_results": [[name, {"passed": True, "reason": "pass", "metrics": []}] for name in selected_names],
        "global_hard_gate_result": {"passed": True, "reason": "global_budget_pass", "metrics": []},
        "applied_modules": selected_names,
        "audited_modules": selected_names,
        "restored_modules": [],
        "post_module_hashes": materialized_hashes,
        "counts": {
            "selected_modules": TOP_M,
            "snapshots": TOP_M,
            "materializations": TOP_M,
            "hard_gates": TOP_M,
            "global_hard_gates": 1,
            "applies": TOP_M,
            "packed_kernel_audits": TOP_M,
            "full_model_replays": 1,
            "restores": 0,
        },
        "true_terminal_start": 1.0,
        "true_terminal_end": 1.0 + TERMINAL_TOLERANCE,
        "terminal_tolerance": TERMINAL_TOLERANCE,
        "restored": False,
        "atomic_rollback_verified": False,
        "candidate_checkpoint_bytes": 0,
        "temporary_checkpoint_bytes": 0,
        "failure": None,
        "receipt_hash": "",
    }
    receipt["receipt_hash"] = receipt_hash(receipt)
    source_manifest = _source_manifest()
    model_disk_identity = {"anchor": {"path": "/models/anchor", "sha256": _sha("anchor-disk")}}
    model_disk_identity["model_disk_identity_hash"] = canonical_json_hash(model_disk_identity)
    construction_disk_identity = {"path": "/frozen/construction.json", "sha256": _sha("construction-disk")}
    construction_disk_identity["construction_disk_identity_hash"] = canonical_json_hash(construction_disk_identity)
    formal_identity = {
        "source_manifest": source_manifest,
        "source_manifest_hash": canonical_json_hash(source_manifest),
        "model_disk_identity": model_disk_identity,
        "construction_disk_identity": construction_disk_identity,
    }
    patch = {
        "patch_format": PATCH_FORMAT,
        "plan_hash": plan_hash,
        "receipt_hash": receipt["receipt_hash"],
        "route_universe_hash": route_universe_hash,
        "selected_route_hash": selected_route_hash,
        "streaming_statistics_hashes": copy.deepcopy(streaming_statistics_hashes),
        "streaming_statistics_manifest_hash": streaming_statistics_manifest_hash,
        "model_identity_hash": model_disk_identity["model_disk_identity_hash"],
        "construction_identity_hash": construction_disk_identity["construction_disk_identity_hash"],
        "source_manifest_hash": formal_identity["source_manifest_hash"],
        "routing_protocol_hash": _routing_protocol_hash(protocol),
        "formal_identity": formal_identity,
        "selected_modules": selected_names,
        "materialized_hashes": materialized_hashes,
        "selected_route_payloads": copy.deepcopy(selected),
        "route_universe": copy.deepcopy(routes),
        "candidate_checkpoint_bytes": 0,
        "temporary_checkpoint_bytes": 0,
        "patch_selfhash": "",
    }
    patch["patch_selfhash"] = patch_selfhash(patch)
    result = {
        "runner": protocol["runner_version"],
        "mode": "cuda_pilot",
        "status": "global_commit",
        "protocol": protocol,
        "formal_identity": formal_identity,
        "counts": {
            "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
            "full_model_replays": 1,
            "replay_forward": 3,
            "materializations_receipt": TOP_M,
            "candidate_checkpoint_bytes": 0,
            "temporary_checkpoint_bytes": 0,
        },
        "receipt": receipt,
        "sparse_patch": patch,
        "route_universe": copy.deepcopy(routes),
        "streaming_statistics_hashes": copy.deepcopy(streaming_statistics_hashes),
        "streaming_statistics_manifest_hash": streaming_statistics_manifest_hash,
        "restored": False,
        "failure": None,
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
        "cost_counters": {
            "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
            "full_model_replays": 1,
            "candidate_checkpoint_bytes": 0,
            "temporary_checkpoint_bytes": 0,
            "result_json_bytes": 0,
        },
        "source_hashes": source_manifest,
        "selfhash": "",
    }
    _finalize_result(result)
    return protocol, result


def _validate(result: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    return validate_v11_gate_c_receipt(result, protocol=protocol, verify_current_sources=False)


def test_valid_formal_gate_c_result_is_authorized_without_loading_cuda() -> None:
    protocol, result = _case()
    validation = _validate(result, protocol)

    assert validation["receipt_integrity_and_execution_contract_passed"] is True
    assert validation["formal_gate_c_success_authorized"] is True
    assert validation["heldout_quality_claim_allowed"] is False
    assert validation["errors"] == []


@pytest.mark.parametrize(
    ("mutate", "check_name"),
    [
        (lambda result: result["receipt"].__setitem__("receipt_hash", _sha("bad")), "receipt_hash_fixpoint"),
        (lambda result: result["receipt"]["counts"].__setitem__("materializations", 3), "materialization_and_replay_budgets"),
        (lambda result: result["sparse_patch"]["route_universe"].reverse(), "seven_module_route_universe_complete"),
        (lambda result: result["sparse_patch"].__setitem__("route_universe_hash", _sha("bad-universe")), "patch_route_hash_bindings"),
        (lambda result: result["sparse_patch"].__setitem__("selected_route_hash", _sha("bad-selection")), "patch_route_hash_bindings"),
        (
            lambda result: result["sparse_patch"]["route_universe"][0]["limits"].__setitem__("max_code_flips", 25),
            "route_protocol_bindings",
        ),
        (lambda result: result["receipt"].__setitem__("terminal_tolerance", TERMINAL_TOLERANCE + 1e-9), "terminal_nll_tolerance_frozen"),
        (lambda result: result["formal_identity"]["model_disk_identity"].__setitem__("sha256", _sha("bad-model")), "plan_receipt_patch_bindings"),
        (lambda result: result["artifact_bytes"].__setitem__("receipt_json", 1), "result_hash_and_artifact_bytes_fixpoint"),
    ],
)
def test_attacks_on_hash_count_order_tolerance_identity_and_bytes_are_rejected(
    mutate: Any,
    check_name: str,
) -> None:
    protocol, result = _case()
    attacked = copy.deepcopy(result)
    mutate(attacked)

    validation = _validate(attacked, protocol)

    assert validation["receipt_integrity_and_execution_contract_passed"] is False
    assert validation["checks"][check_name] is False


def test_sparse_patch_selected_route_payload_must_match_full_route_universe() -> None:
    protocol, result = _case()
    result["sparse_patch"]["selected_route_payloads"][0]["selected_code_indices"] = [99]
    result["sparse_patch"]["patch_selfhash"] = patch_selfhash(result["sparse_patch"])
    _finalize_result(result)

    validation = _validate(result, protocol)

    assert validation["receipt_integrity_and_execution_contract_passed"] is False
    assert validation["checks"]["sparse_patch_selected_payloads_match_universe"] is False


def test_false_synthetic_preflight_success_is_rejected_even_when_hashes_are_updated() -> None:
    protocol, result = _case()
    result["mode"] = "cpu_synthetic_preflight"
    _finalize_result(result)

    validation = _validate(result, protocol)

    assert validation["receipt_integrity_and_execution_contract_passed"] is False
    assert validation["checks"]["formal_success_not_synthetic_preflight"] is False


def test_missing_full_route_universe_is_rejected_as_not_externally_replayable() -> None:
    protocol, result = _case()
    result.pop("route_universe")
    result["sparse_patch"].pop("route_universe")
    result["sparse_patch"]["patch_selfhash"] = patch_selfhash(result["sparse_patch"])
    _finalize_result(result)

    validation = _validate(result, protocol)

    assert validation["receipt_integrity_and_execution_contract_passed"] is False
    assert validation["checks"]["seven_module_route_universe_complete"] is False


def test_resigned_unselected_route_statistics_hash_is_rejected_by_external_manifest() -> None:
    protocol, result = _case()
    route = result["sparse_patch"]["route_universe"][2]
    route["routing_statistics_hash"] = _sha("forged-statistics")
    route["certificate_hash"] = route_certificate_hash(route)
    recomputed_universe_hash = canonical_json_hash(tuple(result["sparse_patch"]["route_universe"]))
    result["receipt"]["route_universe_hash"] = recomputed_universe_hash
    result["receipt"]["receipt_hash"] = receipt_hash(result["receipt"])
    result["sparse_patch"]["route_universe_hash"] = recomputed_universe_hash
    result["sparse_patch"]["receipt_hash"] = result["receipt"]["receipt_hash"]
    result["sparse_patch"]["patch_selfhash"] = patch_selfhash(result["sparse_patch"])
    _finalize_result(result)

    validation = _validate(result, protocol)

    assert validation["receipt_integrity_and_execution_contract_passed"] is False
    assert validation["checks"]["streaming_statistics_manifest_binding"] is False
