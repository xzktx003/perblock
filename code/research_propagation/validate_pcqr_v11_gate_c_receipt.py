#!/usr/bin/env python3
"""Validate an AIR-PCQR V11 Gate C formal CUDA result receipt.

This is an external artifact validator.  It never loads a model, constructs a
CUDA tensor, or trusts a successful runner status by itself.  Instead it checks
that a formal result, its nested transaction receipt, and its sparse patch bind
the frozen protocol/source/model/construction identities and expose enough
route-universe evidence to recompute the deterministic Top-2 selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from research_propagation.validate_pcqr_v102_cuda_receipt import sha256_file, write_json_exclusive  # type: ignore[import-untyped]


VALIDATOR_VERSION = "air_pcqr_v11_gate_c_receipt_validator_v1"
ROUTE_UNIVERSE_MODULES = (
    "model.layers.28.self_attn.q_proj",
    "model.layers.28.self_attn.k_proj",
    "model.layers.28.self_attn.v_proj",
    "model.layers.28.self_attn.o_proj",
    "model.layers.28.mlp.gate_proj",
    "model.layers.28.mlp.up_proj",
    "model.layers.28.mlp.down_proj",
)
TOP_M = 2
FULL_FORWARD_BACKWARD_PASSES = 3
FULL_MODEL_REPLAY_BUDGET = 1
TERMINAL_TOLERANCE = 0.004987541511038968
PATCH_FORMAT = "air_pcqr_v11_sparse_route_patch_v1"
RECEIPT_VERSION = "air_pcqr_v11_atomic_global_transaction_receipt_v1"
PLAN_VERSION = "air_pcqr_v11_global_route_plan_v1"
ROUTER_VERSION = "air_pcqr_v11_pre_hard_qdq_router_v1"
TRANSACTION_CONTRACT_VERSION = "air_pcqr_v11_atomic_global_transaction_v1"
SELECTION_POLICY = (
    "eligible:routable_and_negative_surrogate_delta;"
    "optional_gate:projected_reconstruction_and_terminal_nonpositive;"
    "sort:surrogate_delta,module_name,source_current_hash,certificate_hash;"
    "take:top_m_prefix"
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RUNNER_SOURCE_PATHS = {
    "runner": Path("code/research_propagation/run_pcqr_v11_block28_pilot.py"),
    "streaming_statistics": Path("code/research_propagation/pcqr_v11_streaming_statistics.py"),
    "global_plan": Path("code/research_propagation/pcqr_v11_global_plan.py"),
    "global_transaction": Path("code/research_propagation/pcqr_v11_global_transaction.py"),
    "module_router": Path("code/research_propagation/pcqr_v11_module_router.py"),
    "base_loader_helper": Path("code/research_propagation/run_pcqr_v102_single_module.py"),
    "runner_test": Path("code/research_propagation/tests/test_run_pcqr_v11_block28_pilot.py"),
}
PREREGISTERED_SOURCE_PATHS = {
    "v1_preregistered_protocol_json": Path(
        "code/research_propagation/results/pcqr_v11_block28_gate_c_preregister_20260916-112720/protocol.json"
    ),
    "v1_preregistered_protocol_report": Path(
        "report/pcqr_v11_block28_gate_c_preregistered_protocol_20260916-112720.md"
    ),
    "v2_protocol_amendment_json": Path(
        "code/research_propagation/results/pcqr_v11_block28_gate_c_preregister_v2_20260916-113618/protocol_amendment.json"
    ),
    "v2_protocol_amendment_report": Path(
        "report/pcqr_v11_block28_gate_c_preregister_v2_amendment_20260916-113618.md"
    ),
}


def canonical_json_hash(value: object) -> str:
    """Hash JSON with the same canonicalization used by V11 plan/patch code."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def result_selfhash(result: dict[str, Any]) -> str:
    """Recompute the runner's result selfhash, excluding the selfhash field."""

    return canonical_json_hash({key: value for key, value in result.items() if key != "selfhash"})


def json_artifact_nbytes(value: object) -> int:
    return len(json.dumps(value, indent=2, sort_keys=True, default=str).encode("utf-8")) + 1


def route_certificate_hash(route: dict[str, Any]) -> str:
    payload = dict(route)
    payload.pop("certificate_hash", None)
    return canonical_json_hash(payload)


def patch_selfhash(patch: dict[str, Any]) -> str:
    payload = dict(patch)
    payload.pop("patch_selfhash", None)
    return canonical_json_hash(payload)


def receipt_hash(receipt: dict[str, Any]) -> str:
    payload = dict(receipt)
    payload.pop("receipt_hash", None)
    return canonical_json_hash(payload)


class _Audit:
    def __init__(self) -> None:
        self.checks: dict[str, bool] = {}
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def check(self, name: str, condition: bool, message: str) -> bool:
        passed = bool(condition)
        self.checks[name] = self.checks.get(name, True) and passed
        if not passed:
            self.errors.append(message)
        return passed

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _float_or_none(value: Any) -> float | None:
    if not _finite(value):
        return None
    return float(value)


def _same_number(lhs: Any, rhs: float) -> bool:
    return _finite(lhs) and math.isclose(float(lhs), rhs, rel_tol=0.0, abs_tol=0.0)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _source_manifest_hash(source_manifest: dict[str, Any]) -> str:
    return canonical_json_hash(source_manifest)


def _routing_protocol_hash(protocol: dict[str, Any]) -> str:
    return canonical_json_hash(
        {
            "limits": protocol.get("routing_limits"),
            "terminal_reduction": protocol.get("terminal_reduction"),
            "terminal_tolerance": protocol.get("terminal_tolerance"),
            "damping": protocol.get("damping"),
            "abs_norm_eps": protocol.get("abs_norm_eps"),
            "rel_norm_eps": protocol.get("rel_norm_eps"),
            "top_m": protocol.get("top_m"),
            "require_projected_common_descent": protocol.get("require_projected_common_descent"),
        }
    )


def _embedded_identity_hash(identity: dict[str, Any], hash_key: str) -> str:
    return canonical_json_hash({key: value for key, value in identity.items() if key != hash_key})


def _route_universe(result: dict[str, Any], patch: dict[str, Any]) -> list[dict[str, Any]]:
    for owner in (patch, result):
        universe = owner.get("route_universe")
        if isinstance(universe, list):
            return [route for route in universe if isinstance(route, dict)]
    return []


def _selected_payloads(patch: dict[str, Any]) -> list[dict[str, Any]]:
    return [payload for payload in _list(patch.get("selected_route_payloads")) if isinstance(payload, dict)]


def _route_universe_hash(routes: list[dict[str, Any]], module_order: tuple[str, ...]) -> str | None:
    by_name = {str(route.get("module_name")): route for route in routes}
    if set(by_name) != set(module_order):
        return None
    return canonical_json_hash(tuple(by_name[name] for name in module_order))


def _selected_record(rank: int, route: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": rank,
        "module_name": route.get("module_name"),
        "route_certificate_hash": route.get("certificate_hash"),
        "source_current_hash": route.get("source_current_hash"),
        "anchor_spec_hash": route.get("anchor_spec_hash"),
        "surrogate_objective_delta_hex": float(route.get("surrogate_objective_delta", 0.0)).hex(),
        "selected_code_events": len(_list(route.get("selected_code_indices"))),
        "selected_scale_events": len(_list(route.get("selected_scale_group_indices"))),
    }


def _eligible(route: dict[str, Any], *, require_projected_common_descent: bool) -> bool:
    if route.get("routable") is not True:
        return False
    if not _finite(route.get("surrogate_objective_delta")) or float(route["surrogate_objective_delta"]) >= 0:
        return False
    if not require_projected_common_descent:
        return True
    reconstruction = route.get("projected_reconstruction_linear_delta")
    terminal = route.get("projected_terminal_linear_delta")
    reconstruction_float = _float_or_none(reconstruction)
    terminal_float = _float_or_none(terminal)
    if reconstruction_float is None or terminal_float is None:
        return False
    return reconstruction_float <= 0 and terminal_float <= 0


def _selected_records_hash(routes: list[dict[str, Any]]) -> str:
    return canonical_json_hash(tuple(_selected_record(rank, route) for rank, route in enumerate(routes)))


def _hash_pairs(value: Any) -> dict[str, str]:
    pairs: dict[str, str] = {}
    if not isinstance(value, list):
        return pairs
    for item in value:
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], str):
            pairs[item[0]] = item[1]
    return pairs


def _validate_protocol(audit: _Audit, protocol: dict[str, Any]) -> tuple[str, ...]:
    module_universe = tuple(str(item) for item in _list(protocol.get("module_universe")))
    audit.check(
        "frozen_protocol_gate_c_constants",
        protocol.get("top_m") == TOP_M
        and module_universe == ROUTE_UNIVERSE_MODULES
        and protocol.get("require_projected_common_descent") is True
        and protocol.get("full_forward_backward_passes") == FULL_FORWARD_BACKWARD_PASSES
        and protocol.get("full_model_replay_budget") == FULL_MODEL_REPLAY_BUDGET
        and _same_number(protocol.get("terminal_tolerance"), TERMINAL_TOLERANCE)
        and protocol.get("hard_constraints", {}).get("candidate_checkpoint_bytes") == 0
        and protocol.get("hard_constraints", {}).get("temporary_checkpoint_bytes") == 0
        and protocol.get("hard_constraints", {}).get("fallback_success_forbidden") is True,
        "frozen V11 Gate C protocol constants drifted",
    )
    audit.check(
        "kernel_audit_tolerances_frozen",
        _same_number(protocol.get("kernel_audit_atol"), 0.02) and _same_number(protocol.get("kernel_audit_rtol"), 0.02),
        "packed-kernel audit tolerances drifted",
    )
    return module_universe


def _validate_sources(
    audit: _Audit,
    formal_identity: dict[str, Any],
    result: dict[str, Any],
    patch: dict[str, Any],
    *,
    repo_root: Path,
    verify_current_sources: bool,
) -> None:
    source_manifest = _dict(formal_identity.get("source_manifest"))
    source_hash = formal_identity.get("source_manifest_hash")
    audit.check(
        "source_manifest_hash_fixpoint",
        bool(source_manifest) and _is_sha256(source_hash) and _source_manifest_hash(source_manifest) == source_hash,
        "formal source manifest hash is missing or not recomputable",
    )
    audit.check(
        "source_hash_bindings",
        result.get("source_hashes") == source_manifest
        and patch.get("source_manifest_hash") == source_hash
        and _dict(result.get("receipt")).get("source_manifest_hash", source_hash) == source_hash,
        "result/patch/receipt source hashes do not bind the frozen source manifest",
    )
    if verify_current_sources and source_manifest:
        for key, relative in {**RUNNER_SOURCE_PATHS, **PREREGISTERED_SOURCE_PATHS}.items():
            path = repo_root / relative
            audit.check(
                "current_sources_match_frozen",
                path.is_file() and sha256_file(path) == source_manifest.get(key),
                f"current source/protocol artifact differs from frozen V11 manifest: {relative}",
            )


def _validate_route(route: dict[str, Any], audit: _Audit, protocol: dict[str, Any]) -> None:
    audit.check(
        "route_certificate_hashes",
        route.get("router_version") == ROUTER_VERSION
        and _is_sha256(route.get("certificate_hash"))
        and route.get("certificate_hash") == route_certificate_hash(route),
        f"route certificate hash/version mismatch: {route.get('module_name')}",
    )
    audit.check(
        "route_identity_hashes",
        all(
            _is_sha256(route.get(key))
            for key in (
                "source_current_hash",
                "anchor_spec_hash",
                "target_step_hash",
                "projected_qparam_step_hash",
                "realized_scale_step_hash",
                "scale_costs_hash",
                "mgda_direction_hash",
                "mgda_combined_gradient_hash",
                "routing_statistics_hash",
            )
        ),
        f"route certificate identity hash is non-canonical: {route.get('module_name')}",
    )
    audit.check(
        "route_protocol_bindings",
        route.get("limits") == protocol.get("routing_limits")
        and route.get("statistics_reduction_contract")
        == f"fold_streaming_fp32_sum_statistics_v1:terminal_fold_{protocol.get('terminal_reduction')}",
        f"route limits or streaming reduction contract drifted: {route.get('module_name')}",
    )
    code_indices = _list(route.get("selected_code_indices"))
    scale_indices = _list(route.get("selected_scale_group_indices"))
    code_directions = _list(route.get("selected_code_directions"))
    scale_steps = _list(route.get("selected_scale_log_steps"))
    scale_values = _list(route.get("selected_scale_storage_values"))
    code_count = route.get("code_coordinate_count")
    scale_count = route.get("scale_coordinate_count")
    audit.check(
        "route_sparse_support_canonical",
        isinstance(code_count, int)
        and isinstance(scale_count, int)
        and code_indices == sorted(set(code_indices))
        and scale_indices == sorted(set(scale_indices))
        and len(code_indices) == len(code_directions)
        and len(scale_indices) == len(scale_steps) == len(scale_values)
        and all(isinstance(index, int) and 0 <= index < code_count for index in code_indices)
        and all(isinstance(index, int) and 0 <= index < scale_count for index in scale_indices)
        and all(direction in (-1, 1) for direction in code_directions)
        and all(_finite(step) for step in scale_steps)
        and all(_finite(value) and float(value) != 0.0 for value in scale_values),
        f"route sparse support is not canonical or in range: {route.get('module_name')}",
    )


def _validate_universe_and_selection(
    audit: _Audit,
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    patch: dict[str, Any],
    result: dict[str, Any],
    *,
    module_universe: tuple[str, ...],
) -> list[dict[str, Any]]:
    routes = _route_universe(result, patch)
    route_names = tuple(str(route.get("module_name")) for route in routes)
    by_name = {str(route.get("module_name")): route for route in routes}
    universe_complete = audit.check(
        "seven_module_route_universe_complete",
        len(routes) == len(module_universe) == 7 and route_names == module_universe and set(by_name) == set(module_universe),
        "complete seven-module V11 route universe is missing or out of frozen order",
    )
    for route in routes:
        _validate_route(route, audit, protocol)

    require_descent = bool(result.get("require_projected_common_descent", True))
    eligible = [route for route in routes if _eligible(route, require_projected_common_descent=require_descent)]
    expected_selected = sorted(
        eligible,
        key=lambda route: (
            float(route["surrogate_objective_delta"]),
            str(route.get("module_name")),
            str(route.get("source_current_hash")),
            str(route.get("certificate_hash")),
        ),
    )[:TOP_M]
    selected_names = tuple(str(route.get("module_name")) for route in expected_selected)
    receipt_selected = tuple(str(item) for item in _list(receipt.get("selected_modules")))
    patch_selected = tuple(str(item) for item in _list(patch.get("selected_modules")))
    audit.check(
        "top2_eligible_selection_replay",
        len(eligible) >= TOP_M
        and receipt_selected == selected_names
        and patch_selected == selected_names
        and len(selected_names) == TOP_M,
        "selected modules are not the deterministic Top-2 eligible routes",
    )
    recomputed_universe_hash = _route_universe_hash(routes, module_universe) if universe_complete else None
    recomputed_selected_hash = _selected_records_hash(expected_selected)
    audit.check(
        "route_universe_hash_replay",
        receipt.get("route_universe_hash") == recomputed_universe_hash,
        "receipt route-universe hash is not recomputable from the full universe artifact",
    )
    audit.check(
        "selected_route_hash_replay",
        receipt.get("selected_route_hash") == recomputed_selected_hash,
        "receipt selected-route hash is not recomputable from Top-2 selected route records",
    )
    audit.check(
        "patch_route_hash_bindings",
        patch.get("route_universe_hash") == receipt.get("route_universe_hash") == recomputed_universe_hash
        and patch.get("selected_route_hash") == receipt.get("selected_route_hash") == recomputed_selected_hash,
        "patch route-universe or selected-route hash does not bind the receipt and recomputed routes",
    )

    route_payloads = _selected_payloads(patch)
    audit.check(
        "sparse_patch_selected_payloads_match_universe",
        len(route_payloads) == len(expected_selected)
        and all(payload == by_name.get(str(payload.get("module_name"))) for payload in route_payloads)
        and tuple(str(payload.get("module_name")) for payload in route_payloads) == selected_names,
        "sparse patch selected payloads do not independently replay to the selected route universe entries",
    )
    audit.check(
        "routing_protocol_hash_binding",
        patch.get("routing_protocol_hash") == _routing_protocol_hash(protocol),
        "sparse patch routing protocol hash does not bind the frozen protocol manifest",
    )
    result_statistics = _hash_pairs(result.get("streaming_statistics_hashes"))
    patch_statistics = _hash_pairs(patch.get("streaming_statistics_hashes"))
    route_statistics = {
        str(route.get("module_name")): str(route.get("routing_statistics_hash"))
        for route in routes
        if isinstance(route.get("module_name"), str) and _is_sha256(route.get("routing_statistics_hash"))
    }
    ordered_statistics = tuple((name, result_statistics.get(name)) for name in module_universe)
    audit.check(
        "streaming_statistics_manifest_binding",
        set(result_statistics) == set(module_universe)
        and patch_statistics == result_statistics == route_statistics
        and all(_is_sha256(value) for _name, value in ordered_statistics)
        and result.get("streaming_statistics_manifest_hash") == canonical_json_hash(ordered_statistics)
        and patch.get("streaming_statistics_manifest_hash") == canonical_json_hash(ordered_statistics),
        "route statistics hashes do not bind the independent full-universe streaming statistics manifest",
    )
    return expected_selected


def _validate_receipt_trace(audit: _Audit, receipt: dict[str, Any], protocol: dict[str, Any]) -> None:
    counts = _dict(receipt.get("counts"))
    selected = tuple(str(item) for item in _list(receipt.get("selected_modules")))
    materialized = _hash_pairs(receipt.get("materialized_hashes"))
    post = _hash_pairs(receipt.get("post_module_hashes"))
    pre = _hash_pairs(receipt.get("pre_module_hashes"))
    hard_gates = _list(receipt.get("hard_gate_results"))
    global_gate = receipt.get("global_hard_gate_result")
    status = receipt.get("status")

    audit.check(
        "receipt_hash_fixpoint",
        receipt.get("receipt_version") == RECEIPT_VERSION
        and _is_sha256(receipt.get("receipt_hash"))
        and receipt.get("receipt_hash") == receipt_hash(receipt),
        "global transaction receipt hash/version is not a fixpoint",
    )
    audit.check(
        "materialization_and_replay_budgets",
        counts.get("selected_modules") == len(selected)
        and 0 <= int(counts.get("materializations", -1)) <= TOP_M
        and counts.get("materializations") == len(materialized)
        and counts.get("full_model_replays") in (0, 1)
        and counts.get("full_model_replays") <= protocol.get("full_model_replay_budget", FULL_MODEL_REPLAY_BUDGET),
        "receipt materialization or full-model replay budget was exceeded",
    )
    audit.check(
        "checkpoint_bytes_forbidden",
        receipt.get("candidate_checkpoint_bytes") == 0
        and receipt.get("temporary_checkpoint_bytes") == 0,
        "candidate or temporary checkpoint bytes are forbidden",
    )
    audit.check(
        "hard_gate_and_kernel_audit_counts",
        counts.get("hard_gates") == len(hard_gates)
        and counts.get("global_hard_gates") == int(isinstance(global_gate, dict))
        and counts.get("packed_kernel_audits") == len(_list(receipt.get("audited_modules"))),
        "hard-gate or packed-kernel audit counts disagree with receipt trace",
    )
    if status == "global_commit":
        audit.check(
            "global_commit_trace",
            bool(selected)
            and tuple(materialized) == selected
            and tuple(post) == selected
            and tuple(_list(receipt.get("audited_modules"))) == selected
            and tuple(_list(receipt.get("applied_modules"))) == selected
            and counts.get("full_model_replays") == 1
            and isinstance(global_gate, dict)
            and global_gate.get("passed") is True
            and receipt.get("restored") is False
            and _list(receipt.get("restored_modules")) == []
            and receipt.get("failure") is None
            and post == materialized,
            "global_commit must apply/audit all selected modules, replay once, and remain unrestored",
        )
    elif status in {"rollback", "reject"}:
        audit.check(
            "restoration_failure_status",
            receipt.get("restored") is True
            and tuple(post) == tuple(pre)
            and tuple(_list(receipt.get("restored_modules"))) == selected
            and isinstance(receipt.get("failure"), str)
            and bool(receipt.get("failure")),
            "rollback/reject receipts must record restoration and a failure reason",
        )
    elif status == "hard_fail":
        audit.check(
            "restoration_failure_status",
            isinstance(receipt.get("failure"), str) and bool(receipt.get("failure")),
            "hard_fail receipts must record a failure reason",
        )
    else:
        audit.check("known_formal_status", status == "zero", f"unknown formal receipt status: {status}")

    start = receipt.get("true_terminal_start")
    end = receipt.get("true_terminal_end")
    tolerance = receipt.get("terminal_tolerance")
    start_float = _float_or_none(start)
    end_float = _float_or_none(end)
    tolerance_float = _float_or_none(tolerance)
    protocol_tolerance_float = _float_or_none(protocol.get("terminal_tolerance", TERMINAL_TOLERANCE))
    terminal_tolerance_ok = False
    if start_float is not None and tolerance_float is not None and protocol_tolerance_float is not None:
        terminal_tolerance_ok = math.isclose(
            tolerance_float,
            protocol_tolerance_float,
            rel_tol=0.0,
            abs_tol=0.0,
        ) and (
            status != "global_commit"
            or (end_float is not None and end_float <= start_float + tolerance_float)
        )
    audit.check(
        "terminal_nll_tolerance_frozen",
        terminal_tolerance_ok,
        "terminal NLL tolerance is drifted or violated by a success receipt",
    )


def _validate_patch_and_result(
    audit: _Audit,
    result: dict[str, Any],
    receipt: dict[str, Any],
    patch: dict[str, Any],
    formal_identity: dict[str, Any],
) -> None:
    artifact = _dict(result.get("artifact_bytes"))
    cost = _dict(result.get("cost_counters"))
    model_identity = _dict(formal_identity.get("model_disk_identity"))
    construction_identity = _dict(formal_identity.get("construction_disk_identity"))
    model_identity_hash = model_identity.get("model_disk_identity_hash")
    construction_identity_hash = construction_identity.get("construction_disk_identity_hash")
    result_without_selfhash = {key: value for key, value in result.items() if key != "selfhash"}
    receipt_json_bytes = json_artifact_nbytes(result_without_selfhash)
    audit.check(
        "result_hash_and_artifact_bytes_fixpoint",
        _is_sha256(result.get("selfhash"))
        and result.get("selfhash") == result_selfhash(result)
        and artifact.get("receipt_json") == receipt_json_bytes
        and cost.get("result_json_bytes", artifact.get("receipt_json")) == artifact.get("receipt_json")
        and artifact.get("candidate_checkpoint") == 0
        and artifact.get("temporary_checkpoint") == 0,
        "result selfhash or artifact-byte accounting is not a stable fixpoint",
    )
    audit.check(
        "patch_hash_fixpoint",
        patch.get("patch_format") == PATCH_FORMAT
        and _is_sha256(patch.get("patch_selfhash"))
        and patch.get("patch_selfhash") == patch_selfhash(patch),
        "sparse patch format or selfhash is not a fixpoint",
    )
    audit.check(
        "plan_receipt_patch_bindings",
        _is_sha256(receipt.get("plan_hash"))
        and patch.get("plan_hash") == receipt.get("plan_hash")
        and patch.get("receipt_hash") == receipt.get("receipt_hash")
        and _is_sha256(model_identity_hash)
        and model_identity_hash == _embedded_identity_hash(model_identity, "model_disk_identity_hash")
        and patch.get("model_identity_hash") == model_identity_hash
        and _is_sha256(construction_identity_hash)
        and construction_identity_hash
        == _embedded_identity_hash(construction_identity, "construction_disk_identity_hash")
        and patch.get("construction_identity_hash") == construction_identity_hash,
        "patch does not bind receipt, plan, model identity, and construction identity",
    )
    audit.check(
        "model_construction_disk_identity_present",
        bool(model_identity) and bool(construction_identity),
        "formal model/construction disk identity evidence is missing",
    )
    audit.check(
        "selected_materialized_hashes_match_patch",
        patch.get("materialized_hashes") == receipt.get("materialized_hashes")
        and patch.get("selected_modules") == receipt.get("selected_modules"),
        "patch selected modules/materialized hashes differ from the receipt",
    )


def _validate_result_counts(audit: _Audit, result: dict[str, Any], receipt: dict[str, Any]) -> None:
    counts = _dict(result.get("counts"))
    cost = _dict(result.get("cost_counters"))
    status = result.get("status")
    formal_success = status == "global_commit" or receipt.get("status") == "global_commit"
    audit.check(
        "formal_success_not_synthetic_preflight",
        not (formal_success and result.get("mode") == "cpu_synthetic_preflight"),
        "synthetic CPU preflight cannot be reported as formal Gate C success",
    )
    audit.check(
        "three_forward_backward_folds",
        counts.get("full_forward_backward_passes") == FULL_FORWARD_BACKWARD_PASSES
        or cost.get("full_forward_backward_passes") == FULL_FORWARD_BACKWARD_PASSES,
        "formal CUDA result must account for exactly three forward/backward folds",
    )
    audit.check(
        "runner_replay_and_checkpoint_counts",
        int(counts.get("full_model_replays", cost.get("full_model_replays", -1))) <= 1
        and int(counts.get("candidate_checkpoint_bytes", cost.get("candidate_checkpoint_bytes", 0))) == 0
        and int(counts.get("temporary_checkpoint_bytes", cost.get("temporary_checkpoint_bytes", 0))) == 0
        and int(counts.get("materializations_receipt", _dict(receipt.get("counts")).get("materializations", -1))) <= TOP_M,
        "runner count envelope violates replay/materialization/checkpoint constraints",
    )


def validate_v11_gate_c_receipt(
    result: dict[str, Any],
    *,
    protocol: dict[str, Any] | None = None,
    patch: dict[str, Any] | None = None,
    repo_root: Path = Path("."),
    verify_current_sources: bool = True,
) -> dict[str, Any]:
    audit = _Audit()
    receipt = _dict(result.get("receipt"))
    sparse_patch = _dict(patch) if patch is not None else _dict(result.get("sparse_patch"))
    protocol_manifest = _dict(protocol) if protocol is not None else _dict(result.get("protocol"))
    formal_identity = _dict(result.get("formal_identity")) or _dict(sparse_patch.get("formal_identity"))

    audit.check("required_artifacts_present", bool(receipt) and bool(sparse_patch) and bool(protocol_manifest), "result, receipt, protocol, or sparse patch is missing")
    if not (receipt and sparse_patch and protocol_manifest):
        return _result_payload(audit, result)

    module_universe = _validate_protocol(audit, protocol_manifest)
    if protocol is not None:
        audit.check("result_protocol_matches_frozen", result.get("protocol") == protocol, "result protocol differs from supplied frozen protocol")
    _validate_sources(
        audit,
        formal_identity,
        result,
        sparse_patch,
        repo_root=repo_root,
        verify_current_sources=verify_current_sources,
    )
    _validate_universe_and_selection(
        audit,
        protocol_manifest,
        receipt,
        sparse_patch,
        result,
        module_universe=module_universe,
    )
    _validate_receipt_trace(audit, receipt, protocol_manifest)
    _validate_patch_and_result(audit, result, receipt, sparse_patch, formal_identity)
    _validate_result_counts(audit, result, receipt)
    return _result_payload(audit, result)


def _result_payload(audit: _Audit, result: dict[str, Any]) -> dict[str, Any]:
    passed = not audit.errors
    formal_success = _dict(result.get("receipt")).get("status") == "global_commit" or result.get("status") == "global_commit"
    return {
        "validator": VALIDATOR_VERSION,
        "receipt_integrity_and_execution_contract_passed": passed,
        "formal_gate_c_success_authorized": passed and formal_success,
        "heldout_quality_claim_allowed": False,
        "checks": audit.checks,
        "errors": audit.errors,
        "warnings": audit.warnings,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--skip-current-source-check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = _load_json(args.result)
    protocol = _load_json(args.protocol) if args.protocol is not None else None
    patch = _load_json(args.patch) if args.patch is not None else None
    validation = validate_v11_gate_c_receipt(
        result,
        protocol=protocol,
        patch=patch,
        repo_root=args.repo_root,
        verify_current_sources=not args.skip_current_source_check,
    )
    validation.update(
        {
            "result_path": str(args.result),
            "result_file_sha256": sha256_file(args.result),
            "protocol_path": None if args.protocol is None else str(args.protocol),
            "protocol_file_sha256": None if args.protocol is None else sha256_file(args.protocol),
            "patch_path": None if args.patch is None else str(args.patch),
            "patch_file_sha256": None if args.patch is None else sha256_file(args.patch),
        }
    )
    write_json_exclusive(args.output, validation)
    passed = bool(validation["receipt_integrity_and_execution_contract_passed"])
    print(json.dumps({"passed": passed, "output": str(args.output)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
