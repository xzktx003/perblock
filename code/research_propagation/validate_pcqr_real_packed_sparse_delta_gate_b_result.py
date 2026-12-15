#!/usr/bin/env python3
"""Independent validator for real packed sparse-delta Gate-B receipts."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import torch

from research_propagation.pcqr_sparse_deployment_delta import (
    CLAIM_BOUNDARY as SPARSE_CLAIM_BOUNDARY,
    SPARSE_DELTA_VERSION,
    SparseDeploymentDeltaCertificate,
    SparseGroupDelta,
    build_sparse_deployment_delta,
    sparse_output_tangent,
    validate_sparse_deployment_delta,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_certificate_hash,
    validate_route_certificate,
)
from research_propagation.run_pcqr_real_packed_sparse_delta_gate_b import (
    CLAIM_BOUNDARY,
    ATTESTATION_BOUNDARY,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODULES,
    ROUTE_KINDS,
    ROUTE_ORIGIN,
    ROUTE_SOURCE,
    RUNNER,
    TANGENT_BATCH,
    TANGENT_SEED,
    _source_hashes,
    build_gate_b_route,
    build_state_from_packed_tensors,
    canonical_hash,
    module_shard,
    read_module_tensors_safe,
    touched_group_oracle,
    touched_group_output_tangent,
)
from research_propagation.validate_pcqr_real_packed_identity import load_index, sha256_file


EXPECTED_BOOLEAN_FIELDS = {
    "cpu_only": True,
    "cuda_used": False,
    "model_loaded": False,
    "module_quant_tensors_loaded": True,
    "full_transformers_model_loaded": False,
    "checkpoint_modified": False,
    "safe_open_read_only": True,
}


def _validate_top_level_signature(result: Mapping[str, Any]) -> None:
    observed = result.get("self_hash")
    if not isinstance(observed, str):
        raise ValueError("missing result self_hash")
    unsigned = dict(result)
    unsigned["self_hash"] = ""
    if observed != canonical_hash(unsigned):
        raise ValueError("result self_hash mismatch")


def _routing_limits_from_dict(payload: Mapping[str, Any]) -> RoutingLimits:
    return RoutingLimits(**dict(payload))


def route_from_dict(payload: Mapping[str, Any]) -> BicardinalityRouteCertificate:
    data = dict(payload)
    data["limits"] = _routing_limits_from_dict(data["limits"])
    for key in (
        "selected_code_indices",
        "selected_code_directions",
        "selected_scale_group_indices",
        "selected_scale_log_steps",
        "selected_scale_storage_values",
    ):
        data[key] = tuple(data[key])
    return BicardinalityRouteCertificate(**data)


def _group_delta_from_dict(payload: Mapping[str, Any]) -> SparseGroupDelta:
    data = dict(payload)
    data["code_updates"] = tuple(tuple(int(value) for value in update) for update in data["code_updates"])
    data["delta_values_hex"] = tuple(str(value) for value in data["delta_values_hex"])
    return SparseGroupDelta(**data)


def sparse_certificate_from_dict(payload: Mapping[str, Any]) -> SparseDeploymentDeltaCertificate:
    data = dict(payload)
    data["affected_groups"] = tuple(tuple(int(value) for value in group) for group in data["affected_groups"])
    data["group_records"] = tuple(_group_delta_from_dict(record) for record in data["group_records"])
    return SparseDeploymentDeltaCertificate(**data)


def _validate_envelope(result: Mapping[str, Any]) -> None:
    _validate_top_level_signature(result)
    if result.get("runner") != RUNNER:
        raise ValueError("runner identity mismatch")
    if result.get("claim_boundary") != CLAIM_BOUNDARY:
        raise ValueError("claim boundary mismatch")
    if result.get("attestation_boundary") != ATTESTATION_BOUNDARY:
        raise ValueError("attestation boundary mismatch")
    created = result.get("created_utc")
    if not isinstance(created, str):
        raise ValueError("created_utc must be an ISO-8601 string")
    try:
        parsed_created = datetime.fromisoformat(created)
    except ValueError as error:
        raise ValueError("created_utc must be a valid ISO-8601 string") from error
    if parsed_created.tzinfo is None:
        raise ValueError("created_utc must include a timezone")
    if result.get("modules") != list(DEFAULT_MODULES):
        raise ValueError("module list mismatch")
    if result.get("route_kinds") != list(ROUTE_KINDS):
        raise ValueError("route kinds mismatch")
    if result.get("route_origin") != ROUTE_ORIGIN or result.get("route_source") != ROUTE_SOURCE:
        raise ValueError("route origin/source mismatch")
    for key, expected in EXPECTED_BOOLEAN_FIELDS.items():
        if result.get(key) is not expected:
            raise ValueError(f"{key} mismatch")
    if result.get("checkpoint_write_bytes") != 0:
        raise ValueError("checkpoint writes are not allowed")
    if result.get("source_hashes") != _source_hashes():
        raise ValueError("source hashes mismatch")
    if result.get("pre_hashes") != result.get("post_hashes") or result.get("pre_post_shard_hashes_equal") is not True:
        raise ValueError("pre/post shard hashes mismatch")
    records = result.get("records")
    if not isinstance(records, list) or len(records) != len(DEFAULT_MODULES):
        raise ValueError("record count mismatch")


def _validate_record(record: Mapping[str, Any], *, model_dir: Path, module: str, route_kind: str, generator: torch.Generator) -> dict[str, int]:
    for key, value in {
        "module_name": module,
        "route_kind": route_kind,
        "route_origin": ROUTE_ORIGIN,
        "route_source": ROUTE_SOURCE,
    }.items():
        if record.get(key) != value:
            raise ValueError(f"{module} {key} mismatch")

    index = load_index(model_dir)
    weight_map = {str(key): str(value) for key, value in index["weight_map"].items()}
    shard = module_shard(weight_map, module)
    if record.get("shard") != shard or record.get("shard_sha256") != sha256_file(model_dir / shard):
        raise ValueError(f"{module} shard identity mismatch")

    tensors, observed_shard = read_module_tensors_safe(model_dir, weight_map, module)
    if observed_shard != shard:
        raise ValueError(f"{module} safe_open shard mismatch")
    state, tensor_metadata = build_state_from_packed_tensors(tensors)
    if record.get("tensor_metadata") != tensor_metadata:
        raise ValueError(f"{module} tensor metadata mismatch")
    if record.get("state_hashes") != {
        "source_current_hash": state.current_hash(),
        "anchor_spec_hash": state.anchor_spec.spec_hash(),
    }:
        raise ValueError(f"{module} state hashes mismatch")

    route_payload = record.get("route")
    if not isinstance(route_payload, Mapping):
        raise ValueError(f"{module} route payload must be an object")
    observed_route = route_from_dict(route_payload)
    rebuilt_route = build_gate_b_route(state, module, route_kind)
    validate_route_certificate(state, observed_route)
    if observed_route.certificate_hash != route_certificate_hash(observed_route):
        raise ValueError(f"{module} route certificate hash mismatch")
    if observed_route != rebuilt_route:
        raise ValueError(f"{module} route differs from deterministic rebuild")
    if record.get("route_certificate_hash") != rebuilt_route.certificate_hash:
        raise ValueError(f"{module} route hash field mismatch")

    certificate_payload = record.get("certificate")
    if not isinstance(certificate_payload, Mapping):
        raise ValueError(f"{module} sparse certificate payload must be an object")
    certificate = sparse_certificate_from_dict(certificate_payload)
    if certificate.sparse_delta_version != SPARSE_DELTA_VERSION or certificate.claim_boundary != SPARSE_CLAIM_BOUNDARY:
        raise ValueError(f"{module} sparse delta identity mismatch")
    validate_sparse_deployment_delta(certificate, state=state, route=rebuilt_route)
    rebuilt_certificate = build_sparse_deployment_delta(state, rebuilt_route)
    if certificate != rebuilt_certificate:
        raise ValueError(f"{module} sparse certificate differs from deterministic rebuild")

    oracle_records = touched_group_oracle(state, certificate)
    if record.get("touched_group_oracle") != oracle_records:
        raise ValueError(f"{module} touched-group oracle mismatch")

    x = torch.randn((TANGENT_BATCH, certificate.in_features), generator=generator, dtype=torch.float64)
    tangent = sparse_output_tangent(x, certificate)
    oracle_tangent = touched_group_output_tangent(state, rebuilt_route, x)
    max_abs_tangent_error = float((tangent - oracle_tangent).abs().max().item())
    if max_abs_tangent_error > 1e-12:
        raise ValueError(f"{module} sparse tangent differs from touched-group route oracle")
    from research_propagation.pareto_code_proximal_refinement import tensor_sha256

    if record.get("tangent_hash") != tensor_sha256(tangent.float()):
        raise ValueError(f"{module} sparse tangent hash mismatch")
    if record.get("tangent_oracle_hash") != tensor_sha256(oracle_tangent.float()):
        raise ValueError(f"{module} touched-group tangent oracle hash mismatch")
    if record.get("max_abs_tangent_error") != max_abs_tangent_error:
        raise ValueError(f"{module} max tangent error mismatch")

    costs = record.get("costs")
    if not isinstance(costs, Mapping):
        raise ValueError(f"{module} costs must be an object")
    expected_costs = {
        "packed_checkpoint_tensor_bytes_read": sum(int(tensor.numel() * tensor.element_size()) for tensor in tensors.values()),
        "packed_tensor_bytes_loaded": sum(int(tensor.numel() * tensor.element_size()) for tensor in tensors.values()),
        "unpacked_quant_state_bytes": int(
            state.current.codes.numel() * state.current.codes.element_size()
            + state.current.scales.numel() * state.current.scales.element_size()
            + state.current.qzeros.numel() * state.current.qzeros.element_size()
        ),
        "anchor_quant_state_bytes": int(
            state.anchor_spec.codes.numel() * state.anchor_spec.codes.element_size()
            + state.anchor_spec.scales.numel() * state.anchor_spec.scales.element_size()
            + state.anchor_spec.qzeros.numel() * state.anchor_spec.qzeros.element_size()
        ),
        "current_materialized_slice_bytes": int(
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in (
                    state.current.codes,
                    state.current.scales,
                    state.current.qzeros,
                    state.current.hard_weight,
                    state.current.surrogate_weight,
                )
            )
        ),
        "anchor_materialized_slice_bytes": int(
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in (
                    state.anchor.codes,
                    state.anchor.scales,
                    state.anchor.qzeros,
                    state.anchor.hard_weight,
                    state.anchor.surrogate_weight,
                )
            )
        ),
        "slice_state_accounted_tensor_bytes": 0,
        "tangent_input_bytes": int(x.numel() * x.element_size()),
        "tangent_output_bytes": int(tangent.numel() * tangent.element_size()),
        "touched_group_dense_delta_bytes": certificate.sparse_delta_value_bytes,
        "avoided_dense_candidate_weight_bytes": certificate.dense_candidate_weight_bytes_avoided,
        "full_candidate_weight_tensors": 0,
        "full_dense_delta_tensors": 0,
        "candidate_checkpoint_bytes": 0,
        "gpu_calls": 0,
    }
    expected_costs["slice_state_accounted_tensor_bytes"] = (
        expected_costs["anchor_quant_state_bytes"]
        + expected_costs["current_materialized_slice_bytes"]
        + expected_costs["anchor_materialized_slice_bytes"]
    )
    if dict(costs) != expected_costs:
        raise ValueError(f"{module} cost envelope mismatch")
    return expected_costs


def validate_gate_b_result(
    result: Mapping[str, Any],
    *,
    expected_model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> None:
    _validate_envelope(result)
    model_dir = Path(str(result.get("model_dir")))
    if model_dir.resolve() != Path(expected_model_dir).resolve():
        raise ValueError("model directory differs from the frozen expected checkpoint")
    if not (model_dir / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(model_dir / "model.safetensors.index.json")
    if result.get("index_path") != str(model_dir / "model.safetensors.index.json"):
        raise ValueError("index path mismatch")
    index = load_index(model_dir)
    weight_map = {str(key): str(value) for key, value in index["weight_map"].items()}
    expected_paths = {
        str(model_dir / "model.safetensors.index.json"),
        *(str(model_dir / module_shard(weight_map, module)) for module in DEFAULT_MODULES),
    }
    pre_hashes = result["pre_hashes"]
    if set(pre_hashes) != expected_paths:
        raise ValueError("checkpoint hash manifest paths mismatch")
    for path_string, digest in pre_hashes.items():
        if sha256_file(Path(path_string)) != digest:
            raise ValueError("checkpoint path hash no longer matches receipt")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(TANGENT_SEED)
    totals: dict[str, int] = {}
    for record, module, route_kind in zip(result["records"], DEFAULT_MODULES, ROUTE_KINDS, strict=True):
        if not isinstance(record, Mapping):
            raise ValueError("record payload must be an object")
        costs = _validate_record(record, model_dir=model_dir, module=module, route_kind=route_kind, generator=generator)
        for key, value in costs.items():
            totals[key] = totals.get(key, 0) + int(value)
    if result.get("costs") != totals:
        raise ValueError("top-level costs mismatch")
    wall = result.get("wall_seconds")
    if not isinstance(wall, (int, float)) or isinstance(wall, bool) or not math.isfinite(float(wall)) or float(wall) < 0:
        raise ValueError("wall_seconds must be finite and non-negative")


def validate_gate_b_result_file(
    path: str | Path,
    *,
    expected_model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> None:
    validate_gate_b_result(
        json.loads(Path(path).read_text(encoding="utf-8")),
        expected_model_dir=expected_model_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a real packed sparse-delta Gate-B receipt.")
    parser.add_argument("result_json", type=Path)
    args = parser.parse_args()
    validate_gate_b_result_file(args.result_json)
    print(json.dumps({"status": "pass", "result_json": str(args.result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
