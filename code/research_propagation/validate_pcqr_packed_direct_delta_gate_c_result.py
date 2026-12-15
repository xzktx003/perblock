#!/usr/bin/env python3
"""Independent validator for packed-direct sparse-delta Gate-C receipts."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import torch

from research_propagation.pareto_code_proximal_refinement import tensor_sha256
from research_propagation.pcqr_packed_direct_delta import (
    PACKED_DIRECT_DELTA_VERSION,
    PackedDirectDeltaCertificate,
    PackedDirectGroupDelta,
    PackedDirectReadReceipt,
    build_packed_direct_sparse_delta,
    packed_direct_output_tangent,
    validate_packed_direct_delta,
)
from research_propagation.run_pcqr_packed_direct_delta_gate_c import (
    ATTESTATION_BOUNDARY,
    CLAIM_BOUNDARY,
    DEFAULT_GATE_B_RECEIPT,
    FORMAL_GATE_B_RECEIPT_SELF_HASH,
    FORMAL_GATE_B_RECEIPT_SHA256,
    RUNNER,
    _compare_packed_to_gate_b_oracle,
    _normal_json,
    _source_hashes,
    canonical_hash,
)
from research_propagation.run_pcqr_real_packed_sparse_delta_gate_b import TANGENT_BATCH, TANGENT_SEED, _weight_map, module_shard
from research_propagation.validate_pcqr_real_packed_identity import DEFAULT_MODEL_DIR, load_index, sha256_file
from research_propagation.validate_pcqr_real_packed_sparse_delta_gate_b_result import route_from_dict


EXPECTED_BOOLEAN_FIELDS = {
    "cpu_only": True,
    "cuda_used": False,
    "model_loaded": False,
    "full_module_quant_tensors_loaded": False,
    "touched_packed_tensor_slices_loaded": True,
    "full_transformers_model_loaded": False,
    "checkpoint_modified": False,
    "safe_open_read_only": True,
}


def _load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _validate_top_level_signature(result: Mapping[str, Any]) -> None:
    observed = result.get("self_hash")
    if not isinstance(observed, str):
        raise ValueError("missing result self_hash")
    unsigned = dict(result)
    unsigned["self_hash"] = ""
    if observed != canonical_hash(unsigned):
        raise ValueError("result self_hash mismatch")


def _group_delta_from_dict(payload: Mapping[str, Any]) -> PackedDirectGroupDelta:
    data = dict(payload)
    data["qzero_word_indices"] = tuple(int(value) for value in data["qzero_word_indices"])
    data["code_updates"] = tuple(tuple(int(value) for value in update) for update in data["code_updates"])
    data["delta_values_hex"] = tuple(str(value) for value in data["delta_values_hex"])
    return PackedDirectGroupDelta(**data)


def _certificate_from_dict(payload: Mapping[str, Any]) -> PackedDirectDeltaCertificate:
    data = dict(payload)
    data["affected_groups"] = tuple(tuple(int(value) for value in group) for group in data["affected_groups"])
    data["group_records"] = tuple(_group_delta_from_dict(record) for record in data["group_records"])
    data["read_receipt"] = PackedDirectReadReceipt(**dict(data["read_receipt"]))
    return PackedDirectDeltaCertificate(**data)


def _validate_envelope(result: Mapping[str, Any], *, gate_b: Mapping[str, Any], expected_model_dir: str | Path) -> None:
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
    wall = result.get("wall_seconds")
    if not isinstance(wall, (int, float)) or isinstance(wall, bool) or not math.isfinite(float(wall)) or float(wall) < 0:
        raise ValueError("wall_seconds must be finite and non-negative")
    for key, expected in EXPECTED_BOOLEAN_FIELDS.items():
        if result.get(key) is not expected:
            raise ValueError(f"{key} mismatch")
    if result.get("checkpoint_write_bytes") != 0:
        raise ValueError("checkpoint writes are not allowed")
    if result.get("source_hashes") != _source_hashes():
        raise ValueError("source hashes mismatch")
    if result.get("packed_direct_version") != PACKED_DIRECT_DELTA_VERSION:
        raise ValueError("packed-direct version mismatch")
    if result.get("model_dir") != gate_b.get("model_dir"):
        raise ValueError("Gate-C/Gate-B model_dir mismatch")
    if Path(str(result.get("model_dir"))).resolve() != Path(expected_model_dir).resolve():
        raise ValueError("model directory differs from the frozen expected checkpoint")
    if result.get("gate_b_receipt_self_hash") != gate_b.get("self_hash"):
        raise ValueError("Gate-B receipt self hash binding mismatch")
    if result.get("gate_b_runner") != gate_b.get("runner"):
        raise ValueError("Gate-B runner binding mismatch")
    if result.get("gate_b_route_origin") != gate_b.get("route_origin"):
        raise ValueError("Gate-B route origin binding mismatch")
    if result.get("gate_b_route_source") != gate_b.get("route_source"):
        raise ValueError("Gate-B route source binding mismatch")
    records = result.get("records")
    if not isinstance(records, list) or len(records) != len(gate_b.get("records", [])):
        raise ValueError("record count mismatch")


def _validate_record(
    record: Mapping[str, Any],
    *,
    gate_b_record: Mapping[str, Any],
    model_dir: Path,
    weight_map: Mapping[str, str],
    checkpoint_index_hash: str,
    generator: torch.Generator,
) -> dict[str, int | bool]:
    module = str(gate_b_record["module_name"])
    for key in ("module_name", "route_kind", "route_origin", "route_source", "route_certificate_hash"):
        expected = gate_b_record.get(key) if key != "route_certificate_hash" else gate_b_record.get("route_certificate_hash")
        if record.get(key) != expected:
            raise ValueError(f"{module} {key} mismatch")
    shard = module_shard(weight_map, module)
    if record.get("shard") != shard:
        raise ValueError(f"{module} shard name mismatch")
    if record.get("shard_sha256") != sha256_file(model_dir / shard):
        raise ValueError(f"{module} shard hash mismatch")
    route = route_from_dict(gate_b_record["route"])
    rebuilt = build_packed_direct_sparse_delta(
        model_dir=model_dir,
        weight_map=weight_map,
        module_name=module,
        route=route,
        checkpoint_index_hash=checkpoint_index_hash,
        shard_sha256=str(gate_b_record["shard_sha256"]),
    )
    validate_packed_direct_delta(rebuilt)
    observed_payload = record.get("certificate")
    if not isinstance(observed_payload, Mapping):
        raise ValueError(f"{module} packed-direct certificate must be an object")
    observed_certificate = _certificate_from_dict(observed_payload)
    validate_packed_direct_delta(observed_certificate)
    if observed_certificate != rebuilt:
        raise ValueError(f"{module} packed-direct certificate differs from independent rebuild")
    rebuilt_payload = _normal_json(dataclasses.asdict(rebuilt))
    oracle_checks = _compare_packed_to_gate_b_oracle(
        packed_certificate=rebuilt_payload,
        gate_b_certificate=gate_b_record["certificate"],
        module_name=module,
    )
    if record.get("gate_b_oracle_checks") != oracle_checks:
        raise ValueError(f"{module} Gate-B oracle comparison receipt mismatch")
    x = torch.randn((TANGENT_BATCH, rebuilt.in_features), generator=generator, dtype=torch.float64)
    tangent = packed_direct_output_tangent(x, rebuilt)
    tangent_hash = tensor_sha256(tangent.float())
    if tangent_hash != gate_b_record.get("tangent_hash"):
        raise ValueError(f"{module} packed-direct tangent hash differs from Gate-B")
    if record.get("tangent_hash") != tangent_hash or record.get("gate_b_tangent_hash") != gate_b_record.get("tangent_hash"):
        raise ValueError(f"{module} tangent hash receipt mismatch")
    if record.get("max_abs_tangent_error_vs_gate_b_oracle") != 0.0:
        raise ValueError(f"{module} tangent error must be exactly zero versus the hashed Gate-B oracle")
    gate_b_costs = gate_b_record["costs"]
    expected_costs: dict[str, int | bool] = {
        "logical_packed_tensor_payload_bytes_materialized": rebuilt.read_receipt.logical_tensor_payload_bytes_materialized,
        "certificate_build_integrity_bytes_scanned": rebuilt.read_receipt.integrity_file_bytes_scanned,
        "touched_group_delta_bytes": rebuilt.touched_group_delta_bytes,
        "max_accounted_derived_tensor_bytes_per_group": rebuilt.max_accounted_derived_tensor_bytes_per_group,
        "dense_candidate_weight_bytes_avoided": rebuilt.dense_candidate_weight_bytes_avoided,
        "dense_hard_and_surrogate_weight_bytes_avoided": rebuilt.dense_hard_and_surrogate_weight_bytes_avoided,
        "gate_b_slice_state_accounted_tensor_bytes_reference": int(gate_b_costs["slice_state_accounted_tensor_bytes"]),
        "gate_b_unpacked_quant_state_bytes_reference": int(gate_b_costs["unpacked_quant_state_bytes"]),
        "gate_b_full_module_packed_tensor_bytes_reference": int(gate_b_costs["packed_tensor_bytes_loaded"]),
        "upstream_route_generation_cost_removed": False,
        "full_module_unpack_count": 0,
        "full_candidate_weight_tensors": 0,
        "materialization_calls": 0,
        "candidate_checkpoint_bytes": 0,
        "checkpoint_write_bytes": 0,
        "gpu_calls": 0,
    }
    if record.get("costs") != expected_costs:
        raise ValueError(f"{module} cost envelope mismatch")
    return expected_costs


def validate_gate_c_result(
    result: Mapping[str, Any],
    *,
    expected_model_dir: str | Path = DEFAULT_MODEL_DIR,
    expected_gate_b_receipt: str | Path = DEFAULT_GATE_B_RECEIPT,
) -> None:
    gate_b_path = Path(str(result.get("gate_b_receipt_path")))
    if gate_b_path.resolve() != Path(expected_gate_b_receipt).resolve():
        raise ValueError("Gate-B receipt path differs from the frozen expected receipt")
    gate_b = _load_json(gate_b_path)
    if result.get("gate_b_receipt_sha256") != sha256_file(gate_b_path):
        raise ValueError("Gate-B receipt file hash binding mismatch")
    if Path(expected_gate_b_receipt).resolve() == DEFAULT_GATE_B_RECEIPT.resolve():
        if result.get("gate_b_receipt_sha256") != FORMAL_GATE_B_RECEIPT_SHA256:
            raise ValueError("frozen formal Gate-B receipt SHA-256 mismatch")
        if result.get("gate_b_receipt_self_hash") != FORMAL_GATE_B_RECEIPT_SELF_HASH:
            raise ValueError("frozen formal Gate-B receipt self hash mismatch")
    _validate_envelope(result, gate_b=gate_b, expected_model_dir=expected_model_dir)
    model_dir = Path(str(result["model_dir"]))
    index_path = model_dir / "model.safetensors.index.json"
    if result.get("index_path") != str(index_path):
        raise ValueError("index path mismatch")
    index = load_index(model_dir)
    weight_map = _weight_map(index)
    checkpoint_index_hash = sha256_file(index_path)
    expected_paths = {
        str(index_path),
        *(str(model_dir / module_shard(weight_map, str(record["module_name"]))) for record in gate_b["records"]),
    }
    pre_hashes = result.get("pre_hashes")
    if not isinstance(pre_hashes, Mapping) or set(pre_hashes) != expected_paths:
        raise ValueError("checkpoint hash manifest paths mismatch")
    for path_string, digest in pre_hashes.items():
        if sha256_file(Path(path_string)) != digest:
            raise ValueError("checkpoint path hash no longer matches receipt")
    if result.get("post_hashes") != dict(pre_hashes) or result.get("pre_post_shard_hashes_equal") is not True:
        raise ValueError("pre/post checkpoint hashes mismatch")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(TANGENT_SEED)
    totals: dict[str, int | bool] = {}
    for record, gate_b_record in zip(result["records"], gate_b["records"], strict=True):
        if not isinstance(record, Mapping) or not isinstance(gate_b_record, Mapping):
            raise ValueError("record payload must be an object")
        costs = _validate_record(
            record,
            gate_b_record=gate_b_record,
            model_dir=model_dir,
            weight_map=weight_map,
            checkpoint_index_hash=checkpoint_index_hash,
            generator=generator,
        )
        for key, value in costs.items():
            if isinstance(value, bool):
                totals[key] = bool(totals.get(key, False)) or value
            elif key.startswith("max_"):
                totals[key] = max(int(totals.get(key, 0)), int(value))
            else:
                totals[key] = int(totals.get(key, 0)) + int(value)
    unique_checkpoint_bytes = sum(Path(path_string).stat().st_size for path_string in expected_paths)
    certificate_scan_bytes = int(totals.get("certificate_build_integrity_bytes_scanned", 0))
    totals["runner_pre_post_checkpoint_integrity_bytes_scanned"] = 2 * unique_checkpoint_bytes
    totals["total_accounted_checkpoint_integrity_bytes_scanned"] = (
        certificate_scan_bytes + 2 * unique_checkpoint_bytes
    )
    if result.get("costs") != totals:
        raise ValueError("top-level costs mismatch")


def validate_gate_c_result_file(
    path: str | Path,
    *,
    expected_model_dir: str | Path = DEFAULT_MODEL_DIR,
    expected_gate_b_receipt: str | Path = DEFAULT_GATE_B_RECEIPT,
) -> None:
    validate_gate_c_result(
        _load_json(path),
        expected_model_dir=expected_model_dir,
        expected_gate_b_receipt=expected_gate_b_receipt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a packed-direct sparse-delta Gate-C receipt.")
    parser.add_argument("result_json", type=Path)
    parser.add_argument("--expected-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--expected-gate-b-receipt", type=Path, default=DEFAULT_GATE_B_RECEIPT)
    args = parser.parse_args()
    validate_gate_c_result_file(
        args.result_json,
        expected_model_dir=args.expected_model_dir,
        expected_gate_b_receipt=args.expected_gate_b_receipt,
    )
    print(json.dumps({"status": "pass", "result_json": str(args.result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
