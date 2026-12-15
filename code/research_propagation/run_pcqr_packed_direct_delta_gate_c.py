#!/usr/bin/env python3
"""Gate C: packed-direct sparse delta certificates from a real W3 checkpoint.

This runner consumes the frozen Gate-B receipt as the upstream full-state
oracle/route source, then rebuilds each sparse deployment delta directly from
the touched packed safetensors cells.  It deliberately does not generate new
routes, unpack full modules, construct SliceState, or write checkpoints.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch

from research_propagation.pareto_code_proximal_refinement import tensor_sha256
from research_propagation.pcqr_packed_direct_delta import (
    CLAIM_BOUNDARY as PACKED_DIRECT_CLAIM_BOUNDARY,
    PACKED_DIRECT_DELTA_VERSION,
    build_packed_direct_sparse_delta,
    packed_direct_output_tangent,
    validate_packed_direct_delta,
)
from research_propagation.run_pcqr_real_packed_sparse_delta_gate_b import (
    ROUTE_ORIGIN as GATE_B_ROUTE_ORIGIN,
    ROUTE_SOURCE as GATE_B_ROUTE_SOURCE,
    TANGENT_BATCH,
    TANGENT_SEED,
    _weight_map,
    module_shard,
)
from research_propagation.validate_pcqr_real_packed_identity import DEFAULT_MODEL_DIR, load_index, sha256_file
from research_propagation.validate_pcqr_real_packed_sparse_delta_gate_b_result import route_from_dict


RUNNER = "pcqr_packed_direct_sparse_delta_gate_c_v1"
DEFAULT_GATE_B_RECEIPT = Path(
    "code/research_propagation/results/pcqr_real_packed_sparse_delta_gate_b/"
    "20260916T065026.341687Z/result.json"
)
FORMAL_GATE_B_RECEIPT_SHA256 = "d2cee9b91d81127f3f4491e6adc3fb1a800d3cf891b0b911b2d829f81668df50"
FORMAL_GATE_B_RECEIPT_SELF_HASH = "bcf1c634794558e39bde93da30e22b73193e31e481bb4b607c1b1ced0ad3468d"
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/results/pcqr_packed_direct_delta_gate_c")
CLAIM_BOUNDARY = (
    "real packed W3 touched-cell sparse-delta certificate; routes and full-state oracle are inherited "
    "from the frozen Gate-B receipt; this gate removes full SliceState/full-unpack construction only from "
    "the deployment-delta construction stage, not from upstream route generation"
)
ATTESTATION_BOUNDARY = (
    "deterministic scientific payload is independently reconstructable from checkpoint plus Gate-B receipt; "
    "created_utc and wall_seconds are informational host metadata and are not trusted-clock evidence"
)


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _ensure_code_output_root(path: Path) -> Path:
    resolved = path.resolve()
    code_root = Path("code").resolve()
    if resolved != code_root and code_root not in resolved.parents:
        raise ValueError(f"--output-dir must resolve under {code_root}")
    return resolved


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    paths = {
        "runner": root / "run_pcqr_packed_direct_delta_gate_c.py",
        "validator": root / "validate_pcqr_packed_direct_delta_gate_c_result.py",
        "packed_direct_core": root / "pcqr_packed_direct_delta.py",
        "gate_b_runner": root / "run_pcqr_real_packed_sparse_delta_gate_b.py",
        "gate_b_validator_parser": root / "validate_pcqr_real_packed_sparse_delta_gate_b_result.py",
        "identity": root / "validate_pcqr_real_packed_identity.py",
        "router": root / "pcqr_v11_module_router.py",
    }
    return {name: sha256_file(path) for name, path in paths.items()}


def _load_gate_b_receipt(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Gate-B receipt must be a JSON object")
    if not isinstance(payload.get("records"), list) or not payload["records"]:
        raise ValueError("Gate-B receipt must contain non-empty records")
    if path.resolve() == DEFAULT_GATE_B_RECEIPT.resolve():
        if sha256_file(path) != FORMAL_GATE_B_RECEIPT_SHA256:
            raise ValueError("frozen formal Gate-B receipt file hash mismatch")
        if payload.get("self_hash") != FORMAL_GATE_B_RECEIPT_SELF_HASH:
            raise ValueError("frozen formal Gate-B receipt self hash mismatch")
    return payload


def _normal_json(value: object) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _compare_packed_to_gate_b_oracle(
    *,
    packed_certificate: Mapping[str, Any],
    gate_b_certificate: Mapping[str, Any],
    module_name: str,
) -> dict[str, Any]:
    checks = {
        "affected_groups_match_gate_b": packed_certificate.get("affected_groups") == gate_b_certificate.get("affected_groups"),
        "affected_group_count_match_gate_b": packed_certificate.get("affected_group_count")
        == gate_b_certificate.get("affected_group_count"),
        "projected_qparam_step_hash_match_gate_b": packed_certificate.get("projected_qparam_step_hash")
        == gate_b_certificate.get("projected_qparam_step_hash"),
        "source_current_hash_match_gate_b": packed_certificate.get("source_current_hash")
        == gate_b_certificate.get("source_current_hash"),
        "anchor_spec_hash_match_gate_b": packed_certificate.get("anchor_spec_hash")
        == gate_b_certificate.get("anchor_spec_hash"),
    }
    packed_records = packed_certificate.get("group_records")
    gate_b_records = gate_b_certificate.get("group_records")
    if not isinstance(packed_records, list) or not isinstance(gate_b_records, list):
        raise ValueError(f"{module_name} certificate records must be lists")
    if len(packed_records) != len(gate_b_records):
        raise ValueError(f"{module_name} Gate-C/Gate-B group record count mismatch")
    group_checks: list[dict[str, Any]] = []
    for packed, gate_b in zip(packed_records, gate_b_records, strict=True):
        row = {
            "row_index": packed.get("row_index"),
            "group_index": packed.get("group_index"),
            "current_group_hash_match_gate_b": packed.get("current_group_hash") == gate_b.get("current_group_hash"),
            "trial_group_hash_match_gate_b": packed.get("trial_group_hash") == gate_b.get("trial_group_hash"),
            "delta_group_hash_match_gate_b": packed.get("delta_group_hash") == gate_b.get("delta_group_hash"),
            "delta_values_hex_match_gate_b": packed.get("delta_values_hex") == gate_b.get("delta_values_hex"),
            "nonzero_values_match_gate_b": packed.get("nonzero_values") == gate_b.get("nonzero_values"),
        }
        if not all(value for key, value in row.items() if key.endswith("_match_gate_b")):
            raise ValueError(f"{module_name} packed-direct group differs from Gate-B oracle")
        group_checks.append(row)
    if not all(checks.values()):
        raise ValueError(f"{module_name} packed-direct certificate differs from Gate-B oracle")
    checks["group_checks"] = group_checks
    return checks


def _module_record(
    *,
    model_dir: Path,
    weight_map: Mapping[str, str],
    gate_b_record: Mapping[str, Any],
    checkpoint_index_hash: str,
    generator: torch.Generator,
) -> dict[str, Any]:
    module = str(gate_b_record["module_name"])
    route_payload = gate_b_record.get("route")
    gate_b_certificate = gate_b_record.get("certificate")
    if not isinstance(route_payload, Mapping) or not isinstance(gate_b_certificate, Mapping):
        raise ValueError(f"{module} Gate-B record is missing route/certificate objects")
    route = route_from_dict(route_payload)
    shard = module_shard(weight_map, module)
    if gate_b_record.get("shard") != shard:
        raise ValueError(f"{module} Gate-B shard field no longer matches checkpoint index")
    gate_b_shard_hash = str(gate_b_record["shard_sha256"])
    certificate = build_packed_direct_sparse_delta(
        model_dir=model_dir,
        weight_map=weight_map,
        module_name=module,
        route=route,
        checkpoint_index_hash=checkpoint_index_hash,
        shard_sha256=gate_b_shard_hash,
    )
    validate_packed_direct_delta(certificate)
    certificate_payload = _normal_json(dataclasses.asdict(certificate))
    oracle_checks = _compare_packed_to_gate_b_oracle(
        packed_certificate=certificate_payload,
        gate_b_certificate=gate_b_certificate,
        module_name=module,
    )
    x = torch.randn((TANGENT_BATCH, certificate.in_features), generator=generator, dtype=torch.float64)
    tangent = packed_direct_output_tangent(x, certificate)
    tangent_hash = tensor_sha256(tangent.float())
    if tangent_hash != gate_b_record.get("tangent_hash"):
        raise ValueError(f"{module} packed-direct tangent hash differs from Gate-B full-state oracle")
    read_receipt = certificate.read_receipt
    gate_b_costs = gate_b_record.get("costs")
    if not isinstance(gate_b_costs, Mapping):
        raise ValueError(f"{module} Gate-B cost payload must be an object")
    return {
        "module_name": module,
        "route_kind": gate_b_record.get("route_kind"),
        "route_origin": gate_b_record.get("route_origin"),
        "route_source": gate_b_record.get("route_source"),
        "route_certificate_hash": route.certificate_hash,
        "shard": shard,
        "shard_sha256": gate_b_shard_hash,
        "certificate": certificate_payload,
        "gate_b_oracle_checks": oracle_checks,
        "tangent_hash": tangent_hash,
        "gate_b_tangent_hash": gate_b_record.get("tangent_hash"),
        "max_abs_tangent_error_vs_gate_b_oracle": 0.0,
        "costs": {
            "logical_packed_tensor_payload_bytes_materialized": read_receipt.logical_tensor_payload_bytes_materialized,
            "certificate_build_integrity_bytes_scanned": read_receipt.integrity_file_bytes_scanned,
            "touched_group_delta_bytes": certificate.touched_group_delta_bytes,
            "max_accounted_derived_tensor_bytes_per_group": certificate.max_accounted_derived_tensor_bytes_per_group,
            "dense_candidate_weight_bytes_avoided": certificate.dense_candidate_weight_bytes_avoided,
            "dense_hard_and_surrogate_weight_bytes_avoided": certificate.dense_hard_and_surrogate_weight_bytes_avoided,
            "gate_b_slice_state_accounted_tensor_bytes_reference": int(gate_b_costs["slice_state_accounted_tensor_bytes"]),
            "gate_b_unpacked_quant_state_bytes_reference": int(gate_b_costs["unpacked_quant_state_bytes"]),
            "gate_b_full_module_packed_tensor_bytes_reference": int(gate_b_costs["packed_tensor_bytes_loaded"]),
            "upstream_route_generation_cost_removed": False,
            "full_module_unpack_count": certificate.full_module_unpack_count,
            "full_candidate_weight_tensors": certificate.full_candidate_weight_tensors,
            "materialization_calls": certificate.materialization_calls,
            "candidate_checkpoint_bytes": certificate.candidate_checkpoint_bytes,
            "checkpoint_write_bytes": 0,
            "gpu_calls": 0,
        },
    }


def build_result(
    *,
    gate_b_receipt_path: Path = DEFAULT_GATE_B_RECEIPT,
    expected_model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    started = time.perf_counter()
    gate_b_receipt_path = Path(gate_b_receipt_path)
    gate_b = _load_gate_b_receipt(gate_b_receipt_path)
    model_dir = Path(str(gate_b.get("model_dir")))
    if model_dir.resolve() != Path(expected_model_dir).resolve():
        raise ValueError("Gate-B receipt model_dir differs from the expected checkpoint")
    index = load_index(model_dir)
    weight_map = _weight_map(index)
    index_path = model_dir / "model.safetensors.index.json"
    checkpoint_index_hash = sha256_file(index_path)
    modules = [str(record["module_name"]) for record in gate_b["records"]]
    shards = sorted({module_shard(weight_map, module) for module in modules})
    tracked_paths = [index_path, *[model_dir / shard for shard in shards]]
    pre_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    generator = torch.Generator(device="cpu")
    generator.manual_seed(TANGENT_SEED)
    records = [
        _module_record(
            model_dir=model_dir,
            weight_map=weight_map,
            gate_b_record=record,
            checkpoint_index_hash=checkpoint_index_hash,
            generator=generator,
        )
        for record in gate_b["records"]
    ]
    post_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    if pre_hashes != post_hashes:
        raise RuntimeError("checkpoint hashes changed during read-only Gate C")
    costs: dict[str, int | bool] = {}
    for key in tuple(records[0]["costs"]) if records else ():
        values = [record["costs"][key] for record in records]
        if all(isinstance(value, bool) for value in values):
            costs[key] = any(bool(value) for value in values)
        elif key.startswith("max_"):
            costs[key] = max(int(value) for value in values)
        else:
            costs[key] = sum(int(value) for value in values)
    unique_checkpoint_bytes = sum(int(path.stat().st_size) for path in tracked_paths)
    certificate_scan_bytes = int(costs.get("certificate_build_integrity_bytes_scanned", 0))
    costs["runner_pre_post_checkpoint_integrity_bytes_scanned"] = 2 * unique_checkpoint_bytes
    costs["total_accounted_checkpoint_integrity_bytes_scanned"] = (
        certificate_scan_bytes + 2 * unique_checkpoint_bytes
    )
    result = {
        "runner": RUNNER,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "attestation_boundary": ATTESTATION_BOUNDARY,
        "claim_boundary": CLAIM_BOUNDARY,
        "model_dir": str(model_dir),
        "index_path": str(index_path),
        "gate_b_receipt_path": str(gate_b_receipt_path),
        "gate_b_receipt_sha256": sha256_file(gate_b_receipt_path),
        "gate_b_receipt_self_hash": gate_b.get("self_hash"),
        "gate_b_runner": gate_b.get("runner"),
        "gate_b_route_origin": gate_b.get("route_origin", GATE_B_ROUTE_ORIGIN),
        "gate_b_route_source": gate_b.get("route_source", GATE_B_ROUTE_SOURCE),
        "route_generation_note": (
            "Gate C reuses the frozen Gate-B formal routes; upstream route construction and Gate-B "
            "full-state oracle costs are bound as references, not eliminated by this construction-stage gate."
        ),
        "packed_direct_version": PACKED_DIRECT_DELTA_VERSION,
        "packed_direct_claim_boundary": PACKED_DIRECT_CLAIM_BOUNDARY,
        "modules": modules,
        "cpu_only": True,
        "cuda_used": False,
        "model_loaded": False,
        "full_module_quant_tensors_loaded": False,
        "touched_packed_tensor_slices_loaded": True,
        "full_transformers_model_loaded": False,
        "checkpoint_modified": False,
        "checkpoint_write_bytes": 0,
        "safe_open_read_only": True,
        "source_hashes": _source_hashes(),
        "pre_hashes": pre_hashes,
        "post_hashes": post_hashes,
        "pre_post_shard_hashes_equal": pre_hashes == post_hashes,
        "records": records,
        "costs": costs,
        "wall_seconds": time.perf_counter() - started,
        "self_hash": "",
    }
    result["self_hash"] = canonical_hash(result)
    return result


def write_result(result: Mapping[str, Any], output_root: Path) -> Path:
    output_root = _ensure_code_output_root(output_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = output_root / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a packed-direct sparse-delta Gate-C receipt.")
    parser.add_argument("--gate-b-receipt", type=Path, default=DEFAULT_GATE_B_RECEIPT)
    parser.add_argument("--expected-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    result = build_result(gate_b_receipt_path=args.gate_b_receipt, expected_model_dir=args.expected_model_dir)
    output_path = write_result(result, args.output_dir)
    print(json.dumps({"status": "pass", "result_json": str(output_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
