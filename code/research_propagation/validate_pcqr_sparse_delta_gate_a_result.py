#!/usr/bin/env python3
"""Validate exact sparse W3 deployment-delta Gate-A receipts.

The validator rebuilds the frozen seven synthetic states/routes from current
source, reconstructs every sparse deployment-delta certificate, and recomputes
the sparse-vs-dense tangent oracle used by the runner.  It therefore rejects
self-consistent local re-signing of nested certificates or the top-level
receipt when the payload no longer matches the frozen runner semantics.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from research_propagation.pcqr_sparse_deployment_delta import (
    CLAIM_BOUNDARY,
    SPARSE_DELTA_VERSION,
    SparseDeploymentDeltaCertificate,
    SparseGroupDelta,
    build_sparse_deployment_delta,
    sparse_output_tangent,
    validate_sparse_deployment_delta,
)
from research_propagation.pcqr_v11_global_transaction import materialize_route_certificate
from research_propagation.run_pcqr_v11_block28_pilot import (
    _route_from_streaming_statistics,
    _synthetic_state,
)


MODULES = tuple(f"synthetic.module.{index}" for index in range(7))
RUNNER_GENERATOR_SEED = 20260916
EXPECTED_RUNNER = "pcqr_exact_sparse_w3_deployment_delta_gate_a_v1"
EXPECTED_CLAIM = "CPU exact sparse-vs-dense deployment equivalence only; no Qwen or quality claim"
EXPECTED_COSTS = {
    "gpu_calls": 0,
    "method_full_candidate_weight_tensors": 0,
    "method_candidate_checkpoint_bytes": 0,
    "dense_oracle_materializations_for_gate_a_only": 7,
}


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    paths = {
        "runner": root / "run_pcqr_sparse_delta_gate_a.py",
        "sparse_delta": root / "pcqr_sparse_deployment_delta.py",
        "v11_router": root / "pcqr_v11_module_router.py",
        "v11_transaction": root / "pcqr_v11_global_transaction.py",
        "v11_fixture": root / "run_pcqr_v11_block28_pilot.py",
    }
    return {name: _source_sha256(path) for name, path in paths.items()}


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


def _validate_top_level_signature(result: Mapping[str, Any]) -> None:
    if "self_hash" not in result:
        raise ValueError("missing result self_hash")
    unsigned = dict(result)
    observed_self_hash = unsigned["self_hash"]
    unsigned["self_hash"] = ""
    if observed_self_hash != canonical_hash(unsigned):
        raise ValueError("result self_hash mismatch")


def _validate_result_envelope(result: Mapping[str, Any]) -> Mapping[str, Any]:
    if result.get("runner") != EXPECTED_RUNNER:
        raise ValueError("runner identity mismatch")
    _validate_top_level_signature(result)
    if result.get("source_hashes") != expected_source_hashes():
        raise ValueError("source hashes mismatch")
    body = result.get("result")
    if not isinstance(body, Mapping):
        raise ValueError("result body must be an object")
    if body.get("claim_boundary") != EXPECTED_CLAIM:
        raise ValueError("claim boundary mismatch")
    if body.get("module_count") != len(MODULES):
        raise ValueError("module count mismatch")
    if body.get("costs") != EXPECTED_COSTS:
        raise ValueError("cost envelope mismatch")
    records = body.get("records")
    if not isinstance(records, list) or len(records) != len(MODULES):
        raise ValueError("record count mismatch")
    return body


def _recompute_tangent_error(
    *,
    certificate: SparseDeploymentDeltaCertificate,
    module_index: int,
    generator: torch.Generator,
) -> float:
    state = _synthetic_state(module_index)
    route, _accumulator = _route_from_streaming_statistics(MODULES[module_index], state)
    validate_sparse_deployment_delta(certificate, state=state, route=route)
    rebuilt = build_sparse_deployment_delta(state, route)
    if certificate != rebuilt:
        raise ValueError(f"{MODULES[module_index]} certificate differs from rebuilt certificate")

    x = torch.randn((2, certificate.in_features), generator=generator, dtype=torch.float64)
    sparse_tangent = sparse_output_tangent(x, certificate)
    dense_trial = materialize_route_certificate(state, route)
    dense_delta = dense_trial.hard_weight.double() - state.current.hard_weight.double()
    dense_tangent = x @ dense_delta.t()
    return float((sparse_tangent - dense_tangent).abs().max().item())


def _validate_record(record: Mapping[str, Any], module_index: int, generator: torch.Generator) -> None:
    module_name = MODULES[module_index]
    if record.get("module_name") != module_name:
        raise ValueError("record order/module name mismatch")
    state = _synthetic_state(module_index)
    route, _accumulator = _route_from_streaming_statistics(module_name, state)
    if record.get("route_certificate_hash") != route.certificate_hash:
        raise ValueError(f"{module_name} route hash mismatch")
    if record.get("dense_oracle_used") is not True:
        raise ValueError(f"{module_name} dense oracle flag mismatch")
    certificate_payload = record.get("certificate")
    if not isinstance(certificate_payload, Mapping):
        raise ValueError(f"{module_name} certificate payload must be an object")
    certificate = sparse_certificate_from_dict(certificate_payload)
    if certificate.sparse_delta_version != SPARSE_DELTA_VERSION:
        raise ValueError(f"{module_name} sparse delta version mismatch")
    if certificate.claim_boundary != CLAIM_BOUNDARY:
        raise ValueError(f"{module_name} sparse delta claim mismatch")
    if certificate.route_certificate_hash != route.certificate_hash:
        raise ValueError(f"{module_name} certificate route hash mismatch")
    max_abs_error = _recompute_tangent_error(
        certificate=certificate,
        module_index=module_index,
        generator=generator,
    )
    observed_error = record.get("max_abs_tangent_error")
    if not isinstance(observed_error, (int, float)) or isinstance(observed_error, bool):
        raise ValueError(f"{module_name} tangent error must be numeric")
    if not math.isclose(float(observed_error), max_abs_error, rel_tol=0.0, abs_tol=0.0):
        raise ValueError(f"{module_name} max_abs_tangent_error mismatch")
    if max_abs_error > 1e-12:
        raise ValueError(f"{module_name} sparse tangent differs from dense oracle")


def validate_sparse_delta_gate_a_result(result: Mapping[str, Any]) -> None:
    body = _validate_result_envelope(result)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(RUNNER_GENERATOR_SEED)
    records = body["records"]
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError("record payload must be an object")
        _validate_record(record, index, generator)


def validate_sparse_delta_gate_a_result_file(path: str | Path) -> None:
    validate_sparse_delta_gate_a_result(json.loads(Path(path).read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a sparse deployment-delta Gate-A result.json receipt.")
    parser.add_argument("result_json", type=Path)
    args = parser.parse_args()
    validate_sparse_delta_gate_a_result_file(args.result_json)
    print(json.dumps({"status": "pass", "result_json": str(args.result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
