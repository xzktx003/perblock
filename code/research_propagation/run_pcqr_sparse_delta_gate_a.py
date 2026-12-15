#!/usr/bin/env python3
"""Run the CPU equivalence gate for exact sparse W3 deployment deltas."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from research_propagation.pcqr_sparse_deployment_delta import (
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
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/results/pcqr_sparse_delta_gate_a")


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_code_output_root(path: Path) -> Path:
    resolved = path.resolve()
    code_root = Path("code").resolve()
    if resolved != code_root and code_root not in resolved.parents:
        raise ValueError(f"--output-dir must resolve under {code_root}")
    return resolved


def _run() -> dict[str, Any]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260916)
    records = []
    method_materializations = 0
    oracle_materializations = 0
    for index, module_name in enumerate(MODULES):
        state = _synthetic_state(index)
        route, _accumulator = _route_from_streaming_statistics(module_name, state)
        certificate = build_sparse_deployment_delta(state, route)
        validate_sparse_deployment_delta(certificate, state=state, route=route)
        x = torch.randn((2, certificate.in_features), generator=generator, dtype=torch.float64)
        sparse_tangent = sparse_output_tangent(x, certificate)

        # Dense construction is used only as a Gate-A equivalence oracle.
        dense_trial = materialize_route_certificate(state, route)
        oracle_materializations += 1
        dense_delta = dense_trial.hard_weight.double() - state.current.hard_weight.double()
        dense_tangent = x @ dense_delta.t()
        max_abs_error = float((sparse_tangent - dense_tangent).abs().max().item())
        if max_abs_error > 1e-12:
            raise RuntimeError(
                f"sparse tangent differs from dense oracle beyond FP64 accumulation tolerance for {module_name}"
            )
        records.append(
            {
                "module_name": module_name,
                "route_certificate_hash": route.certificate_hash,
                "certificate": dataclasses.asdict(certificate),
                "max_abs_tangent_error": max_abs_error,
                "dense_oracle_used": True,
            }
        )
    return {
        "claim_boundary": "CPU exact sparse-vs-dense deployment equivalence only; no Qwen or quality claim",
        "module_count": len(MODULES),
        "records": records,
        "costs": {
            "gpu_calls": 0,
            "method_full_candidate_weight_tensors": method_materializations,
            "method_candidate_checkpoint_bytes": 0,
            "dense_oracle_materializations_for_gate_a_only": oracle_materializations,
        },
    }


def _build_result() -> dict[str, Any]:
    started = time.perf_counter()
    paths = {
        "runner": Path(__file__).resolve(),
        "sparse_delta": Path(__file__).resolve().with_name("pcqr_sparse_deployment_delta.py"),
        "v11_router": Path(__file__).resolve().with_name("pcqr_v11_module_router.py"),
        "v11_transaction": Path(__file__).resolve().with_name("pcqr_v11_global_transaction.py"),
        # The frozen synthetic states and streaming routes used by this gate
        # are defined in the V11 pilot.  Bind that fixture source explicitly so
        # a locally re-signed receipt cannot silently change the oracle inputs.
        "v11_fixture": Path(__file__).resolve().with_name("run_pcqr_v11_block28_pilot.py"),
    }
    result = {
        "runner": "pcqr_exact_sparse_w3_deployment_delta_gate_a_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_hashes": {name: _source_hash(path) for name, path in paths.items()},
        "result": _run(),
        "wall_seconds": time.perf_counter() - started,
        "self_hash": "",
    }
    result["self_hash"] = _canonical_hash(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exact sparse W3 deployment delta CPU Gate A.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    root = _ensure_code_output_root(args.output_dir)
    target = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    target.mkdir(parents=True, exist_ok=False)
    result = _build_result()
    path = target / "result.json"
    path.write_bytes(_canonical_json_bytes(result) + b"\n")
    print(json.dumps({"result_path": str(path), "self_hash": result["self_hash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
