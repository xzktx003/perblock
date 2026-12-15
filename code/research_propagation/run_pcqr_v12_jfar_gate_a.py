#!/usr/bin/env python3
"""Run the deterministic CPU-only PCQR-V12 JFAR Gate-A cases."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import time

from research_propagation.pcqr_v12_joint_pair_router import (
    FoldDirectionalDelta,
    build_fold_directional_delta,
    build_joint_pair_selection,
    route_universe_hash,
    validate_joint_pair_selection,
)
from research_propagation.run_pcqr_v102_single_module import sha256_file, write_json_exclusive
from research_propagation.run_pcqr_v11_block28_pilot import (
    CONSTRUCTION_SEGMENTS,
    _build_synthetic_universe,
    construction_identity_hash,
)


RUNNER_VERSION = "pcqr_v12_jfar_cpu_gate_a_runner_v1"


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _products(total: float, count: int) -> tuple[float, ...]:
    if count <= 0:
        raise ValueError("synthetic route must expose non-empty sparse support")
    unit = float(total) / count
    values = [unit] * count
    values[-1] += float(total) - math.fsum(values)
    return tuple(values)


def _fold_identity_hashes(construction_hash: str) -> tuple[str, str, str]:
    return tuple(
        _canonical_hash({"construction_identity_hash": construction_hash, "segment": segment, "fold_index": index})
        for index, segment in enumerate(CONSTRUCTION_SEGMENTS)
    )  # type: ignore[return-value]


def _case_deltas(
    routes,
    *,
    construction_hash: str,
    fold_hashes: tuple[str, str, str],
    values: dict[tuple[str, int], tuple[float, float]],
    default: tuple[float, float],
) -> dict[str, tuple[FoldDirectionalDelta, ...]]:
    result: dict[str, tuple[FoldDirectionalDelta, ...]] = {}
    for route in routes:
        support_count = len(route.selected_code_indices) + len(route.selected_scale_group_indices)
        rows = []
        for fold_index in range(3):
            reconstruction, terminal = values.get((route.module_name, fold_index), default)
            rows.append(
                build_fold_directional_delta(
                    module_name=route.module_name,
                    fold_index=fold_index,
                    route=route,
                    construction_identity_hash=construction_hash,
                    fold_identity_hash=fold_hashes[fold_index],
                    reconstruction_products=_products(reconstruction, support_count),
                    terminal_products=_products(terminal, support_count),
                )
            )
        result[route.module_name] = tuple(rows)
    return result


def run_gate_a() -> dict[str, object]:
    started = time.perf_counter()
    _states, routes, _accumulators = _build_synthetic_universe()
    module_order = tuple(route.module_name for route in routes)
    route_hash = route_universe_hash(routes)
    construction_hash = construction_identity_hash()
    fold_hashes = _fold_identity_hashes(construction_hash)
    expected_independent = tuple(
        route.module_name
        for route in sorted(
            routes,
            key=lambda route: (
                route.surrogate_objective_delta,
                route.module_name,
                route.source_current_hash,
                route.certificate_hash,
            ),
        )[:2]
    )

    baseline_deltas = _case_deltas(
        routes,
        construction_hash=construction_hash,
        fold_hashes=fold_hashes,
        values={},
        default=(-0.01, -0.01),
    )
    baseline = build_joint_pair_selection(
        module_order=module_order,
        routes=routes,
        fold_deltas=baseline_deltas,
        expected_route_universe_hash=route_hash,
        expected_construction_identity_hash=construction_hash,
        expected_fold_identity_hashes=fold_hashes,
    )
    validate_joint_pair_selection(
        baseline,
        module_order=module_order,
        routes=routes,
        fold_deltas=baseline_deltas,
        expected_route_universe_hash=route_hash,
        expected_construction_identity_hash=construction_hash,
        expected_fold_identity_hashes=fold_hashes,
    )
    if baseline.selected_pair is None or baseline.selected_pair.pair_modules != expected_independent:
        raise RuntimeError("zero-conflict JFAR case did not reproduce independent V11 Top-2")

    first, second = expected_independent
    conflict_values = {
        (first, 1): (0.1, 0.1),
        (second, 1): (0.1, 0.1),
    }
    conflict_deltas = _case_deltas(
        routes,
        construction_hash=construction_hash,
        fold_hashes=fold_hashes,
        values=conflict_values,
        default=(-0.2, -0.2),
    )
    conflict = build_joint_pair_selection(
        module_order=module_order,
        routes=routes,
        fold_deltas=conflict_deltas,
        expected_route_universe_hash=route_hash,
        expected_construction_identity_hash=construction_hash,
        expected_fold_identity_hashes=fold_hashes,
    )
    validate_joint_pair_selection(
        conflict,
        module_order=module_order,
        routes=routes,
        fold_deltas=conflict_deltas,
        expected_route_universe_hash=route_hash,
        expected_construction_identity_hash=construction_hash,
        expected_fold_identity_hashes=fold_hashes,
    )
    if conflict.selected_pair is None or conflict.selected_pair.pair_modules == expected_independent:
        raise RuntimeError("joint-conflict case failed to change the selected pair")

    reject_deltas = _case_deltas(
        routes,
        construction_hash=construction_hash,
        fold_hashes=fold_hashes,
        values={},
        default=(0.01, 0.01),
    )
    reject = build_joint_pair_selection(
        module_order=module_order,
        routes=routes,
        fold_deltas=reject_deltas,
        expected_route_universe_hash=route_hash,
        expected_construction_identity_hash=construction_hash,
        expected_fold_identity_hashes=fold_hashes,
    )
    validate_joint_pair_selection(
        reject,
        module_order=module_order,
        routes=routes,
        fold_deltas=reject_deltas,
        expected_route_universe_hash=route_hash,
        expected_construction_identity_hash=construction_hash,
        expected_fold_identity_hashes=fold_hashes,
    )
    if reject.status != "reject" or reject.failure != "no_eligible_pair":
        raise RuntimeError("all-positive case did not fail closed")

    payload: dict[str, object] = {
        "runner_version": RUNNER_VERSION,
        "mode": "cpu_synthetic_gate_a",
        "status": "pass",
        "claim_boundary": "joint_fold_feasibility_only_not_quality_not_true_interaction",
        "construction_identity_hash": construction_hash,
        "fold_identity_hashes": fold_hashes,
        "route_universe_hash": route_hash,
        "module_order": module_order,
        "expected_independent_top2": expected_independent,
        "baseline": dataclasses.asdict(baseline),
        "joint_conflict": dataclasses.asdict(conflict),
        "all_positive": dataclasses.asdict(reject),
        "cost_counters": {
            "pair_certificates_per_case": 21,
            "cases": 3,
            "model_calls": 0,
            "materialization_calls": 0,
            "candidate_checkpoint_bytes": 0,
            "gpu_bytes": 0,
            "wall_seconds": time.perf_counter() - started,
        },
        "source_sha256": {
            "runner": sha256_file(Path(__file__)),
            "joint_pair_router": sha256_file(Path(__file__).with_name("pcqr_v12_joint_pair_router.py")),
        },
    }
    payload["selfhash"] = _canonical_hash(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run_gate_a()
    write_json_exclusive(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
