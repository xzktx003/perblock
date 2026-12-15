#!/usr/bin/env python3
"""PCQR-V19 raw-fold safe-screening CPU Gate-A runner.

This runner is intentionally synthetic and CPU-only.  It verifies the raw
tensor screening theorem before any Qwen/V17 adapter integration:

* dual certificates remain lower bounds under exhaustive enumeration;
* certified skips do not hide strict improvements;
* strict survivor masks keep every strict-improver state/action support; and
* adapter keep masks always retain the supplied incumbent support.

The benchmark is a scaling sanity check for the raw screening front-end.  It is
not evidence of model quality, SOTA status, or ICLR readiness.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import random
import resource
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from research_propagation.pcqr_v19_raw_fold_safe_screening import (  # type: ignore[import-not-found,import-untyped]
    VERSION as CORE_VERSION,
    solve_raw_fold_safe_screening,
    unpack_bool_mask,
    validate_raw_fold_safe_screening_certificate,
)


RUNNER_VERSION = "pcqr_v19_raw_fold_gate_a_runner_v2"
DEFAULT_EXHAUSTIVE_CASES = 240
DEFAULT_SUBGRADIENT_STEPS = 6
DEFAULT_BENCHMARK_GROUPS = (8, 16, 32, 64)
DEFAULT_BENCHMARK_COORDINATES = 16
DEFAULT_BENCHMARK_DIRECTIONS = 4
DEFAULT_BENCHMARK_STEPS = 4


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(payload: Any) -> str:
    return _sha256_bytes(_normal_json(payload).encode("utf-8"))


def _source_paths() -> dict[str, Path]:
    base = Path(__file__).resolve().parent
    return {
        "runner": Path(__file__).resolve(),
        "runner_test": base / "tests" / "test_run_pcqr_v19_raw_fold_gate_a.py",
        "core_test": base / "tests" / "test_pcqr_v19_raw_fold_safe_screening.py",
        "core": base / "pcqr_v19_raw_fold_safe_screening.py",
    }


def source_hashes() -> dict[str, str]:
    paths = _source_paths()
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Gate-A source manifest is incomplete: {missing}")
    return {name: _sha256_bytes(path.read_bytes()) for name, path in paths.items()}


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes.  This project runs on
    # Linux, but the branch keeps local developer runs interpretable.
    if usage < 10_000_000:
        return int(usage * 1024)
    return int(usage)


def _incumbent(scale_dev: npt.NDArray[np.float64], scale_audit: npt.NDArray[np.float64]) -> tuple[float, float]:
    return float(np.sum(scale_dev[:, 0])), float(np.sum(scale_audit[:, 0]))


def _random_exhaustive_problem(
    seed: int,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    int,
    int,
    float,
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    rng = random.Random(seed)
    group_count = rng.randint(1, 3)
    coordinate_count = rng.randint(1, 2)
    direction_count = rng.randint(1, 2)
    scale_dev: npt.NDArray[np.float64] = np.zeros((group_count, 2), dtype=np.float64)
    scale_audit: npt.NDArray[np.float64] = np.zeros((group_count, 2), dtype=np.float64)
    code_dev: npt.NDArray[np.float64] = np.zeros(
        (group_count, 2, coordinate_count, direction_count), dtype=np.float64
    )
    code_audit: npt.NDArray[np.float64] = np.zeros_like(code_dev)
    legal: npt.NDArray[np.bool_] = np.zeros(
        (group_count, 2, coordinate_count, direction_count), dtype=np.bool_
    )
    for group_index in range(group_count):
        for state_index in range(2):
            scale_dev[group_index, state_index] = float(rng.randint(-3, 4))
            scale_audit[group_index, state_index] = float(rng.randint(-3, 4))
            for coordinate_index in range(coordinate_count):
                has_legal = False
                for direction_index in range(direction_count):
                    is_legal = rng.random() < 0.65
                    legal[group_index, state_index, coordinate_index, direction_index] = is_legal
                    has_legal = has_legal or is_legal
                    code_dev[group_index, state_index, coordinate_index, direction_index] = float(rng.randint(-5, 5))
                    code_audit[group_index, state_index, coordinate_index, direction_index] = float(rng.randint(-4, 5))
                if not has_legal and rng.random() < 0.35:
                    legal[group_index, state_index, coordinate_index, rng.randrange(direction_count)] = True

    code_budget = rng.randint(0, min(group_count * coordinate_count, 4))
    scale_budget = rng.randint(0, group_count)
    _, incumbent_audit = _incumbent(scale_dev, scale_audit)
    audit_threshold = incumbent_audit + float(rng.randint(0, 5))
    incumbent_state = np.zeros_like(scale_dev, dtype=np.bool_)
    incumbent_state[:, 0] = True
    incumbent_action = np.zeros_like(legal, dtype=np.bool_)
    if np.any(legal) and rng.random() < 0.25:
        group_index = rng.randrange(group_count)
        state_index = 0
        coordinate_index = rng.randrange(coordinate_count)
        legal_dirs = np.flatnonzero(legal[group_index, state_index, coordinate_index])
        if legal_dirs.size:
            incumbent_action[group_index, state_index, coordinate_index, int(legal_dirs[0])] = True
    return scale_dev, scale_audit, code_dev, code_audit, legal, code_budget, scale_budget, audit_threshold, incumbent_state, incumbent_action


def _bruteforce_feasible(
    scale_dev: npt.NDArray[np.float64],
    scale_audit: npt.NDArray[np.float64],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
    *,
    code_budget: int,
    scale_budget: int,
    audit_threshold: float,
) -> tuple[float, list[tuple[tuple[int, tuple[int | None, ...]], ...]]]:
    group_count, _, coordinate_count, direction_count = code_dev.shape
    choices_by_group: list[list[tuple[int, tuple[int | None, ...], int, int, float, float]]] = []
    for group_index in range(group_count):
        group_choices: list[tuple[int, tuple[int | None, ...], int, int, float, float]] = []
        for state_index in range(2):
            per_coordinate: list[list[int | None]] = [[None] for _ in range(coordinate_count)]
            for coordinate_index in range(coordinate_count):
                for direction_index in range(direction_count):
                    if bool(legal[group_index, state_index, coordinate_index, direction_index]):
                        per_coordinate[coordinate_index].append(direction_index)
            for directions in itertools.product(*per_coordinate):
                code_count = sum(direction is not None for direction in directions)
                scale_count = int(state_index == 1)
                dev = float(scale_dev[group_index, state_index])
                audit = float(scale_audit[group_index, state_index])
                for coordinate_index, direction in enumerate(directions):
                    if direction is None:
                        continue
                    dev += float(code_dev[group_index, state_index, coordinate_index, direction])
                    audit += float(code_audit[group_index, state_index, coordinate_index, direction])
                group_choices.append((state_index, tuple(directions), code_count, scale_count, dev, audit))
        choices_by_group.append(group_choices)

    optimum = math.inf
    feasible: list[tuple[tuple[int, tuple[int | None, ...]], ...]] = []
    for combo in itertools.product(*choices_by_group):
        code_count = sum(item[2] for item in combo)
        scale_count = sum(item[3] for item in combo)
        audit = sum(item[5] for item in combo)
        if code_count > code_budget or scale_count > scale_budget or audit > audit_threshold:
            continue
        dev = sum(item[4] for item in combo)
        optimum = min(optimum, float(dev))
        feasible.append(tuple((item[0], item[1]) for item in combo))
    if not math.isfinite(optimum):
        raise AssertionError("synthetic generator must keep incumbent feasible")
    return optimum, feasible


def _solution_costs(
    solution: tuple[tuple[int, tuple[int | None, ...]], ...],
    *,
    scale_dev: npt.NDArray[np.float64],
    scale_audit: npt.NDArray[np.float64],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
) -> tuple[float, float, int, int]:
    dev = 0.0
    audit = 0.0
    code_count = 0
    scale_count = 0
    for group_index, (state_index, directions) in enumerate(solution):
        dev += float(scale_dev[group_index, state_index])
        audit += float(scale_audit[group_index, state_index])
        scale_count += int(state_index == 1)
        for coordinate_index, direction in enumerate(directions):
            if direction is None:
                continue
            code_count += 1
            dev += float(code_dev[group_index, state_index, coordinate_index, direction])
            audit += float(code_audit[group_index, state_index, coordinate_index, direction])
    return dev, audit, code_count, scale_count


def _validate_certificate_rebuild(
    certificate: Mapping[str, Any],
    *,
    scale_dev: npt.NDArray[np.float64],
    scale_audit: npt.NDArray[np.float64],
    code_dev: npt.NDArray[np.float64],
    code_audit: npt.NDArray[np.float64],
    legal: npt.NDArray[np.bool_],
) -> Any:
    kwargs: dict[str, Any] = {
        "scale_dev_costs": scale_dev,
        "scale_audit_costs": scale_audit,
        "code_dev_costs": code_dev,
        "code_audit_costs": code_audit,
        "legal_mask": legal,
    }
    return validate_raw_fold_safe_screening_certificate(certificate, **kwargs)


def _check_case(seed: int, *, subgradient_steps: int) -> dict[str, Any]:
    (
        scale_dev,
        scale_audit,
        code_dev,
        code_audit,
        legal,
        code_budget,
        scale_budget,
        audit_threshold,
        incumbent_state,
        incumbent_action,
    ) = _random_exhaustive_problem(seed)
    incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
    cert = solve_raw_fold_safe_screening(
        scale_dev_costs=scale_dev,
        scale_audit_costs=scale_audit,
        code_dev_costs=code_dev,
        code_audit_costs=code_audit,
        legal_mask=legal,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
        incumbent_dev_cost=incumbent_dev,
        incumbent_audit_cost=incumbent_audit,
        incumbent_state_mask=incumbent_state,
        incumbent_action_mask=incumbent_action,
        subgradient_steps=subgradient_steps,
    )
    optimum, feasible = _bruteforce_feasible(
        scale_dev,
        scale_audit,
        code_dev,
        code_audit,
        legal,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_threshold=audit_threshold,
    )
    strict_state = unpack_bool_mask(cert.strict_state_survivor_mask)
    strict_action = unpack_bool_mask(cert.strict_action_survivor_mask)
    adapter_state = unpack_bool_mask(cert.adapter_state_keep_mask)
    adapter_action = unpack_bool_mask(cert.adapter_action_keep_mask)
    strict_improver_count = 0
    for solution in feasible:
        dev, audit, code_count, scale_count = _solution_costs(
            solution,
            scale_dev=scale_dev,
            scale_audit=scale_audit,
            code_dev=code_dev,
            code_audit=code_audit,
        )
        if (
            code_count > code_budget
            or scale_count > scale_budget
            or audit > audit_threshold
            or dev >= incumbent_dev - cert.improvement_epsilon
        ):
            continue
        strict_improver_count += 1
        for group_index, (state_index, directions) in enumerate(solution):
            if not bool(strict_state[group_index, state_index]):
                raise AssertionError(f"seed {seed} strict improver state support was screened")
            for coordinate_index, direction in enumerate(directions):
                if direction is not None and not bool(strict_action[group_index, state_index, coordinate_index, direction]):
                    raise AssertionError(f"seed {seed} strict improver action support was screened")

    if cert.best_dual.certified_lower_bound > optimum + 1e-9:
        raise AssertionError(f"seed {seed} dual lower bound exceeds optimum")
    if cert.decision == "certified_skip" and optimum < incumbent_dev - cert.improvement_epsilon - 1e-9:
        raise AssertionError(f"seed {seed} certified skip hides a strict improvement")
    if not bool(np.all(adapter_state[incumbent_state])):
        raise AssertionError(f"seed {seed} adapter state mask dropped incumbent support")
    if not bool(np.all(adapter_action[incumbent_action])):
        raise AssertionError(f"seed {seed} adapter action mask dropped incumbent support")
    _validate_certificate_rebuild(
        dataclasses.asdict(cert),
        scale_dev=scale_dev,
        scale_audit=scale_audit,
        code_dev=code_dev,
        code_audit=code_audit,
        legal=legal,
    )
    return {
        "seed": seed,
        "decision": cert.decision,
        "problem_shape": {
            "groups": int(code_dev.shape[0]),
            "coordinates": int(code_dev.shape[2]),
            "directions": int(code_dev.shape[3]),
        },
        "optimum": optimum,
        "incumbent_dev_cost": incumbent_dev,
        "certified_lower_bound": cert.best_dual.certified_lower_bound,
        "strict_improver_count": strict_improver_count,
        "strict_state_true_count": cert.strict_state_survivor_mask.true_count,
        "strict_action_true_count": cert.strict_action_survivor_mask.true_count,
        "certificate_hash": cert.certificate_hash,
    }


def run_exhaustive_suite(*, case_count: int, subgradient_steps: int) -> dict[str, Any]:
    if case_count < 200:
        raise ValueError("case_count must be at least 200 for Gate-A")
    started = time.perf_counter()
    cases = [_check_case(seed, subgradient_steps=subgradient_steps) for seed in range(case_count)]
    certified_skips = sum(1 for case in cases if case["decision"] == "certified_skip")
    strict_improver_cases = sum(1 for case in cases if int(case["strict_improver_count"]) > 0)
    return {
        "status": "pass",
        "case_count": case_count,
        "subgradient_steps": subgradient_steps,
        "certified_skip_count": certified_skips,
        "survivor_count": case_count - certified_skips,
        "strict_improver_case_count": strict_improver_cases,
        "wall_seconds": time.perf_counter() - started,
        "case_hash": _sha256_json(cases),
    }


def _benchmark_problem(
    *,
    group_count: int,
    coordinate_count: int,
    direction_count: int,
    seed: int,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]:
    rng = np.random.default_rng(seed)
    scale_dev = rng.normal(loc=0.0, scale=0.25, size=(group_count, 2)).astype(np.float64)
    scale_audit = rng.normal(loc=0.0, scale=0.10, size=(group_count, 2)).astype(np.float64)
    code_dev = rng.normal(loc=0.03, scale=0.20, size=(group_count, 2, coordinate_count, direction_count)).astype(
        np.float64
    )
    code_audit = rng.normal(loc=0.0, scale=0.05, size=code_dev.shape).astype(np.float64)
    legal = rng.random(size=code_dev.shape) > 0.20
    return scale_dev, scale_audit, code_dev, code_audit, np.ascontiguousarray(legal, dtype=np.bool_)


def run_linear_scaling_benchmark(
    *,
    group_counts: Sequence[int],
    coordinate_count: int,
    direction_count: int,
    subgradient_steps: int,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for index, group_count in enumerate(group_counts):
        scale_dev, scale_audit, code_dev, code_audit, legal = _benchmark_problem(
            group_count=group_count,
            coordinate_count=coordinate_count,
            direction_count=direction_count,
            seed=10_000 + group_count + index,
        )
        incumbent_dev, incumbent_audit = _incumbent(scale_dev, scale_audit)
        input_tensor_bytes = int(
            scale_dev.nbytes + scale_audit.nbytes + code_dev.nbytes + code_audit.nbytes + legal.nbytes
        )
        before_rss = _rss_bytes()
        started = time.perf_counter()
        cert = solve_raw_fold_safe_screening(
            scale_dev_costs=scale_dev,
            scale_audit_costs=scale_audit,
            code_dev_costs=code_dev,
            code_audit_costs=code_audit,
            legal_mask=legal,
            code_budget=max(1, group_count * coordinate_count // 8),
            scale_budget=max(1, group_count // 4),
            audit_threshold=incumbent_audit + float(group_count) * 0.5,
            incumbent_dev_cost=incumbent_dev,
            incumbent_audit_cost=incumbent_audit,
            subgradient_steps=subgradient_steps,
        )
        solve_wall = time.perf_counter() - started
        after_rss = _rss_bytes()
        validate_started = time.perf_counter()
        rebuilt = validate_raw_fold_safe_screening_certificate(
            dataclasses.asdict(cert),
            scale_dev_costs=scale_dev,
            scale_audit_costs=scale_audit,
            code_dev_costs=code_dev,
            code_audit_costs=code_audit,
            legal_mask=legal,
        )
        validate_wall = time.perf_counter() - validate_started
        legal_actions = max(1, int(np.count_nonzero(legal)))
        state_count = max(1, int(scale_dev.size))
        records.append(
            {
                "group_count": group_count,
                "coordinate_count": coordinate_count,
                "direction_count": direction_count,
                "input_tensor_bytes": input_tensor_bytes,
                "wall_seconds": solve_wall,
                "rss_before_bytes": before_rss,
                "rss_after_ru_maxrss_bytes": after_rss,
                "rss_delta_ru_maxrss_bytes": max(0, after_rss - before_rss),
                "dual_evaluation_count": cert.dual_evaluation_count,
                "forced_state_count": int(scale_dev.size),
                "dense_action_cell_count": cert.dense_action_cell_count,
                "legal_forced_action_count": cert.legal_forced_action_count,
                "dual_cell_visits": cert.dual_cell_visits,
                "forced_cell_visits": cert.forced_cell_visits,
                "global_full_scan_count": cert.global_full_scan_count,
                "strict_state_screening_rate": cert.strict_screened_state_count / state_count,
                "strict_action_screening_rate": cert.strict_screened_action_count / legal_actions,
                "certificate_mask_payload_bytes": cert.mask_payload_bytes,
                "certificate_hash_input_bytes_streamed": cert.hash_input_bytes_streamed,
                "certificate_input_copy_bytes": cert.input_copy_bytes,
                "validator_rebuild": {
                    "status": "pass",
                    "wall_seconds": validate_wall,
                    "certificate_hash": rebuilt.certificate_hash,
                },
            }
        )
    return {
        "status": "pass",
        "benchmark_note": "synthetic CPU scaling only; not a Qwen, SOTA, or ICLR-quality claim",
        "group_counts": list(group_counts),
        "records": records,
    }


def _parse_group_counts(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    counts = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if any(count <= 0 for count in counts):
        raise ValueError("benchmark group counts must be positive")
    return counts


def _receipt_hash_payload(receipt: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(receipt)
    payload.pop("selfhash", None)
    return payload


def add_receipt_selfhash(receipt: Mapping[str, Any]) -> dict[str, Any]:
    signed = dict(receipt)
    signed["selfhash"] = _sha256_json(_receipt_hash_payload(signed))
    return signed


def validate_receipt_selfhash(receipt: Mapping[str, Any]) -> None:
    observed = str(receipt.get("selfhash", ""))
    expected = _sha256_json(_receipt_hash_payload(receipt))
    if observed != expected:
        raise ValueError("receipt selfhash mismatch")


def run_gate_a(
    *,
    output_dir: Path | None = None,
    exhaustive_cases: int = DEFAULT_EXHAUSTIVE_CASES,
    exhaustive_steps: int = DEFAULT_SUBGRADIENT_STEPS,
    benchmark_group_counts: Sequence[int] = DEFAULT_BENCHMARK_GROUPS,
    benchmark_coordinates: int = DEFAULT_BENCHMARK_COORDINATES,
    benchmark_directions: int = DEFAULT_BENCHMARK_DIRECTIONS,
    benchmark_steps: int = DEFAULT_BENCHMARK_STEPS,
) -> dict[str, Any]:
    started = time.perf_counter()
    exhaustive = run_exhaustive_suite(case_count=exhaustive_cases, subgradient_steps=exhaustive_steps)
    benchmark = run_linear_scaling_benchmark(
        group_counts=benchmark_group_counts,
        coordinate_count=benchmark_coordinates,
        direction_count=benchmark_directions,
        subgradient_steps=benchmark_steps,
    )
    receipt = {
        "runner_version": RUNNER_VERSION,
        "core_version": CORE_VERSION,
        "source_sha256": source_hashes(),
        "config": {
            "exhaustive_cases": exhaustive_cases,
            "exhaustive_steps": exhaustive_steps,
            "benchmark_group_counts": list(benchmark_group_counts),
            "benchmark_coordinates": benchmark_coordinates,
            "benchmark_directions": benchmark_directions,
            "benchmark_steps": benchmark_steps,
            "device": "cpu",
        },
        "checks": {
            "exhaustive_safety_suite": exhaustive,
            "linear_scaling_synthetic_benchmark": benchmark,
        },
        "total_wall_seconds": time.perf_counter() - started,
        "status": "pass" if exhaustive["status"] == "pass" and benchmark["status"] == "pass" else "fail",
        "claim_scope": "CPU synthetic Gate-A theorem/software safety only; not Qwen accuracy, SOTA, or ICLR acceptance evidence",
    }
    signed = add_receipt_selfhash(receipt)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "result.json").write_text(_normal_json(signed) + "\n", encoding="utf-8")
    return signed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exhaustive-cases", type=int, default=DEFAULT_EXHAUSTIVE_CASES)
    parser.add_argument("--exhaustive-steps", type=int, default=DEFAULT_SUBGRADIENT_STEPS)
    parser.add_argument("--benchmark-groups", type=str, default=",".join(str(x) for x in DEFAULT_BENCHMARK_GROUPS))
    parser.add_argument("--benchmark-coordinates", type=int, default=DEFAULT_BENCHMARK_COORDINATES)
    parser.add_argument("--benchmark-directions", type=int, default=DEFAULT_BENCHMARK_DIRECTIONS)
    parser.add_argument("--benchmark-steps", type=int, default=DEFAULT_BENCHMARK_STEPS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    group_counts = _parse_group_counts(args.benchmark_groups)
    receipt = run_gate_a(
        output_dir=args.output_dir,
        exhaustive_cases=args.exhaustive_cases,
        exhaustive_steps=args.exhaustive_steps,
        benchmark_group_counts=group_counts,
        benchmark_coordinates=args.benchmark_coordinates,
        benchmark_directions=args.benchmark_directions,
        benchmark_steps=args.benchmark_steps,
    )
    return 0 if receipt["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
