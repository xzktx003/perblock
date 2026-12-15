from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import os
import random
import resource
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from research_propagation.pcqr_v16_joint_bicardinality import (  # type: ignore[import-untyped]
    CodeEvent,
    GroupProblem,
    JointCertificate,
    JointSelection,
    problem_hash,
    solve_joint_bicardinality,
)


RUNNER_VERSION = "pcqr_v16_joint_bicardinality_gate_a_runner_v1"
RECEIPT_HASH_FIELD = "self_hash"
ROOT = Path(__file__).resolve().parents[2]
CORE_PATH = ROOT / "code/research_propagation/pcqr_v16_joint_bicardinality.py"
RUNNER_PATH = ROOT / "code/research_propagation/run_pcqr_v16_joint_bicardinality_gate_a.py"
VALIDATOR_PATH = ROOT / "code/research_propagation/validate_pcqr_v16_joint_bicardinality_gate_a.py"
RESULTS_ROOT = ROOT / "code/research_propagation/results"


def normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(normal_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_payload_hash(receipt: Mapping[str, Any]) -> str:
    unsigned = dict(receipt)
    unsigned[RECEIPT_HASH_FIELD] = ""
    return sha256_json(unsigned)


def _event(event_id: str, cost: float, *, code_index: int, direction: Literal[-1, 1] = 1) -> CodeEvent:
    return CodeEvent(event_id=event_id, code_index=code_index, direction=direction, cost=cost)


def serialize_groups(groups: Sequence[GroupProblem]) -> list[dict[str, Any]]:
    return [
        {
            "group_id": group.group_id,
            "scale_activation_cost": group.scale_activation_cost,
            "off_events": [dataclasses.asdict(event) for event in group.off_events],
            "on_events": [dataclasses.asdict(event) for event in group.on_events],
        }
        for group in groups
    ]


def parse_groups(payload: Sequence[Mapping[str, Any]]) -> tuple[GroupProblem, ...]:
    groups: list[GroupProblem] = []
    for group in payload:
        groups.append(
            GroupProblem(
                group_id=str(group["group_id"]),
                scale_activation_cost=float(group["scale_activation_cost"]),
                off_events=tuple(
                    CodeEvent(
                        event_id=str(event["event_id"]),
                        code_index=int(event["code_index"]),
                        direction=cast(Literal[-1, 1], int(event["direction"])),
                        cost=float(event["cost"]),
                    )
                    for event in group["off_events"]
                ),
                on_events=tuple(
                    CodeEvent(
                        event_id=str(event["event_id"]),
                        code_index=int(event["code_index"]),
                        direction=cast(Literal[-1, 1], int(event["direction"])),
                        cost=float(event["cost"]),
                    )
                    for event in group["on_events"]
                ),
            )
        )
    return tuple(groups)


def _selection_hash(selection: JointSelection) -> str:
    payload = dataclasses.asdict(dataclasses.replace(selection, selection_hash=""))
    return sha256_json(payload)


def _selection_from_options(options: Sequence[dict[str, Any]]) -> JointSelection:
    objective = math.fsum(float(option["cost"]) for option in options)
    code_count = sum(int(option["code_count"]) for option in options)
    scale_group_ids = tuple(str(option["group_id"]) for option in options if int(option["scale_state"]) == 1)
    event_ids = tuple(str(event_id) for option in options for event_id in option["event_ids"])
    code_indices = tuple(int(index) for option in options for index in option["code_indices"])
    code_directions = tuple(int(direction) for option in options for direction in option["code_directions"])
    option_ids = tuple(str(option["option_id"]) for option in options)
    unsigned = JointSelection(
        objective=float(objective),
        code_count=int(code_count),
        scale_count=len(scale_group_ids),
        scale_group_ids=scale_group_ids,
        event_ids=event_ids,
        code_indices=code_indices,
        code_directions=code_directions,
        option_ids=option_ids,
        selection_hash="",
    )
    return dataclasses.replace(unsigned, selection_hash=_selection_hash(unsigned))


def independent_options_for_group(group: GroupProblem, *, max_code_count: int) -> tuple[dict[str, Any], ...]:
    """Build prefix options without calling V16 private prefix helpers."""

    options: list[dict[str, Any]] = []
    for scale_state, events, activation in (
        (0, group.off_events, 0.0),
        (1, group.on_events, group.scale_activation_cost),
    ):
        ordered = sorted(events, key=lambda event: (event.cost, event.event_id, event.code_index, event.direction))
        total = float(activation)
        event_ids: list[str] = []
        code_indices: list[int] = []
        code_directions: list[int] = []
        options.append(
            {
                "group_id": group.group_id,
                "scale_state": scale_state,
                "code_count": 0,
                "scale_count": int(scale_state == 1),
                "cost": total,
                "event_ids": (),
                "code_indices": (),
                "code_directions": (),
                "option_id": f"{group.group_id}:s{scale_state}:b0",
            }
        )
        for count, event in enumerate(ordered[:max_code_count], start=1):
            total += event.cost
            event_ids.append(event.event_id)
            code_indices.append(event.code_index)
            code_directions.append(event.direction)
            options.append(
                {
                    "group_id": group.group_id,
                    "scale_state": scale_state,
                    "code_count": count,
                    "scale_count": int(scale_state == 1),
                    "cost": float(total),
                    "event_ids": tuple(event_ids),
                    "code_indices": tuple(code_indices),
                    "code_directions": tuple(code_directions),
                    "option_id": f"{group.group_id}:s{scale_state}:b{count}",
                }
            )
    return tuple(sorted(options, key=lambda option: (option["cost"], option["scale_state"], option["code_count"], option["event_ids"], option["option_id"])))


def independent_bruteforce_oracle(
    groups: Sequence[GroupProblem], *, code_budget: int, scale_budget: int
) -> JointSelection:
    """Exhaustive oracle for small fixtures; intentionally does not call core DP helpers."""

    option_lists = [independent_options_for_group(group, max_code_count=code_budget) for group in groups]
    feasible: list[JointSelection] = []
    for combo in itertools.product(*option_lists):
        if sum(int(option["code_count"]) for option in combo) > code_budget:
            continue
        if sum(int(option["scale_count"]) for option in combo) > scale_budget:
            continue
        feasible.append(_selection_from_options(combo))
    if not feasible:
        raise RuntimeError("independent oracle found no feasible solution")
    return min(
        feasible,
        key=lambda selection: (
            selection.objective,
            selection.code_count,
            selection.scale_count,
            selection.scale_group_ids,
            selection.event_ids,
        ),
    )


def build_gate_a_fixtures() -> tuple[dict[str, Any], ...]:
    rng = random.Random(16016)
    fixtures: list[dict[str, Any]] = [
        {
            "name": "synergy_trap_joint_scale_code",
            "oracle": "exhaustive",
            "screen_tol": 1e-9,
            "code_budget": 1,
            "scale_budget": 1,
            "groups": (
                GroupProblem(
                    group_id="g0",
                    scale_activation_cost=2.0,
                    off_events=(_event("g0/off/a", 1.0, code_index=0),),
                    on_events=(_event("g0/on/a", -5.0, code_index=0),),
                ),
            ),
        },
        {
            "name": "safe_screen_decoys",
            "oracle": "exhaustive",
            "screen_tol": 1e-9,
            "code_budget": 1,
            "scale_budget": 1,
            "groups": (
                GroupProblem("good", 0.0, (_event("good/off/win", -4.0, code_index=1, direction=-1),), ()),
                GroupProblem("decoy", 50.0, (_event("decoy/off/bad", 60.0, code_index=2),), (_event("decoy/on/worse", 70.0, code_index=2),)),
            ),
        },
        {
            "name": "zero_screen_tol_regression",
            "oracle": "exhaustive",
            "screen_tol": 0.0,
            "code_budget": 1,
            "scale_budget": 0,
            "groups": (
                GroupProblem(
                    "g0",
                    0.0,
                    (_event("z_better", -4e-16, code_index=3), _event("a_worse", 0.0, code_index=4)),
                    (),
                ),
            ),
        },
        {
            "name": "tiny_screen_tol_regression",
            "oracle": "exhaustive",
            "screen_tol": 1e-18,
            "code_budget": 1,
            "scale_budget": 0,
            "groups": (
                GroupProblem(
                    "g0",
                    0.0,
                    (_event("z_better", -4e-16, code_index=5), _event("a_worse", 0.0, code_index=6)),
                    (),
                ),
            ),
        },
        {
            "name": "physical_code_metadata",
            "oracle": "exhaustive",
            "screen_tol": 1e-9,
            "code_budget": 1,
            "scale_budget": 0,
            "groups": (
                GroupProblem("g0", 0.0, (_event("move", -2.0, code_index=17, direction=-1),), ()),
            ),
        },
    ]
    for seed in range(6):
        groups: list[GroupProblem] = []
        base = 1000 + seed * 100
        for group_index in range(4):
            off_count = rng.randint(0, 3)
            on_count = rng.randint(0, 3)
            groups.append(
                GroupProblem(
                    group_id=f"r{seed}_g{group_index}",
                    scale_activation_cost=float(rng.randint(-2, 3)),
                    off_events=tuple(
                        _event(
                            f"r{seed}/g{group_index}/off/{i}",
                            float(rng.randint(-4, 5)),
                            code_index=base + group_index * 10 + i,
                            direction=-1 if (i + group_index) % 2 else 1,
                        )
                        for i in range(off_count)
                    ),
                    on_events=tuple(
                        _event(
                            f"r{seed}/g{group_index}/on/{i}",
                            float(rng.randint(-4, 5)),
                            code_index=base + group_index * 10 + i,
                            direction=1 if (i + seed) % 2 else -1,
                        )
                        for i in range(on_count)
                    ),
                )
            )
        fixtures.append(
            {
                "name": f"deterministic_random_small_{seed}",
                "oracle": "exhaustive",
                "screen_tol": 1e-9,
                "code_budget": rng.randint(0, 4),
                "scale_budget": rng.randint(0, 3),
                "groups": tuple(groups),
            }
        )
    smoke_groups: list[GroupProblem] = []
    for group_index in range(100):
        off_events = tuple(
            _event(
                f"smoke/g{group_index}/off/{event_index}",
                float((event_index % 17) - 12) / 10.0,
                code_index=100000 + group_index * 128 + event_index,
                direction=-1 if event_index % 2 else 1,
            )
            for event_index in range(128)
        )
        on_events = tuple(
            _event(
                f"smoke/g{group_index}/on/{event_index}",
                float((event_index % 19) - 13) / 10.0,
                code_index=100000 + group_index * 128 + event_index,
                direction=1 if event_index % 2 else -1,
            )
            for event_index in range(128)
        )
        smoke_groups.append(GroupProblem(f"smoke_g{group_index}", 0.25, off_events, on_events))
    fixtures.append(
        {
            "name": "bounded_100_group_x128_event_runtime_rss_smoke",
            "oracle": "resource_smoke",
            "screen_tol": 1e-9,
            "code_budget": 2,
            "scale_budget": 8,
            "groups": tuple(smoke_groups),
        }
    )
    return tuple(fixtures)


def fixture_identity(fixture: Mapping[str, Any]) -> dict[str, Any]:
    groups = cast(Sequence[GroupProblem], fixture["groups"])
    return {
        "name": fixture["name"],
        "oracle": fixture["oracle"],
        "screen_tol": fixture["screen_tol"],
        "code_budget": fixture["code_budget"],
        "scale_budget": fixture["scale_budget"],
        "groups": serialize_groups(groups),
    }


def canonical_fixture_catalog_hash(fixtures: Sequence[Mapping[str, Any]] | None = None) -> str:
    selected = fixtures if fixtures is not None else build_gate_a_fixtures()
    return sha256_json([fixture_identity(fixture) for fixture in selected])


def _compare_selection(observed: JointSelection, expected: JointSelection) -> dict[str, Any]:
    return {
        "matches_independent_oracle": observed == expected,
        "expected": dataclasses.asdict(expected),
        "observed": dataclasses.asdict(observed),
    }


def run_fixture(fixture: Mapping[str, Any]) -> dict[str, Any]:
    groups = cast(Sequence[GroupProblem], fixture["groups"])
    code_budget = int(fixture["code_budget"])
    scale_budget = int(fixture["scale_budget"])
    screen_tol = float(fixture["screen_tol"])
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    cert = solve_joint_bicardinality(groups, code_budget=code_budget, scale_budget=scale_budget, screen_tol=screen_tol)
    elapsed = time.perf_counter() - started
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result: dict[str, Any] = {
        **fixture_identity(fixture),
        "fixture_hash": sha256_json(fixture_identity(fixture)),
        "problem_hash": problem_hash(groups, code_budget=code_budget, scale_budget=scale_budget),
        "certificate": dataclasses.asdict(cert),
        "checks": {
            "certificate_hash_present": bool(cert.certificate_hash),
            "source_level_solver_correctness_only": True,
            "does_not_claim_iclr_or_gpu_or_quality_pass": True,
        },
        "runtime": {
            "wall_seconds": elapsed,
            "ru_maxrss_before_kb": rss_before,
            "ru_maxrss_after_kb": rss_after,
            "ru_maxrss_delta_kb": max(0, rss_after - rss_before),
        },
    }
    if fixture["oracle"] == "exhaustive":
        expected = independent_bruteforce_oracle(groups, code_budget=code_budget, scale_budget=scale_budget)
        result["checks"].update(_compare_selection(cert.dp_optimum, expected))
    else:
        result["checks"].update(
            {
                "matches_independent_oracle": None,
                "resource_smoke_completed": True,
                "group_count": len(groups),
                "events_per_group_state": 128,
            }
        )
    return result


def build_receipt() -> dict[str, Any]:
    fixtures = build_gate_a_fixtures()
    fixture_results = [run_fixture(fixture) for fixture in fixtures]
    receipt: dict[str, Any] = {
        "runner": RUNNER_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "claim_boundary": (
            "CPU Gate A algebra/receipt only: verifies V16 discrete solver consistency, safe-screen fixtures, "
            "metadata binding, and bounded runtime/RSS smoke; does not claim ICLR novelty, GPU behavior, model quality, "
            "or SOTA quantization quality."
        ),
        "source_hashes": {
            "core": sha256_file(CORE_PATH),
            "runner": sha256_file(RUNNER_PATH),
            "validator": sha256_file(VALIDATOR_PATH),
        },
        "environment": {
            "python": sys.version,
            "platform": sys.platform,
            "pid": os.getpid(),
        },
        "fixture_catalog_hash": canonical_fixture_catalog_hash(fixtures),
        "fixtures": fixture_results,
        "summary": {
            "fixture_count": len(fixture_results),
            "exhaustive_oracle_count": sum(result["oracle"] == "exhaustive" for result in fixture_results),
            "resource_smoke_count": sum(result["oracle"] == "resource_smoke" for result in fixture_results),
            "all_exhaustive_oracles_matched": all(
                result["checks"]["matches_independent_oracle"] is not False for result in fixture_results
            ),
            "solver_correctness_not_innovation_or_quality_evidence": True,
        },
        RECEIPT_HASH_FIELD: "",
    }
    receipt[RECEIPT_HASH_FIELD] = receipt_payload_hash(receipt)
    return receipt


def write_receipt(output_dir: Path = RESULTS_ROOT) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    result_dir = output_dir / f"pcqr_v16_joint_bicardinality_gate_a_{timestamp}"
    result_dir.mkdir(parents=True, exist_ok=False)
    result_path = result_dir / "result.json"
    result_path.write_text(json.dumps(build_receipt(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return result_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CPU-only V16 joint-bicardinality Gate A fixtures.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT)
    args = parser.parse_args(argv)
    result_path = write_receipt(args.output_dir)
    print(result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
