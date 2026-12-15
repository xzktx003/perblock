#!/usr/bin/env python3
"""Independent validator for V17 fold-audited Gate A/A2 receipts.

This validator intentionally does not import the Gate A runner.  It duplicates
the canonical fixtures and replay logic so re-signed receipts cannot shift the
problem, costs, fold identities, source bindings, or selected supports.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
)
from research_propagation.pcqr_v11_module_router import RoutingLimits, route_bicardinality_supports  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldGroup,
    FoldSelection,
    PhysicalEvent,
    build_local_prefixes,
    selection_from_options,
    solve_fold_certified_projection,
    validate_fold_certificate,
)
from research_propagation.pcqr_v17_v11_fold_adapter import (  # type: ignore[import-untyped]
    solve_v11_with_v17_twofold_projection,
    validate_v17_v11_fold_adapter_certificate,
)


RUNNER_VERSION = "pcqr_v17_fold_audited_gate_a_receipt_v1"
CLAIM_BOUNDARY = (
    "Exact only over the frozen development-prefix local menu; deterministic "
    "audit-fold constraint only; not statistical/generalization/model-quality/"
    "ICLR evidence."
)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _source_hash(relative_path: str) -> str:
    path = pathlib.Path(__file__).resolve().parents[2] / relative_path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {
        "v17_core": _source_hash("code/research_propagation/pcqr_v17_fold_certified_projection.py"),
        "v17_v11_adapter": _source_hash("code/research_propagation/pcqr_v17_v11_fold_adapter.py"),
        "gate_a_runner": _source_hash("code/research_propagation/run_pcqr_v17_fold_audited_gate_a.py"),
        "gate_a_validator": _source_hash("code/research_propagation/validate_pcqr_v17_fold_audited_gate_a.py"),
    }


def receipt_hash(receipt: dict[str, Any]) -> str:
    payload = dict(receipt)
    payload.pop("receipt_hash", None)
    return canonical_hash(payload)


def _e(event_id: str, dev: float, audit: float, code_index: int, direction: int = 1) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "code_index": code_index,
        "direction": direction,
        "dev_cost": float(dev),
        "audit_cost": float(audit),
    }


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _base_adapter_spec(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "adapter",
        "module_name": "m",
        "codes": [[3, 3, 3, 3]],
        "scales": [[1.0, 1.0]],
        "scale_dtype": "float32",
        "group_size": 2,
        "dev_d": [[[1.0, 1.0], [1.0, 1.0]]],
        "dev_c": [[[0.0, 0.0], [0.0, 0.0]]],
        "dev_a": [[1.0, 1.0]],
        "audit_d": None,
        "audit_c": None,
        "audit_a": None,
        "dev_direction": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "audit_direction": None,
        "limits": {
            "max_code_flips": 1,
            "max_flip_fraction": 1.0,
            "max_scale_groups": 1,
            "max_scale_fraction": 1.0,
            "max_abs_log_scale_step": 1.0,
            "scale_alpha": 1.0,
        },
        "dev_statistics_contract": "dev_fold_v1",
        "audit_statistics_contract": "audit_fold_v1",
        "dev_statistics_hash": _sha("dev"),
        "audit_statistics_hash": _sha("audit"),
        "dev_fold_ids": ["construction_row_0", "construction_row_1"],
        "audit_fold_ids": ["construction_row_2"],
        "audit_epsilon": 0.0,
        "max_frontier_states": 1_000_000,
        "expect_error": None,
    }


def canonical_core_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "core_audit_harmful_reject",
            "kind": "core",
            "code_budget": 1,
            "scale_budget": 1,
            "audit_epsilon": 0.0,
            "max_frontier_states": 1_000_000,
            "groups": [
                {
                    "group_id": "g0",
                    "scale_dev_cost": 2.0,
                    "scale_audit_cost": 0.0,
                    "off_events": [],
                    "on_events": [_e("g0/on/harmful", -5.0, 100.0, 0)],
                }
            ],
        },
        {
            "name": "core_robust_synergy_accept",
            "kind": "core",
            "code_budget": 1,
            "scale_budget": 1,
            "audit_epsilon": 0.0,
            "max_frontier_states": 1_000_000,
            "groups": [
                {
                    "group_id": "g0",
                    "scale_dev_cost": 2.0,
                    "scale_audit_cost": 0.0,
                    "off_events": [],
                    "on_events": [_e("g0/on/win", -5.0, 0.0, 0)],
                }
            ],
        },
        {
            "name": "core_negative_later_audit",
            "kind": "core",
            "code_budget": 2,
            "scale_budget": 1,
            "audit_epsilon": 0.0,
            "max_frontier_states": 1_000_000,
            "groups": [
                {
                    "group_id": "g0",
                    "scale_dev_cost": 2.0,
                    "scale_audit_cost": 0.0,
                    "off_events": [],
                    "on_events": [_e("early_synergy", -5.0, 10.0, 0)],
                },
                {
                    "group_id": "g1",
                    "scale_dev_cost": 0.0,
                    "scale_audit_cost": 0.0,
                    "off_events": [_e("late_audit_repair", 1.0, -20.0, 1)],
                    "on_events": [],
                },
            ],
        },
        {
            "name": "core_epsilon_edge",
            "kind": "core",
            "code_budget": 1,
            "scale_budget": 1,
            "audit_epsilon": 0.25,
            "max_frontier_states": 1_000_000,
            "groups": [
                {
                    "group_id": "g0",
                    "scale_dev_cost": 2.0,
                    "scale_audit_cost": 0.0,
                    "off_events": [],
                    "on_events": [_e("boundary", -5.0, 0.25, 0)],
                }
            ],
        },
        {
            "name": "core_frontier_cap_fallback",
            "kind": "core",
            "code_budget": 1,
            "scale_budget": 0,
            "audit_epsilon": 0.0,
            "max_frontier_states": 1,
            "groups": [
                {
                    "group_id": "g0",
                    "scale_dev_cost": 0.0,
                    "scale_audit_cost": 0.0,
                    "off_events": [_e("candidate", -1.0, 1.0, 0)],
                    "on_events": [],
                }
            ],
        },
    ]


def canonical_adapter_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    robust = _base_adapter_spec("adapter_robust_synergy_accept")
    robust["dev_c"] = [[[0.0, 0.0], [-0.9, 0.0]]]
    robust["dev_direction"] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.2]
    specs.append(robust)

    harmful = dict(robust)
    harmful.update(
        {
            "name": "adapter_audit_harmful_reject",
            "audit_c": [[[0.0, 0.0], [4.0, 0.0]]],
            "audit_a": [[1.0, 20.0]],
            "audit_direction": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    specs.append(harmful)

    negative = _base_adapter_spec("adapter_negative_later_audit")
    negative.update(
        {
            "dev_c": [[[-0.8, 0.0], [0.0, 0.0]]],
            "audit_c": [[[1.0, 0.0], [-1.0, 0.0]]],
            "audit_a": [[40.0, 40.0]],
            "dev_direction": [1.0, 0.0, 1.0, 0.0, 0.2, 0.0],
            "audit_direction": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "limits": {**negative["limits"], "max_code_flips": 2, "max_scale_groups": 1},
        }
    )
    specs.append(negative)

    ties = _base_adapter_spec("adapter_ties_above_nine")
    ties.update(
        {
            "codes": [[3 for _ in range(12)]],
            "group_size": 1,
            "scales": [[1.0 for _ in range(12)]],
            "dev_d": [[[1.0] for _ in range(12)]],
            "dev_c": [[[0.0] for _ in range(12)]],
            "dev_a": [[1.0 for _ in range(12)]],
            "dev_direction": [*([1.2] * 12), *([0.0] * 12)],
            "limits": {**ties["limits"], "max_code_flips": 3, "max_scale_groups": 0},
            "audit_epsilon": 10.0,
        }
    )
    specs.append(ties)

    boundaries = dict(ties)
    boundaries.update(
        {
            "name": "adapter_w3_boundaries",
            "codes": [[0, *([3] * 10), 7]],
            "dev_direction": [-2.0, *([0.0] * 10), 2.0, *([0.0] * 12)],
            "limits": {**ties["limits"], "max_code_flips": 12, "max_scale_groups": 0},
        }
    )
    specs.append(boundaries)

    signed = _base_adapter_spec("adapter_signed_fp16")
    signed.update(
        {
            "scales": [[-1.0, 2.0]],
            "scale_dtype": "float16",
            "dev_direction": [0.0, 0.0, 0.0, 0.0, 0.3, -0.25],
            "limits": {**signed["limits"], "max_code_flips": 0, "max_scale_groups": 2, "max_abs_log_scale_step": 0.25},
            "audit_epsilon": 10.0,
        }
    )
    specs.append(signed)

    disjoint = _base_adapter_spec("adapter_disjoint_fold_identity_rejection")
    disjoint.update({"audit_fold_ids": ["construction_row_1"], "expect_error": "identities must be disjoint"})
    specs.append(disjoint)

    rng = random.Random(17032)
    for case_index in range(32):
        groups = 2
        group_size = 2
        code_count = groups * group_size
        dev_d = [[[float(1.0 + rng.random()) for _ in range(group_size)] for _ in range(groups)]]
        audit_d = [[[float(1.0 + rng.random()) for _ in range(group_size)] for _ in range(groups)]]
        dev_c: list[list[list[float]]] = []
        audit_c: list[list[list[float]]] = []
        dev_a: list[list[float]] = [[]]
        audit_a: list[list[float]] = [[]]
        for metric_d, c_sink, a_sink in ((dev_d, dev_c, dev_a[0]), (audit_d, audit_c, audit_a[0])):
            row = []
            for g in range(groups):
                cs = [float(rng.uniform(-0.15, 0.15)) for _ in range(group_size)]
                row.append(cs)
                a_sink.append(float(sum((c * c) / metric_d[0][g][j] for j, c in enumerate(cs)) + 1.0 + rng.random()))
            c_sink.append(row)
        spec = _base_adapter_spec(f"adapter_random_spd_twofold_{case_index:02d}")
        spec.update(
            {
                "dev_d": dev_d,
                "dev_c": dev_c,
                "dev_a": dev_a,
                "audit_d": audit_d,
                "audit_c": audit_c,
                "audit_a": audit_a,
                "dev_direction": [float(rng.uniform(-1.5, 1.5)) for _ in range(code_count + groups)],
                "audit_direction": [float(rng.uniform(-1.5, 1.5)) for _ in range(code_count + groups)],
                "limits": {
                    **spec["limits"],
                    "max_code_flips": rng.randint(0, code_count),
                    "max_scale_groups": rng.randint(0, groups),
                    "max_abs_log_scale_step": 0.5,
                },
                "audit_epsilon": float(rng.choice([0.0, 0.1, 1.0])),
            }
        )
        specs.append(spec)
    return specs


def canonical_case_specs() -> list[dict[str, Any]]:
    return [*canonical_core_specs(), *canonical_adapter_specs()]


def _core_groups(spec: dict[str, Any]) -> tuple[FoldGroup, ...]:
    return tuple(
        FoldGroup(
            group_id=group["group_id"],
            scale_dev_cost=float(group["scale_dev_cost"]),
            scale_audit_cost=float(group["scale_audit_cost"]),
            off_events=tuple(PhysicalEvent(**event) for event in group["off_events"]),
            on_events=tuple(PhysicalEvent(**event) for event in group["on_events"]),
        )
        for group in spec["groups"]
    )


def _bruteforce_core(groups: tuple[FoldGroup, ...], code_budget: int, scale_budget: int, threshold: float) -> FoldSelection:
    candidates = []
    for combo in itertools.product(*(build_local_prefixes(group, max_code_count=code_budget) for group in groups)):
        selected = selection_from_options(combo)
        if selected.code_count <= code_budget and selected.scale_count <= scale_budget and selected.audit_cost <= threshold:
            candidates.append(selected)
    if not candidates:
        raise AssertionError("core brute force found no feasible selection")
    return min(
        candidates,
        key=lambda selection: (
            selection.dev_cost,
            selection.audit_cost,
            selection.code_count,
            selection.scale_count,
            selection.scale_group_ids,
            selection.event_ids,
        ),
    )


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {name}")


def _mgda(direction: torch.Tensor) -> MGDAResult:
    return MGDAResult(
        accepted=True,
        reason="gate_a_common_descent_fixture",
        lambd=0.5,
        direction=direction.float(),
        combined_gradient=-direction.float(),
        g_r_dot_d=-1.0,
        g_t_dot_d=-1.0,
        denominator=1.0,
        kkt_stationarity=0.0,
        kkt_checked=True,
        common_descent=True,
    )


def _adapter_inputs(spec: dict[str, Any]) -> dict[str, Any]:
    codes = torch.tensor(spec["codes"], dtype=torch.int64)
    scales = torch.tensor(spec["scales"], dtype=_dtype(spec["scale_dtype"]))
    anchor = AnchorW3(
        codes=codes,
        scales=scales,
        qzeros=torch.full_like(scales, 3, dtype=torch.int64),
        group_size=int(spec["group_size"]),
        deployment_dtype=torch.float16 if scales.dtype is torch.float16 else torch.float32,
    )
    current = anchor.materialize_anchor()
    state = SliceState(anchor, current, _clone(current))
    dev_metric = ArrowheadPullbackMetric(
        d=torch.tensor(spec["dev_d"], dtype=torch.float32),
        c=torch.tensor(spec["dev_c"], dtype=torch.float32),
        a=torch.tensor(spec["dev_a"], dtype=torch.float32),
        group_size=int(spec["group_size"]),
    )
    audit_metric = ArrowheadPullbackMetric(
        d=torch.tensor(spec["audit_d"] if spec["audit_d"] is not None else spec["dev_d"], dtype=torch.float32),
        c=torch.tensor(spec["audit_c"] if spec["audit_c"] is not None else spec["dev_c"], dtype=torch.float32),
        a=torch.tensor(spec["audit_a"] if spec["audit_a"] is not None else spec["dev_a"], dtype=torch.float32),
        group_size=int(spec["group_size"]),
    )
    dev_direction = torch.tensor(spec["dev_direction"], dtype=torch.float32)
    audit_direction = torch.tensor(spec["audit_direction"] if spec["audit_direction"] is not None else spec["dev_direction"], dtype=torch.float32)
    return {
        "module_name": str(spec["module_name"]),
        "state": state,
        "dev_mgda": _mgda(dev_direction),
        "audit_mgda": _mgda(audit_direction),
        "dev_metric": dev_metric,
        "audit_metric": audit_metric,
        "limits": RoutingLimits(**spec["limits"]),
        "dev_statistics_contract": str(spec["dev_statistics_contract"]),
        "audit_statistics_contract": str(spec["audit_statistics_contract"]),
        "dev_statistics_hash": str(spec["dev_statistics_hash"]),
        "audit_statistics_hash": str(spec["audit_statistics_hash"]),
        "dev_fold_ids": tuple(str(x) for x in spec["dev_fold_ids"]),
        "audit_fold_ids": tuple(str(x) for x in spec["audit_fold_ids"]),
        "audit_epsilon": float(spec["audit_epsilon"]),
        "max_frontier_states": int(spec["max_frontier_states"]),
    }


def _selection_summary(selection: Any) -> dict[str, Any]:
    return {
        "dev_cost": float(selection.dev_cost),
        "audit_cost": float(selection.audit_cost),
        "code_count": int(selection.code_count),
        "scale_count": int(selection.scale_count),
        "scale_group_ids": list(selection.scale_group_ids),
        "event_ids": list(selection.event_ids),
        "code_indices": list(selection.code_indices),
        "code_directions": list(selection.code_directions),
        "selection_hash": str(selection.selection_hash),
    }


def run_core_case(spec: dict[str, Any]) -> dict[str, Any]:
    groups = _core_groups(spec)
    start = time.perf_counter()
    cert = solve_fold_certified_projection(
        groups,
        code_budget=int(spec["code_budget"]),
        scale_budget=int(spec["scale_budget"]),
        audit_epsilon=float(spec["audit_epsilon"]),
        max_frontier_states=int(spec["max_frontier_states"]),
    )
    runtime_ms = (time.perf_counter() - start) * 1000.0
    validate_fold_certificate(dataclasses.asdict(cert), groups)
    brute = _bruteforce_core(groups, cert.code_budget, cert.scale_budget, cert.audit_threshold)
    expected = brute if brute.dev_cost < cert.incumbent.dev_cost - 1e-12 else cert.incumbent
    if cert.status == "frontier_cap_fallback":
        expected = cert.incumbent
    if cert.selected != expected:
        raise ValueError(f"{spec['name']} independent brute-force mismatch")
    return {
        "name": spec["name"],
        "kind": "core",
        "spec_hash": canonical_hash(spec),
        "runtime_ms": runtime_ms,
        "status": cert.status,
        "strict_improvement": bool(cert.selected.dev_cost < cert.incumbent.dev_cost - 1e-12),
        "fallback_reason": cert.fallback_reason,
        "frontier_counts": list(cert.frontier_counts),
        "frontier_count_max": max(cert.frontier_counts, default=0),
        "certificate_hash": cert.certificate_hash,
        "incumbent": _selection_summary(cert.incumbent),
        "selected": _selection_summary(cert.selected),
        "audit_threshold": float(cert.audit_threshold),
        "audit_gap_to_incumbent": float(cert.audit_gap_to_incumbent),
        "selected_audit_le_incumbent_plus_epsilon": bool(cert.selected.audit_cost <= cert.incumbent.audit_cost + cert.audit_epsilon + 1e-12),
        "bruteforce_selected_hash": brute.selection_hash,
    }


def run_adapter_case(spec: dict[str, Any]) -> dict[str, Any]:
    inputs = _adapter_inputs(spec)
    start = time.perf_counter()
    try:
        result = solve_v11_with_v17_twofold_projection(**inputs)
    except ValueError as exc:
        if spec["expect_error"] is not None and str(spec["expect_error"]) in str(exc):
            return {
                "name": spec["name"],
                "kind": "adapter",
                "spec_hash": canonical_hash(spec),
                "runtime_ms": (time.perf_counter() - start) * 1000.0,
                "status": "expected_error",
                "error": str(exc),
                "strict_improvement": False,
                "fallback_reason": "input_rejected",
                "frontier_counts": [],
                "frontier_count_max": 0,
            }
        raise
    runtime_ms = (time.perf_counter() - start) * 1000.0
    if spec["expect_error"] is not None:
        raise ValueError(f"{spec['name']} was expected to fail")
    validate_v17_v11_fold_adapter_certificate(dataclasses.asdict(result.certificate), **inputs)
    v11 = route_bicardinality_supports(
        module_name=inputs["module_name"],
        state=inputs["state"],
        mgda=inputs["dev_mgda"],
        metric=inputs["dev_metric"],
        limits=inputs["limits"],
    )
    if not math.isclose(result.fold_certificate.incumbent.dev_cost, v11.surrogate_objective_delta, rel_tol=2e-6, abs_tol=2e-6):
        raise ValueError(f"{spec['name']} V17 incumbent does not reproduce frozen V11")
    selected_safe = result.fold_certificate.selected.audit_cost <= result.fold_certificate.incumbent.audit_cost + float(spec["audit_epsilon"]) + 1e-12
    if result.fold_certificate.status != "frontier_cap_fallback" and not selected_safe:
        raise ValueError(f"{spec['name']} selected audit exceeds incumbent+epsilon")
    return {
        "name": spec["name"],
        "kind": "adapter",
        "spec_hash": canonical_hash(spec),
        "runtime_ms": runtime_ms,
        "status": result.fold_certificate.status,
        "strict_improvement": bool(result.fold_certificate.selected.dev_cost < result.fold_certificate.incumbent.dev_cost - 1e-12),
        "fallback_reason": result.fold_certificate.fallback_reason,
        "frontier_counts": list(result.fold_certificate.frontier_counts),
        "frontier_count_max": max(result.fold_certificate.frontier_counts, default=0),
        "certificate_hash": result.certificate.certificate_hash,
        "fold_certificate_hash": result.fold_certificate.certificate_hash,
        "incumbent": _selection_summary(result.fold_certificate.incumbent),
        "selected": _selection_summary(result.fold_certificate.selected),
        "v11_dev_incumbent_delta": float(v11.surrogate_objective_delta),
        "dev_zero_objective": float(result.certificate.dev_zero_objective),
        "dev_trial_objective": float(result.certificate.dev_trial_objective),
        "dev_objective_delta": float(result.certificate.dev_objective_delta),
        "audit_zero_objective": float(result.certificate.audit_zero_objective),
        "audit_trial_objective": float(result.certificate.audit_trial_objective),
        "audit_objective_delta": float(result.certificate.audit_objective_delta),
        "audit_gap_to_incumbent": float(result.fold_certificate.audit_gap_to_incumbent),
        "selected_audit_le_incumbent_plus_epsilon": selected_safe,
        "selected_code_indices": list(result.certificate.selected_code_indices),
        "selected_code_directions": list(result.certificate.selected_code_directions),
        "selected_scale_group_indices": list(result.certificate.selected_scale_group_indices),
        "selected_scale_storage_dtype": result.certificate.selected_scale_storage_dtype,
    }


def _case_by_name(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for case in cases:
        name = str(case["name"])
        if name in out:
            raise ValueError(f"duplicate receipt case: {name}")
        out[name] = case
    return out


def _stable_case_observation(case: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in case.items() if key != "runtime_ms"}


def validate_receipt(path: str | pathlib.Path) -> dict[str, Any]:
    observed = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if observed.get("version") != RUNNER_VERSION:
        raise ValueError("receipt version mismatch")
    if observed.get("claim_boundary") != CLAIM_BOUNDARY:
        raise ValueError("claim boundary mismatch")
    if observed.get("receipt_hash") != receipt_hash(observed):
        raise ValueError("receipt hash mismatch")
    if observed.get("source_hashes") != source_hashes():
        raise ValueError("source hash mismatch")

    specs = canonical_case_specs()
    if observed.get("case_count") != len(specs):
        raise ValueError("case count mismatch")
    if observed.get("canonical_spec_manifest_hash") != canonical_hash(
        [{k: v for k, v in spec.items() if k != "name"} | {"name": spec["name"]} for spec in specs]
    ):
        raise ValueError("canonical spec manifest hash mismatch")

    observed_cases = _case_by_name(list(observed["cases"]))
    expected_names = {str(spec["name"]) for spec in specs}
    if set(observed_cases) != expected_names:
        raise ValueError("case name set mismatch")

    replayed_cases = []
    for spec in specs:
        expected = run_core_case(spec) if spec["kind"] == "core" else run_adapter_case(spec)
        replayed_cases.append(expected)
        seen = observed_cases[str(spec["name"])]
        if seen.get("spec_hash") != canonical_hash(spec):
            raise ValueError(f"{spec['name']} spec hash mismatch")
        if _stable_case_observation(seen) != _stable_case_observation(expected):
            raise ValueError(f"{spec['name']} replay mismatch")

    status_counts: dict[str, int] = {}
    for case in replayed_cases:
        status_counts[str(case["status"])] = status_counts.get(str(case["status"]), 0) + 1
    expected_summary = {
        "status_counts": status_counts,
        "strict_improvement_count": sum(1 for case in replayed_cases if case.get("strict_improvement")),
        "fallback_count": sum(1 for case in replayed_cases if str(case["status"]).endswith("fallback")),
        "expected_error_count": sum(1 for case in replayed_cases if case["status"] == "expected_error"),
        "max_frontier_count": max((int(case.get("frontier_count_max", 0)) for case in replayed_cases), default=0),
    }
    observed_summary = dict(observed["summary"])
    observed_summary.pop("runtime_ms_total", None)
    if observed_summary != expected_summary:
        raise ValueError("summary replay mismatch")
    return observed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=pathlib.Path)
    args = parser.parse_args(argv)
    receipt = validate_receipt(args.receipt)
    print(json.dumps({"valid": True, "receipt_hash": receipt["receipt_hash"], "case_count": receipt["case_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
