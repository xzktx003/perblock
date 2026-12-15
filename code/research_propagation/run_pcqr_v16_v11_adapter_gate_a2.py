from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    arrowhead_quadratic_objective,
    bicardinality_clipped_target_step,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import (  # type: ignore[import-untyped]
    DIRECT_STATISTICS_CONTRACT,
    RoutingLimits,
    route_bicardinality_supports,
    route_certificate_hash,
)
from research_propagation.pcqr_v16_v11_adapter import (  # type: ignore[import-untyped]
    reconstruct_v16_v11_qparam_step,
    solve_v11_with_v16_joint_projection,
    validate_v16_v11_adapter_certificate,
)


RUNNER_VERSION = "pcqr_v16_v11_adapter_gate_a2_runner_v1"
RECEIPT_HASH_FIELD = "self_hash"
ROOT = Path(__file__).resolve().parents[2]
CORE_PATH = ROOT / "code/research_propagation/pcqr_v16_joint_bicardinality.py"
ADAPTER_PATH = ROOT / "code/research_propagation/pcqr_v16_v11_adapter.py"
RUNNER_PATH = ROOT / "code/research_propagation/run_pcqr_v16_v11_adapter_gate_a2.py"
VALIDATOR_PATH = ROOT / "code/research_propagation/validate_pcqr_v16_v11_adapter_gate_a2.py"
RESULTS_ROOT = ROOT / "code/research_propagation/results/pcqr_v16_v11_adapter_gate_a2"
_REL_TOL = 2e-6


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


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    qzeros: torch.Tensor | None = None,
) -> SliceState:
    anchor = AnchorW3(
        codes=codes.clone(),
        scales=scales.clone(),
        qzeros=torch.full_like(scales, 3, dtype=torch.int64) if qzeros is None else qzeros.clone(),
        group_size=group_size,
        deployment_dtype=torch.float16 if scales.dtype is torch.float16 else torch.float32,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone(current))


def _limits(**updates: object) -> RoutingLimits:
    values: dict[str, object] = {
        "max_code_flips": 1,
        "max_flip_fraction": 1.0,
        "max_scale_groups": 1,
        "max_scale_fraction": 1.0,
        "max_abs_log_scale_step": 0.35,
        "scale_alpha": 1.0,
    }
    values.update(updates)
    return RoutingLimits(**values)  # type: ignore[arg-type]


def _mgda(direction: torch.Tensor) -> MGDAResult:
    return MGDAResult(
        accepted=True,
        reason="gate_a2_common_descent",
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


def _tensor_payload(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "values": tensor.detach().cpu().reshape(-1).tolist(),
        "sha256_float": tensor_sha256(tensor.detach().cpu().float()),
    }


def _metric_payload(metric: ArrowheadPullbackMetric) -> dict[str, Any]:
    return {
        "d": _tensor_payload(metric.d),
        "c": _tensor_payload(metric.c),
        "a": _tensor_payload(metric.a),
        "group_size": metric.group_size,
    }


def _state_payload(state: SliceState) -> dict[str, Any]:
    return {
        "codes": _tensor_payload(state.anchor_spec.codes),
        "scales": _tensor_payload(state.anchor_spec.scales),
        "qzeros": _tensor_payload(state.anchor_spec.qzeros),
        "group_size": state.anchor_spec.group_size,
        "deployment_dtype": str(state.anchor_spec.deployment_dtype),
        "anchor_hash": state.anchor_hash(),
        "current_hash": state.current_hash(),
        "anchor_spec_hash": state.anchor_spec.spec_hash(),
    }


def _route_support(route: Any) -> dict[str, Any]:
    return {
        "objective_delta": float(route.surrogate_objective_delta),
        "selected_code_indices": tuple(int(x) for x in route.selected_code_indices),
        "selected_code_directions": tuple(int(x) for x in route.selected_code_directions),
        "selected_scale_group_indices": tuple(int(x) for x in route.selected_scale_group_indices),
        "selected_scale_log_steps": tuple(float(x) for x in route.selected_scale_log_steps),
        "selected_scale_storage_values": tuple(float(x) for x in route.selected_scale_storage_values),
        "certificate_hash": route.certificate_hash,
    }


def _scale_ids_to_indices(group_ids: Sequence[str]) -> tuple[int, ...]:
    return tuple(sorted(int(group_id.rsplit("sg", 1)[1]) for group_id in group_ids))


def _audit_full_arrowhead_delta(
    *,
    state: SliceState,
    metric: ArrowheadPullbackMetric,
    mgda: MGDAResult,
    limits: RoutingLimits,
    certificate_payload: Mapping[str, Any],
) -> dict[str, Any]:
    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=limits.scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
    )
    projected = reconstruct_v16_v11_qparam_step(state, certificate_payload)
    zero = arrowhead_quadratic_objective(metric, torch.zeros_like(target_step), target_step)
    trial = arrowhead_quadratic_objective(metric, projected, target_step)
    delta = float(trial - zero)
    observed = float(certificate_payload["surrogate_objective_delta"])
    abs_error = abs(delta - observed)
    tolerance = _REL_TOL * max(abs(delta), abs(observed), abs(float(zero)), 1.0)
    return {
        "target_step_hash": tensor_sha256(target_step),
        "projected_step_hash": tensor_sha256(projected),
        "zero_objective": float(zero),
        "trial_objective": float(trial),
        "objective_delta": delta,
        "certificate_delta": observed,
        "abs_error": abs_error,
        "tolerance": tolerance,
        "matches_certificate": bool(math.isclose(delta, observed, rel_tol=_REL_TOL, abs_tol=tolerance)),
    }


def _make_case(
    *,
    name: str,
    note: str,
    module_name: str,
    state: SliceState,
    metric: ArrowheadPullbackMetric,
    mgda: MGDAResult,
    limits: RoutingLimits,
    tags: Sequence[str],
) -> dict[str, Any]:
    return {
        "name": name,
        "note": note,
        "module_name": module_name,
        "state": state,
        "metric": metric,
        "mgda": mgda,
        "limits": limits,
        "tags": tuple(tags),
    }


def build_gate_a2_fixtures() -> tuple[dict[str, Any], ...]:
    fixtures: list[dict[str, Any]] = []

    fixtures.append(
        _make_case(
            name="real_v11_style_synergy_witness",
            note="Scale-first V11 cannot see the best code move until the scale state is jointly activated.",
            module_name="a2_synergy",
            state=_state(codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64), scales=torch.ones((1, 2)), group_size=2),
            metric=ArrowheadPullbackMetric(
                d=torch.ones(1, 2, 2),
                c=torch.tensor([[[0.0, 0.0], [-0.9, 0.0]]], dtype=torch.float32),
                a=torch.tensor([[1.0, 1.0]], dtype=torch.float32),
                group_size=2,
            ),
            mgda=_mgda(torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.2])),
            limits=_limits(max_code_flips=1, max_scale_groups=1),
            tags=("real_v11_style_synergy_witness", "strict_joint_improvement"),
        )
    )

    fixtures.append(
        _make_case(
            name="stable_ties_above_nine_coordinates",
            note="Padded event IDs preserve deterministic V11-style tie order after single digits.",
            module_name="a2_ties",
            state=_state(
                codes=torch.full((1, 12), 3, dtype=torch.int64),
                scales=torch.ones((1, 12), dtype=torch.float32),
                group_size=1,
            ),
            metric=ArrowheadPullbackMetric(
                d=torch.ones(1, 12, 1),
                c=torch.zeros(1, 12, 1),
                a=torch.ones(1, 12),
                group_size=1,
            ),
            mgda=_mgda(torch.cat([torch.full((12,), 1.2), torch.full((12,), 0.2)])),
            limits=_limits(max_code_flips=1, max_scale_groups=1),
            tags=("stable_ties", "more_than_9_ties"),
        )
    )

    fixtures.append(
        _make_case(
            name="signed_fp16_scale_casts",
            note="Negative and positive FP16 storage values keep their sign after realized log-step casting.",
            module_name="a2_fp16",
            state=_state(
                codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64),
                scales=torch.tensor([[-1.0, 2.0]], dtype=torch.float16),
                group_size=2,
            ),
            metric=ArrowheadPullbackMetric(
                d=torch.ones(1, 2, 2),
                c=torch.zeros(1, 2, 2),
                a=torch.ones(1, 2),
                group_size=2,
            ),
            mgda=_mgda(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.3, -0.25])),
            limits=_limits(max_code_flips=0, max_scale_groups=2, max_abs_log_scale_step=0.25),
            tags=("signed_fp16_casts",),
        )
    )

    fixtures.append(
        _make_case(
            name="w3_boundary_legal_direction_filter",
            note="W3 min/max codes only admit legal one-step directions and prune non-improving events.",
            module_name="a2_w3",
            state=_state(
                codes=torch.tensor([[0, 7, 3, 3]], dtype=torch.int64),
                scales=torch.ones((1, 2), dtype=torch.float32),
                group_size=2,
            ),
            metric=ArrowheadPullbackMetric(
                d=torch.ones(1, 2, 2),
                c=torch.zeros(1, 2, 2),
                a=torch.ones(1, 2),
                group_size=2,
            ),
            mgda=_mgda(torch.tensor([2.0, -2.0, 0.05, 0.05, 0.0, 0.0])),
            limits=_limits(max_code_flips=4, max_scale_groups=0),
            tags=("w3_boundaries",),
        )
    )

    gen = torch.Generator().manual_seed(1601702)
    boundary_codes = torch.tensor([[0, 7, 3, 4]], dtype=torch.int64)
    for case_index in range(32):
        d = (0.5 + 1.5 * torch.rand((1, 2, 2), generator=gen)).float()
        c = (-0.22 + 0.44 * torch.rand((1, 2, 2), generator=gen)).float()
        a = (torch.sum(c.square() / d, dim=2) + 0.45 + 0.1 * torch.rand((1, 2), generator=gen)).float()
        direction = (-2.0 + 4.0 * torch.rand((6,), generator=gen)).float()
        fixtures.append(
            _make_case(
                name=f"deterministic_spd_arrowhead_{case_index:02d}",
                note="Randomized deterministic SPD arrowhead case with a > Σ c²/d.",
                module_name=f"a2_rand_{case_index:02d}",
                state=_state(codes=boundary_codes, scales=torch.ones((1, 2), dtype=torch.float32), group_size=2),
                metric=ArrowheadPullbackMetric(d=d, c=c, a=a, group_size=2),
                mgda=_mgda(direction),
                limits=_limits(
                    max_code_flips=case_index % 3,
                    max_scale_groups=(case_index // 3) % 3,
                    max_abs_log_scale_step=0.35,
                ),
                tags=("deterministic_randomized_spd_arrowhead",),
            )
        )
    return tuple(fixtures)


def fixture_identity(fixture: Mapping[str, Any]) -> dict[str, Any]:
    state = fixture["state"]
    metric = fixture["metric"]
    mgda = fixture["mgda"]
    limits = fixture["limits"]
    if not isinstance(state, SliceState) or not isinstance(metric, ArrowheadPullbackMetric):
        raise TypeError("fixture contains unexpected state or metric")
    if not isinstance(mgda, MGDAResult) or not isinstance(limits, RoutingLimits):
        raise TypeError("fixture contains unexpected mgda or limits")
    return {
        "name": fixture["name"],
        "note": fixture["note"],
        "module_name": fixture["module_name"],
        "tags": list(fixture["tags"]),
        "state": _state_payload(state),
        "metric": _metric_payload(metric),
        "mgda": {
            "direction": _tensor_payload(mgda.direction),
            "combined_gradient": _tensor_payload(mgda.combined_gradient),
            "accepted": mgda.accepted,
            "common_descent": mgda.common_descent,
            "reason": mgda.reason,
        },
        "limits": dataclasses.asdict(limits),
        "statistics_reduction_contract": DIRECT_STATISTICS_CONTRACT,
    }


def canonical_fixture_catalog_hash(fixtures: Sequence[Mapping[str, Any]] | None = None) -> str:
    selected = fixtures if fixtures is not None else build_gate_a2_fixtures()
    return sha256_json([fixture_identity(fixture) for fixture in selected])


def run_fixture(fixture: Mapping[str, Any]) -> dict[str, Any]:
    state = fixture["state"]
    metric = fixture["metric"]
    mgda = fixture["mgda"]
    limits = fixture["limits"]
    if not isinstance(state, SliceState) or not isinstance(metric, ArrowheadPullbackMetric):
        raise TypeError("fixture contains unexpected state or metric")
    if not isinstance(mgda, MGDAResult) or not isinstance(limits, RoutingLimits):
        raise TypeError("fixture contains unexpected mgda or limits")
    module_name = str(fixture["module_name"])

    started = time.perf_counter()
    result = solve_v11_with_v16_joint_projection(
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    route = route_bicardinality_supports(module_name=module_name, state=state, mgda=mgda, metric=metric, limits=limits)
    validate_v16_v11_adapter_certificate(
        dataclasses.asdict(result.certificate),
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    elapsed = time.perf_counter() - started

    route_delta = float(route.surrogate_objective_delta)
    incumbent_delta = float(result.v16_certificate.incumbent.objective)
    joint_delta = float(result.v16_certificate.dp_optimum.objective)
    tolerance = _REL_TOL * max(abs(route_delta), abs(incumbent_delta), 1.0)
    v16_incumbent_matches_v11 = math.isclose(route_delta, incumbent_delta, rel_tol=_REL_TOL, abs_tol=tolerance)
    v16_incumbent_support_matches_v11 = (
        tuple(result.v16_certificate.incumbent.code_indices) == tuple(route.selected_code_indices)
        and tuple(result.v16_certificate.incumbent.code_directions) == tuple(route.selected_code_directions)
        and _scale_ids_to_indices(result.v16_certificate.incumbent.scale_group_ids) == tuple(route.selected_scale_group_indices)
    )
    full_objective_audit = _audit_full_arrowhead_delta(
        state=state,
        metric=metric,
        mgda=mgda,
        limits=limits,
        certificate_payload=dataclasses.asdict(result.certificate),
    )
    strict_gap = incumbent_delta - joint_delta

    groups_payload = [
        {
            "group_id": group.group_id,
            "scale_activation_cost": group.scale_activation_cost,
            "off_events": [dataclasses.asdict(event) for event in group.off_events],
            "on_events": [dataclasses.asdict(event) for event in group.on_events],
        }
        for group in result.groups
    ]
    return {
        **fixture_identity(fixture),
        "fixture_hash": sha256_json(fixture_identity(fixture)),
        "groups": groups_payload,
        "group_problem_hash": result.certificate.group_problem_hash,
        "adapter_certificate": dataclasses.asdict(result.certificate),
        "v16_certificate": dataclasses.asdict(result.v16_certificate),
        "selected_sparse_metadata": {
            "code": [dataclasses.asdict(item) for item in result.code_metadata],
            "scale": [dataclasses.asdict(item) for item in result.scale_metadata],
        },
        "v11_route_certificate": dataclasses.asdict(route),
        "v11_route_support": _route_support(route),
        "checks": {
            "adapter_certificate_hash_present": bool(result.certificate.certificate_hash),
            "v11_route_certificate_hash_present": route.certificate_hash == route_certificate_hash(route),
            "v16_incumbent_matches_v11_route_objective": v16_incumbent_matches_v11,
            "v16_incumbent_support_matches_v11_route": v16_incumbent_support_matches_v11,
            "joint_objective_le_sequential_incumbent": joint_delta <= incumbent_delta + 1e-9,
            "strict_joint_improvement_gap": strict_gap,
            "strict_joint_improvement": strict_gap > 1e-9,
            "full_arrowhead_objective_recomputed_from_sparse_metadata": full_objective_audit,
            "algebra_and_adapter_integration_evidence_only": True,
            "not_model_quality_iclr_or_sota_evidence": True,
        },
        "runtime": {
            "wall_seconds": elapsed,
        },
    }


def build_receipt() -> dict[str, Any]:
    fixtures = build_gate_a2_fixtures()
    fixture_results = [run_fixture(fixture) for fixture in fixtures]
    strict_gaps = [
        {
            "name": result["name"],
            "gap": result["checks"]["strict_joint_improvement_gap"],
            "v11_sequential": result["v16_certificate"]["incumbent"]["objective"],
            "v16_joint": result["v16_certificate"]["dp_optimum"]["objective"],
        }
        for result in fixture_results
        if result["checks"]["strict_joint_improvement"]
    ]
    receipt: dict[str, Any] = {
        "runner": RUNNER_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "claim_boundary": (
            "CPU Gate A2 algebra/integration receipt only: binds V16 core, V16↔V11 adapter, runner, and "
            "validator hashes; rebuilds deterministic V11-style arrowhead fixtures; proves adapter sequential "
            "incumbent equals frozen V11 routing and V16 joint objective is no worse. It is not GPU, model-quality, "
            "ICLR novelty, or SOTA evidence."
        ),
        "source_hashes": {
            "core": sha256_file(CORE_PATH),
            "adapter": sha256_file(ADAPTER_PATH),
            "runner": sha256_file(RUNNER_PATH),
            "validator": sha256_file(VALIDATOR_PATH),
        },
        "environment": {"python": sys.version, "platform": sys.platform, "pid": os.getpid()},
        "fixture_catalog_hash": canonical_fixture_catalog_hash(fixtures),
        "fixtures": fixture_results,
        "summary": {
            "fixture_count": len(fixture_results),
            "deterministic_randomized_spd_arrowhead_count": sum(
                "deterministic_randomized_spd_arrowhead" in result["tags"] for result in fixture_results
            ),
            "strict_joint_improvement_count": len(strict_gaps),
            "strict_joint_improvements": strict_gaps,
            "all_v16_incumbents_match_v11_route": all(
                result["checks"]["v16_incumbent_matches_v11_route_objective"]
                and result["checks"]["v16_incumbent_support_matches_v11_route"]
                for result in fixture_results
            ),
            "all_joint_objectives_le_sequential": all(
                result["checks"]["joint_objective_le_sequential_incumbent"] for result in fixture_results
            ),
            "all_full_arrowhead_audits_match": all(
                result["checks"]["full_arrowhead_objective_recomputed_from_sparse_metadata"]["matches_certificate"]
                for result in fixture_results
            ),
            "algebra_and_adapter_integration_evidence_only": True,
            "not_model_quality_iclr_or_sota_evidence": True,
        },
        RECEIPT_HASH_FIELD: "",
    }
    receipt[RECEIPT_HASH_FIELD] = receipt_payload_hash(receipt)
    return receipt


def write_receipt(output_dir: Path = RESULTS_ROOT) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir = output_dir / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    result_dir.mkdir(parents=True, exist_ok=False)
    result_path = result_dir / "result.json"
    result_path.write_text(
        json.dumps(build_receipt(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return result_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CPU-only V16↔V11 adapter Gate A2 fixtures.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT)
    args = parser.parse_args(argv)
    print(write_receipt(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
