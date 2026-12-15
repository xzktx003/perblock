#!/usr/bin/env python3
"""AIR-PCQR V17 statistics-only Gate-B runner.

This runner is deliberately narrower than the V11 Gate-C transaction runner:
it collects/replays only sufficient statistics, compares routing methods, and
never materializes a candidate patch, writes a checkpoint, or runs a hard gate.

CPU/preflight mode is the default and exercises the full decision graph with
synthetic tensors.  CUDA can only be entered with an explicit ``--cuda`` flag;
the CUDA protocol is locked here but is intentionally not executed by tests.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import resource
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    scale_invariant_two_objective_mgda_metric,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import (  # type: ignore[import-untyped]
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_certificate_hash,
)
from research_propagation.pcqr_v11_streaming_statistics import (  # type: ignore[import-untyped]
    STATISTICS_ACCUMULATION_CONTRACT,
    FoldStreamingRouteAccumulator,
    group_arrowhead_metric_from_input_energy,
    validate_streaming_route_certificate,
)
from research_propagation.pcqr_v16_v11_adapter import (  # type: ignore[import-untyped]
    ADAPTER_VERSION as V16_ADAPTER_VERSION,
    V16V11AdapterResult,
    solve_v11_with_v16_joint_projection,
)
from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    VERSION as V17_CORE_VERSION,
    validate_fold_certificate,
)
from research_propagation.pcqr_v17_v11_fold_adapter import (  # type: ignore[import-untyped]
    ADAPTER_VERSION as V17_ADAPTER_VERSION,
    V17V11FoldAdapterResult,
    construct_v17_groups_from_v11_twofold,
    solve_v11_with_v17_twofold_projection,
    validate_v17_v11_fold_adapter_certificate,
)
from research_propagation.pcqr_v18_fold_dominance_precertificate import (  # type: ignore[import-untyped]
    VERSION as V18_PRECERTIFICATE_VERSION,
    FoldDominancePreCertificate,
    solve_fold_dominance_precertificate,
    validate_fold_dominance_precertificate,
)
from research_propagation.run_pcqr_v102_single_module import (  # type: ignore[import-untyped]
    ANCHOR_MODEL_DIR,
    EXPECTED_CONSTRUCTION_FILE_SHA256,
    EXPECTED_CONSTRUCTION_SHAPE,
    EXPECTED_CONSTRUCTION_TENSOR_SHA256,
    FP_MODEL_DIR,
    MANIFEST_PATH,
    _construction_manifest,
    _load_construction_tensor,
    load_index,
    sha256_file,
)
from research_propagation.run_pcqr_v11_block28_pilot import (  # type: ignore[import-untyped]
    ABS_NORM_EPS,
    CALIBRATION_SEQUENCE_LENGTH,
    CONSTRUCTION_SEGMENTS,
    DAMPING,
    LOGICAL_CUDA_DEVICE,
    MODEL_NAME,
    PHYSICAL_GPU,
    QUANTIZATION_BACKBONE,
    REL_NORM_EPS,
    construction_disk_identity,
    model_disk_identity,
    _load_fp_weight,
    _load_module_state,
)


RUNNER_VERSION = "air_pcqr_v17_statistics_gate_b_runner_v1"
BLOCK_INDEX = 28
FULL_FORWARD_BACKWARD_PASSES = 3
TERMINAL_REDUCTION = "mean"
AUDIT_EPSILON = 0.0
V17_FRONTIER_CAP = 1_000_000
V18_SUBGRADIENT_STEPS = 4
CONSTRUCTION_DEV_FOLD_IDS = ("construction_row_0", "construction_row_1")
CONSTRUCTION_AUDIT_FOLD_IDS = ("construction_row_2",)

MODULE_UNIVERSE = (
    "model.layers.28.self_attn.q_proj",
    "model.layers.28.self_attn.k_proj",
    "model.layers.28.self_attn.v_proj",
    "model.layers.28.self_attn.o_proj",
    "model.layers.28.mlp.gate_proj",
    "model.layers.28.mlp.up_proj",
    "model.layers.28.mlp.down_proj",
)

ROUTING_LIMITS = RoutingLimits(
    max_code_flips=512,
    max_flip_fraction=5e-5,
    max_scale_groups=32,
    max_scale_fraction=4e-4,
    max_abs_log_scale_step=1e-3,
    scale_alpha=1.0,
)

SYNTHETIC_ROUTING_LIMITS = RoutingLimits(
    max_code_flips=2,
    max_flip_fraction=1.0,
    max_scale_groups=1,
    max_scale_fraction=1.0,
    max_abs_log_scale_step=1.0,
    scale_alpha=1.0,
)


ModuleStatus = Literal["ok", "mgda_rejected", "hard_fail"]
V17Decision = Literal["certified_skip", "survivor"]


@dataclass(frozen=True)
class StatisticsGateBConfig:
    anchor_model_dir: Path = ANCHOR_MODEL_DIR
    fp_model_dir: Path = FP_MODEL_DIR
    manifest_path: Path = MANIFEST_PATH
    physical_gpu: str = PHYSICAL_GPU
    logical_cuda_device: str = LOGICAL_CUDA_DEVICE
    enforce_code_output_root: bool = True

    def __post_init__(self) -> None:
        if self.anchor_model_dir != ANCHOR_MODEL_DIR:
            raise ValueError("anchor_model_dir must remain the frozen AutoRound W3/G128 anchor path")
        if self.fp_model_dir != FP_MODEL_DIR:
            raise ValueError("fp_model_dir must remain the frozen full-precision model path")
        if self.manifest_path != MANIFEST_PATH:
            raise ValueError("manifest_path must remain the frozen construction manifest")
        if self.physical_gpu != PHYSICAL_GPU:
            raise ValueError("physical_gpu must remain the frozen physical GPU '2'")
        if self.logical_cuda_device != LOGICAL_CUDA_DEVICE:
            raise ValueError("logical_cuda_device must remain cuda:0")


@dataclass(frozen=True)
class SyntheticConstructionRow:
    fold_id: str
    x: torch.Tensor
    y_float: torch.Tensor
    terminal_weight_grad: torch.Tensor

    def hashes(self) -> dict[str, str]:
        return {
            "x_hash": tensor_sha256(self.x),
            "y_float_hash": tensor_sha256(self.y_float),
            "terminal_weight_grad_hash": tensor_sha256(self.terminal_weight_grad),
        }


@dataclass(frozen=True)
class FoldStatisticsBinding:
    split: str
    fold_ids: tuple[str, ...]
    row_tensor_hashes: tuple[tuple[str, Mapping[str, str]], ...]
    statistics_contract: str
    statistics_hash: str
    statistics_summary: Mapping[str, Any]
    metric_hash: str
    mgda_hash: str
    mgda_accepted: bool
    mgda_common_descent: bool
    mgda_reason: str


@dataclass(frozen=True)
class MethodComparison:
    v11_dev_route_hash: str | None
    v11_dev_routable: bool | None
    v11_dev_objective_delta: float | None
    v16_dev_joint_hash: str | None
    v16_improvement_over_v11_incumbent: float | None
    v17_certificate_hash: str | None
    v17_status: str | None
    v17_selected_dev_cost: float | None
    v17_incumbent_dev_cost: float | None
    v17_audit_gap_to_incumbent: float | None
    support_jaccard_v11_v16: float | None
    support_jaccard_v11_v17: float | None
    scale_support_jaccard_v11_v16: float | None
    scale_support_jaccard_v11_v17: float | None
    objective_gap_v16_minus_v11: float | None
    objective_gap_v17_minus_v11: float | None


@dataclass(frozen=True)
class ModuleGateBRecord:
    module_name: str
    case: str
    status: ModuleStatus
    dev_binding: FoldStatisticsBinding
    audit_binding: FoldStatisticsBinding
    v18_decision: V17Decision | None
    v18_certificate_hash: str | None
    v18_reason: str | None
    v17_ran_dp: bool
    v17_frontier_counts: tuple[int, ...]
    profile_count: int
    timing_seconds: Mapping[str, float]
    method_comparison: MethodComparison
    reject_reason: str | None


@dataclass(frozen=True)
class GateBCostCounters:
    wall_seconds: float
    cpu_rss_bytes: int
    cuda_allocated_peak_bytes: int
    cuda_reserved_peak_bytes: int
    full_forward_backward_passes: int
    full_model_replays: int
    candidate_checkpoint_bytes: int
    temporary_checkpoint_bytes: int
    hard_materialized_patch_bytes: int
    accumulator_bytes: int
    result_json_bytes: int


@dataclass(frozen=True)
class StatisticsGateBResult:
    runner_version: str
    mode: str
    protocol_manifest: Mapping[str, Any]
    source_manifest_hash: str
    model_manifest_hash: str
    construction_manifest_hash: str
    module_order: tuple[str, ...]
    module_records: tuple[ModuleGateBRecord, ...]
    cost_counters: GateBCostCounters
    status: str


def _json_bytes(value: object) -> bytes:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _tensor_list_hash(*tensors: torch.Tensor) -> str:
    return _sha256_json([tensor_sha256(tensor.detach().cpu().float()) for tensor in tensors])


def _mgda_hash(mgda: MGDAResult) -> str:
    return _sha256_json(
        {
            "accepted": mgda.accepted,
            "reason": mgda.reason,
            "lambda": mgda.lambd,
            "direction_hash": tensor_sha256(mgda.direction),
            "combined_gradient_hash": tensor_sha256(mgda.combined_gradient),
            "common_descent": mgda.common_descent,
        }
    )


def _clone_materialized(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state() -> SliceState:
    codes = torch.full((1, 4), 3, dtype=torch.int64)
    scales = torch.ones((1, 2), dtype=torch.float32)
    qzeros = torch.full_like(scales, 3, dtype=torch.int64)
    anchor = AnchorW3(
        codes=codes,
        scales=scales,
        qzeros=qzeros,
        group_size=2,
        deployment_dtype=torch.float32,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone_materialized(current))


def _synthetic_construction_rows() -> tuple[SyntheticConstructionRow, ...]:
    return (
        SyntheticConstructionRow(
            fold_id="construction_row_0",
            x=torch.tensor([[1.0, 0.0, 0.5, 0.0]], dtype=torch.float32),
            y_float=torch.tensor([[0.0]], dtype=torch.float32),
            terminal_weight_grad=torch.tensor([[0.0, 0.0, -0.25, 0.0]], dtype=torch.float32),
        ),
        SyntheticConstructionRow(
            fold_id="construction_row_1",
            x=torch.tensor([[0.0, 1.0, 0.0, 0.5]], dtype=torch.float32),
            y_float=torch.tensor([[0.0]], dtype=torch.float32),
            terminal_weight_grad=torch.tensor([[0.0, 0.0, -0.25, 0.0]], dtype=torch.float32),
        ),
        SyntheticConstructionRow(
            fold_id="construction_row_2",
            x=torch.tensor([[0.5, 0.0, 1.0, 0.0]], dtype=torch.float32),
            y_float=torch.tensor([[0.0]], dtype=torch.float32),
            terminal_weight_grad=torch.tensor([[0.0, 0.0, 0.25, 0.0]], dtype=torch.float32),
        ),
    )


def _build_fold_accumulators(
    state: SliceState,
) -> tuple[FoldStreamingRouteAccumulator, FoldStreamingRouteAccumulator, tuple[SyntheticConstructionRow, ...]]:
    rows = _synthetic_construction_rows()
    by_fold = {row.fold_id: row for row in rows}
    dev = FoldStreamingRouteAccumulator.create(state)
    audit = FoldStreamingRouteAccumulator.create(state)
    for fold_id in CONSTRUCTION_DEV_FOLD_IDS:
        row = by_fold[fold_id]
        dev.add_reconstruction_fold(state, x=row.x, y_float=row.y_float)
        dev.add_terminal_fold(state, terminal_weight_grad=row.terminal_weight_grad, token_count=int(row.x.shape[0]))
    for fold_id in CONSTRUCTION_AUDIT_FOLD_IDS:
        row = by_fold[fold_id]
        audit.add_reconstruction_fold(state, x=row.x, y_float=row.y_float)
        audit.add_terminal_fold(state, terminal_weight_grad=row.terminal_weight_grad, token_count=int(row.x.shape[0]))
    return dev, audit, rows


def _metric_and_mgda(
    state: SliceState,
    accumulator: FoldStreamingRouteAccumulator,
) -> tuple[ArrowheadPullbackMetric, MGDAResult]:
    metric = group_arrowhead_metric_from_input_energy(state, accumulator.input_energy, damping=DAMPING)
    terminal = accumulator.terminal_qparam_gradient_sum.float()
    if TERMINAL_REDUCTION == "mean":
        terminal = terminal / accumulator.terminal_folds
    mgda = scale_invariant_two_objective_mgda_metric(
        accumulator.reconstruction_qparam_gradient.float().to(metric.d.device),
        terminal.to(metric.d.device),
        metric,
        abs_norm_eps=ABS_NORM_EPS,
        rel_norm_eps=REL_NORM_EPS,
    )
    return metric, mgda


def _strict_dev_metric() -> ArrowheadPullbackMetric:
    return ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.0, 0.0], [-0.9, 0.0]]], dtype=torch.float32),
        a=torch.tensor([[1.0, 1.0]], dtype=torch.float32),
        group_size=2,
    )


def _strict_direction() -> torch.Tensor:
    return torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.2], dtype=torch.float32)


def _accepted_mgda(direction: torch.Tensor, *, reason: str) -> MGDAResult:
    return MGDAResult(
        accepted=True,
        reason=reason,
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


def _rejected_mgda(direction: torch.Tensor, *, reason: str) -> MGDAResult:
    return MGDAResult(
        accepted=False,
        reason=reason,
        lambd=0.0,
        direction=direction.float(),
        combined_gradient=torch.zeros_like(direction).float(),
        g_r_dot_d=0.0,
        g_t_dot_d=0.0,
        denominator=0.0,
        kkt_stationarity=math.inf,
        kkt_checked=True,
        common_descent=False,
    )


def _binding(
    *,
    split: str,
    fold_ids: tuple[str, ...],
    rows: Sequence[SyntheticConstructionRow],
    accumulator: FoldStreamingRouteAccumulator,
    state: SliceState,
    metric: ArrowheadPullbackMetric,
    mgda: MGDAResult,
) -> FoldStatisticsBinding:
    by_fold = {row.fold_id: row for row in rows}
    return FoldStatisticsBinding(
        split=split,
        fold_ids=fold_ids,
        row_tensor_hashes=tuple((fold_id, by_fold[fold_id].hashes()) for fold_id in fold_ids),
        statistics_contract=f"{STATISTICS_ACCUMULATION_CONTRACT}:terminal_fold_{TERMINAL_REDUCTION}",
        statistics_hash=accumulator.statistics_hash(),
        statistics_summary=accumulator.summary(),
        metric_hash=_tensor_list_hash(metric.d, metric.c, metric.a),
        mgda_hash=_mgda_hash(mgda),
        mgda_accepted=bool(mgda.accepted),
        mgda_common_descent=bool(mgda.common_descent),
        mgda_reason=mgda.reason,
    )


def _support_jaccard(left: Sequence[int], right: Sequence[int]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / len(left_set | right_set)


def _budgets(state: SliceState, limits: RoutingLimits) -> tuple[int, int]:
    return (
        min(limits.max_code_flips, int(math.floor(limits.max_flip_fraction * state.anchor_spec.codes.numel()))),
        min(limits.max_scale_groups, int(math.floor(limits.max_scale_fraction * state.anchor_spec.scales.numel()))),
    )


def _v11_route(
    *,
    module_name: str,
    state: SliceState,
    accumulator: FoldStreamingRouteAccumulator,
) -> BicardinalityRouteCertificate:
    route = accumulator.route(
        module_name=module_name,
        state=state,
        limits=SYNTHETIC_ROUTING_LIMITS,
        damping=DAMPING,
        terminal_reduction=TERMINAL_REDUCTION,
        abs_norm_eps=ABS_NORM_EPS,
        rel_norm_eps=REL_NORM_EPS,
    )
    validate_streaming_route_certificate(
        module_name=module_name,
        state=state,
        accumulator=accumulator,
        certificate=route,
        terminal_reduction=TERMINAL_REDUCTION,
    )
    if route.certificate_hash != route_certificate_hash(route):
        raise RuntimeError("V11 route hash is not self-consistent")
    return route


def _v16_route(
    *,
    module_name: str,
    state: SliceState,
    dev_metric: ArrowheadPullbackMetric,
    dev_mgda: MGDAResult,
    dev_binding: FoldStatisticsBinding,
) -> V16V11AdapterResult:
    return solve_v11_with_v16_joint_projection(
        module_name=module_name,
        state=state,
        mgda=dev_mgda,
        metric=dev_metric,
        limits=SYNTHETIC_ROUTING_LIMITS,
        statistics_reduction_contract=dev_binding.statistics_contract,
        routing_statistics_hash=dev_binding.statistics_hash,
    )


def _run_v18_then_v17(
    *,
    module_name: str,
    state: SliceState,
    dev_metric: ArrowheadPullbackMetric,
    audit_metric: ArrowheadPullbackMetric,
    dev_mgda: MGDAResult,
    audit_mgda: MGDAResult,
    dev_binding: FoldStatisticsBinding,
    audit_binding: FoldStatisticsBinding,
) -> tuple[FoldDominancePreCertificate, V17V11FoldAdapterResult | None, int]:
    groups, *_ = construct_v17_groups_from_v11_twofold(
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=SYNTHETIC_ROUTING_LIMITS,
        dev_statistics_contract=dev_binding.statistics_contract,
        audit_statistics_contract=audit_binding.statistics_contract,
        dev_statistics_hash=dev_binding.statistics_hash,
        audit_statistics_hash=audit_binding.statistics_hash,
        dev_fold_ids=dev_binding.fold_ids,
        audit_fold_ids=audit_binding.fold_ids,
    )
    code_budget, scale_budget = _budgets(state, SYNTHETIC_ROUTING_LIMITS)
    pre = solve_fold_dominance_precertificate(
        groups,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_epsilon=AUDIT_EPSILON,
        subgradient_steps=V18_SUBGRADIENT_STEPS,
    )
    validate_fold_dominance_precertificate(pre, groups)
    if pre.decision == "certified_skip":
        return pre, None, pre.total_option_count
    result = solve_v11_with_v17_twofold_projection(
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=SYNTHETIC_ROUTING_LIMITS,
        dev_statistics_contract=dev_binding.statistics_contract,
        audit_statistics_contract=audit_binding.statistics_contract,
        dev_statistics_hash=dev_binding.statistics_hash,
        audit_statistics_hash=audit_binding.statistics_hash,
        dev_fold_ids=dev_binding.fold_ids,
        audit_fold_ids=audit_binding.fold_ids,
        audit_epsilon=AUDIT_EPSILON,
        max_frontier_states=V17_FRONTIER_CAP,
    )
    validate_fold_certificate(result.fold_certificate, result.groups)
    validate_v17_v11_fold_adapter_certificate(
        result.certificate,
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=SYNTHETIC_ROUTING_LIMITS,
        dev_statistics_contract=dev_binding.statistics_contract,
        audit_statistics_contract=audit_binding.statistics_contract,
        dev_statistics_hash=dev_binding.statistics_hash,
        audit_statistics_hash=audit_binding.statistics_hash,
        dev_fold_ids=dev_binding.fold_ids,
        audit_fold_ids=audit_binding.fold_ids,
        audit_epsilon=AUDIT_EPSILON,
        max_frontier_states=V17_FRONTIER_CAP,
    )
    return pre, result, pre.total_option_count


def _record_module(module_name: str, case: str) -> ModuleGateBRecord:
    state = _state()
    dev_acc, audit_acc, rows = _build_fold_accumulators(state)
    dev_metric, dev_mgda = _metric_and_mgda(state, dev_acc)
    audit_metric, audit_mgda = _metric_and_mgda(state, audit_acc)
    if case == "survivor_runs_v17":
        dev_metric = _strict_dev_metric()
        audit_metric = _strict_dev_metric()
        dev_mgda = _accepted_mgda(_strict_direction(), reason="synthetic_survivor_dev_common_descent")
        audit_mgda = _accepted_mgda(_strict_direction(), reason="synthetic_survivor_audit_common_descent")
    elif case == "mgda_rejected":
        dev_mgda = _rejected_mgda(torch.zeros(6), reason="synthetic_zero_norm_mgda_reject")

    dev_binding = _binding(
        split="development",
        fold_ids=CONSTRUCTION_DEV_FOLD_IDS,
        rows=rows,
        accumulator=dev_acc,
        state=state,
        metric=dev_metric,
        mgda=dev_mgda,
    )
    audit_binding = _binding(
        split="audit",
        fold_ids=CONSTRUCTION_AUDIT_FOLD_IDS,
        rows=rows,
        accumulator=audit_acc,
        state=state,
        metric=audit_metric,
        mgda=audit_mgda,
    )

    if not (dev_mgda.accepted and dev_mgda.common_descent and audit_mgda.accepted and audit_mgda.common_descent):
        return ModuleGateBRecord(
            module_name=module_name,
            case=case,
            status="mgda_rejected",
            dev_binding=dev_binding,
            audit_binding=audit_binding,
            v18_decision=None,
            v18_certificate_hash=None,
            v18_reason=None,
            v17_ran_dp=False,
            v17_frontier_counts=(),
            profile_count=0,
            timing_seconds={},
            method_comparison=MethodComparison(
                v11_dev_route_hash=None,
                v11_dev_routable=None,
                v11_dev_objective_delta=None,
                v16_dev_joint_hash=None,
                v16_improvement_over_v11_incumbent=None,
                v17_certificate_hash=None,
                v17_status=None,
                v17_selected_dev_cost=None,
                v17_incumbent_dev_cost=None,
                v17_audit_gap_to_incumbent=None,
                support_jaccard_v11_v16=None,
                support_jaccard_v11_v17=None,
                scale_support_jaccard_v11_v16=None,
                scale_support_jaccard_v11_v17=None,
                objective_gap_v16_minus_v11=None,
                objective_gap_v17_minus_v11=None,
            ),
            reject_reason=f"MGDA rejected: dev={dev_mgda.reason}; audit={audit_mgda.reason}",
        )

    v11 = _v11_route(module_name=module_name, state=state, accumulator=dev_acc)
    v16 = _v16_route(module_name=module_name, state=state, dev_metric=dev_metric, dev_mgda=dev_mgda, dev_binding=dev_binding)
    pre, v17, profile_count = _run_v18_then_v17(
        module_name=module_name,
        state=state,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_binding=dev_binding,
        audit_binding=audit_binding,
    )
    v17_code_indices: tuple[int, ...] = tuple(v11.selected_code_indices)
    v17_scale_indices: tuple[int, ...] = tuple(v11.selected_scale_group_indices)
    v17_hash: str | None = None
    v17_status: str | None = "certified_skip_incumbent"
    v17_selected_dev_cost: float | None = pre.incumbent_dev_cost
    v17_audit_gap: float | None = 0.0
    frontier_counts: tuple[int, ...] = ()
    if v17 is not None:
        fold = v17.fold_certificate
        v17_code_indices = tuple(v17.certificate.selected_code_indices)
        v17_scale_indices = tuple(v17.certificate.selected_scale_group_indices)
        v17_hash = v17.certificate.certificate_hash
        v17_status = fold.status
        v17_selected_dev_cost = float(fold.selected.dev_cost)
        v17_audit_gap = float(fold.audit_gap_to_incumbent)
        frontier_counts = fold.frontier_counts
    v16_delta = float(v16.certificate.surrogate_objective_delta)
    v11_delta = float(v11.surrogate_objective_delta)
    comparison = MethodComparison(
        v11_dev_route_hash=v11.certificate_hash,
        v11_dev_routable=v11.routable,
        v11_dev_objective_delta=v11_delta,
        v16_dev_joint_hash=v16.certificate.certificate_hash,
        v16_improvement_over_v11_incumbent=float(v16.certificate.v16_joint_improvement_over_incumbent),
        v17_certificate_hash=v17_hash,
        v17_status=v17_status,
        v17_selected_dev_cost=v17_selected_dev_cost,
        v17_incumbent_dev_cost=pre.incumbent_dev_cost,
        v17_audit_gap_to_incumbent=v17_audit_gap,
        support_jaccard_v11_v16=_support_jaccard(v11.selected_code_indices, v16.certificate.selected_code_indices),
        support_jaccard_v11_v17=_support_jaccard(v11.selected_code_indices, v17_code_indices),
        scale_support_jaccard_v11_v16=_support_jaccard(
            v11.selected_scale_group_indices, v16.certificate.selected_scale_group_indices
        ),
        scale_support_jaccard_v11_v17=_support_jaccard(v11.selected_scale_group_indices, v17_scale_indices),
        objective_gap_v16_minus_v11=v16_delta - v11_delta,
        objective_gap_v17_minus_v11=None if v17_selected_dev_cost is None else v17_selected_dev_cost - v11_delta,
    )
    return ModuleGateBRecord(
        module_name=module_name,
        case=case,
        status="ok",
        dev_binding=dev_binding,
        audit_binding=audit_binding,
        v18_decision=pre.decision,
        v18_certificate_hash=pre.certificate_hash,
        v18_reason=pre.reason,
        v17_ran_dp=v17 is not None,
        v17_frontier_counts=frontier_counts,
        profile_count=profile_count,
        timing_seconds={},
        method_comparison=comparison,
        reject_reason=None,
    )


def protocol_manifest(config: StatisticsGateBConfig | None = None) -> dict[str, Any]:
    cfg = StatisticsGateBConfig(enforce_code_output_root=False) if config is None else config
    payload: dict[str, Any] = {
        "runner_version": RUNNER_VERSION,
        "model": MODEL_NAME,
        "quantization_backbone": QUANTIZATION_BACKBONE,
        "block_index": BLOCK_INDEX,
        "module_universe": MODULE_UNIVERSE,
        "anchor_model_dir": str(cfg.anchor_model_dir.resolve()),
        "fp_model_dir": str(cfg.fp_model_dir.resolve()),
        "construction_manifest": str(cfg.manifest_path.resolve()),
        "construction_file_sha256": EXPECTED_CONSTRUCTION_FILE_SHA256,
        "construction_tensor_sha256": EXPECTED_CONSTRUCTION_TENSOR_SHA256,
        "construction_shape": EXPECTED_CONSTRUCTION_SHAPE,
        "construction_segments": CONSTRUCTION_SEGMENTS,
        "construction_split": {
            "development_fold_ids": CONSTRUCTION_DEV_FOLD_IDS,
            "audit_fold_ids": CONSTRUCTION_AUDIT_FOLD_IDS,
            "contract": "row0,row1 -> independent DEV accumulator; row2 -> independent AUDIT accumulator; no fold mixing",
        },
        "calibration_sequence_length": CALIBRATION_SEQUENCE_LENGTH,
        "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
        "full_model_replays": 0,
        "routing_limits": dataclasses.asdict(ROUTING_LIMITS),
        "audit_epsilon": AUDIT_EPSILON,
        "v16_adapter_version": V16_ADAPTER_VERSION,
        "v17_adapter_version": V17_ADAPTER_VERSION,
        "v17_core_version": V17_CORE_VERSION,
        "v18_precertificate_version": V18_PRECERTIFICATE_VERSION,
        "v18_subgradient_steps": V18_SUBGRADIENT_STEPS,
        "v17_frontier_cap": V17_FRONTIER_CAP,
        "physical_gpu": cfg.physical_gpu,
        "logical_cuda_device": cfg.logical_cuda_device,
        "cuda_touch_policy": "default and --preflight-only are CPU-only; CUDA is reachable only with explicit --cuda",
        "artifact_policy": {
            "hard_materialize_or_apply_qparams": False,
            "replay_after_patch": False,
            "write_checkpoint": False,
            "candidate_checkpoint_bytes": 0,
            "temporary_checkpoint_bytes": 0,
        },
        "method_records": ("v11_dev_sequential", "v16_dev_joint", "v17_twofold_fold_audited"),
    }
    return {**payload, "protocol_manifest_hash": _sha256_json(payload)}


def validate_protocol_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest["model"] != MODEL_NAME or manifest["quantization_backbone"] != QUANTIZATION_BACKBONE:
        raise ValueError("model identity drifted")
    if manifest["physical_gpu"] != PHYSICAL_GPU or manifest["logical_cuda_device"] != LOGICAL_CUDA_DEVICE:
        raise ValueError("CUDA device binding drifted")
    if tuple(manifest["module_universe"]) != MODULE_UNIVERSE:
        raise ValueError("module universe drifted")
    if manifest["full_forward_backward_passes"] != FULL_FORWARD_BACKWARD_PASSES:
        raise ValueError("Gate-B must remain exactly three F/B passes")
    if manifest["full_model_replays"] != 0:
        raise ValueError("statistics Gate-B must not replay a patched model")
    if manifest["artifact_policy"]["candidate_checkpoint_bytes"] != 0:
        raise ValueError("candidate checkpoints are forbidden")
    if manifest["artifact_policy"]["temporary_checkpoint_bytes"] != 0:
        raise ValueError("temporary checkpoints are forbidden")
    if manifest["artifact_policy"]["hard_materialize_or_apply_qparams"] is not False:
        raise ValueError("statistics Gate-B must not hard-materialize qparams")


def source_manifest() -> dict[str, str]:
    here = Path(__file__).resolve()
    related = {
        "runner": here,
        "test": here.parent / "tests" / "test_run_pcqr_v17_statistics_gate_b.py",
        "v11_statistics": here.with_name("pcqr_v11_streaming_statistics.py"),
        "v16_adapter": here.with_name("pcqr_v16_v11_adapter.py"),
        "v17_adapter": here.with_name("pcqr_v17_v11_fold_adapter.py"),
        "v17_core": here.with_name("pcqr_v17_fold_certified_projection.py"),
        "v18_precertificate": here.with_name("pcqr_v18_fold_dominance_precertificate.py"),
        "v11_runner_reference": here.with_name("run_pcqr_v11_block28_pilot.py"),
        "v102_loader_reference": here.with_name("run_pcqr_v102_single_module.py"),
    }
    return {name: sha256_file(path) if path.is_file() else "missing" for name, path in related.items()}


def source_manifest_hash() -> str:
    return _sha256_json(source_manifest())


def model_manifest_hash(config: StatisticsGateBConfig) -> str:
    payload = {
        "model": MODEL_NAME,
        "quantization_backbone": QUANTIZATION_BACKBONE,
        "anchor_model_dir": str(config.anchor_model_dir),
        "fp_model_dir": str(config.fp_model_dir),
    }
    return _sha256_json(payload)


def construction_manifest_hash(config: StatisticsGateBConfig) -> str:
    payload = {
        "manifest_path": str(config.manifest_path),
        "segments": CONSTRUCTION_SEGMENTS,
        "file_sha256": EXPECTED_CONSTRUCTION_FILE_SHA256,
        "tensor_sha256": EXPECTED_CONSTRUCTION_TENSOR_SHA256,
        "shape": EXPECTED_CONSTRUCTION_SHAPE,
        "split": (CONSTRUCTION_DEV_FOLD_IDS, CONSTRUCTION_AUDIT_FOLD_IDS),
    }
    return _sha256_json(payload)


def _prepare_output_dir(output_dir: Path, config: StatisticsGateBConfig) -> None:
    resolved = output_dir.resolve()
    code_root = (Path.cwd() / "code").resolve()
    if config.enforce_code_output_root and code_root not in (resolved, *resolved.parents):
        raise ValueError("output_dir must be under code/ unless enforce_code_output_root=False")
    resolved.mkdir(parents=False, exist_ok=False)


def _write_json_exclusive(path: Path, payload: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
        handle.write("\n")


def _load_formal_protocol(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("formal protocol root must be a JSON object")
    if payload.get("runner_protocol_manifest_hash") != protocol_manifest()["protocol_manifest_hash"]:
        raise ValueError("formal protocol runner manifest hash does not match the current runner")
    if payload.get("source_manifest_hash") != source_manifest_hash():
        raise ValueError("formal protocol source manifest hash does not match current sources")
    if payload.get("source_manifest") != source_manifest():
        raise ValueError("formal protocol source manifest does not match current sources")
    return payload


def run_cpu_preflight(
    config: StatisticsGateBConfig | None = None,
    output_dir: Path | None = None,
) -> StatisticsGateBResult:
    cfg = StatisticsGateBConfig(enforce_code_output_root=False) if config is None else config
    started = time.perf_counter()
    if output_dir is not None:
        _prepare_output_dir(output_dir, cfg)
    manifest = protocol_manifest(cfg)
    validate_protocol_manifest(manifest)
    records = (
        _record_module(MODULE_UNIVERSE[0], "certified_skip_from_real_statistics"),
        _record_module(MODULE_UNIVERSE[1], "survivor_runs_v17"),
        _record_module(MODULE_UNIVERSE[2], "mgda_rejected"),
    )
    accumulator_bytes = sum(
        int(record.dev_binding.statistics_summary["accumulator_bytes"])
        + int(record.audit_binding.statistics_summary["accumulator_bytes"])
        for record in records
    )
    counters = GateBCostCounters(
        wall_seconds=time.perf_counter() - started,
        cpu_rss_bytes=_rss_bytes(),
        cuda_allocated_peak_bytes=0,
        cuda_reserved_peak_bytes=0,
        full_forward_backward_passes=0,
        full_model_replays=0,
        candidate_checkpoint_bytes=0,
        temporary_checkpoint_bytes=0,
        hard_materialized_patch_bytes=0,
        accumulator_bytes=accumulator_bytes,
        result_json_bytes=0,
    )
    unsigned = StatisticsGateBResult(
        runner_version=RUNNER_VERSION,
        mode="cpu_synthetic_preflight",
        protocol_manifest=manifest,
        source_manifest_hash=source_manifest_hash(),
        model_manifest_hash=model_manifest_hash(cfg),
        construction_manifest_hash=construction_manifest_hash(cfg),
        module_order=MODULE_UNIVERSE,
        module_records=records,
        cost_counters=counters,
        status="pass",
    )
    result = dataclasses.replace(
        unsigned,
        cost_counters=dataclasses.replace(counters, result_json_bytes=len(_json_bytes(unsigned))),
    )
    if output_dir is not None:
        _write_json_exclusive(output_dir / "preflight_result.json", dataclasses.asdict(result))
    return result


def enforce_cuda_environment(config: StatisticsGateBConfig) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != config.physical_gpu or "," in (visible or ""):
        raise RuntimeError(f"Gate-B requires CUDA_VISIBLE_DEVICES exactly {config.physical_gpu!r}; got {visible!r}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Gate-B requires exactly one visible CUDA device")
    if torch.device(config.logical_cuda_device).index != 0:
        raise RuntimeError("Gate-B logical CUDA device must be cuda:0")


class CUDATwoFoldStatisticsCollector:
    def __init__(
        self,
        *,
        states: Mapping[str, SliceState],
        fp_weights: Mapping[str, torch.Tensor],
    ) -> None:
        self.states = dict(states)
        self.fp_weights = dict(fp_weights)
        self.dev_accumulators = {name: FoldStreamingRouteAccumulator.create(state) for name, state in states.items()}
        self.audit_accumulators = {name: FoldStreamingRouteAccumulator.create(state) for name, state in states.items()}
        self.active_split: Literal["development", "audit"] | None = None
        self.temporary_x_cache_peak_bytes = 0

    def set_active_split(self, row_index: int) -> None:
        if row_index in (0, 1):
            self.active_split = "development"
        elif row_index == 2:
            self.active_split = "audit"
        else:
            raise ValueError("Gate-B construction row index must be 0, 1, or 2")

    def _accumulator(self, module_name: str) -> FoldStreamingRouteAccumulator:
        if self.active_split == "development":
            return self.dev_accumulators[module_name]
        if self.active_split == "audit":
            return self.audit_accumulators[module_name]
        raise RuntimeError("active construction split was not set before module hook")

    def add_forward_fold(self, module_name: str, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        state = self.states[module_name]
        x_flat = x.detach().reshape(-1, x.shape[-1]).float()
        y_float = x_flat.to(self.fp_weights[module_name].device) @ self.fp_weights[module_name].float().t()
        self._accumulator(module_name).add_reconstruction_fold(
            state,
            x=x_flat.to(state.current.hard_weight.device),
            y_float=y_float.to(state.current.hard_weight.device),
        )
        return x_flat.detach(), int(x_flat.shape[0])

    def add_backward_fold(self, module_name: str, terminal_weight_grad: torch.Tensor, token_count: int) -> None:
        self._accumulator(module_name).add_terminal_fold(
            self.states[module_name],
            terminal_weight_grad=terminal_weight_grad.to(self.states[module_name].current.hard_weight.device),
            token_count=token_count,
        )

    def assert_fold_counts(self, *, completed_rows: int) -> None:
        expected_dev = min(completed_rows, 2)
        expected_audit = 1 if completed_rows >= 3 else 0
        for module_name in self.states:
            dev = self.dev_accumulators[module_name]
            audit = self.audit_accumulators[module_name]
            if dev.reconstruction_folds != expected_dev or dev.terminal_folds != expected_dev:
                raise RuntimeError(f"{module_name} development fold count mismatch")
            if audit.reconstruction_folds != expected_audit or audit.terminal_folds != expected_audit:
                raise RuntimeError(f"{module_name} audit fold count mismatch")
            if dev.reconstruction_fold_tokens != dev.terminal_fold_tokens:
                raise RuntimeError(f"{module_name} development token counts differ")
            if audit.reconstruction_fold_tokens != audit.terminal_fold_tokens:
                raise RuntimeError(f"{module_name} audit token counts differ")


def _binding_from_real_accumulator(
    *,
    split: str,
    fold_ids: tuple[str, ...],
    row_tensor_hashes: tuple[tuple[str, Mapping[str, str]], ...],
    accumulator: FoldStreamingRouteAccumulator,
    state: SliceState,
    metric: ArrowheadPullbackMetric,
    mgda: MGDAResult,
) -> FoldStatisticsBinding:
    return FoldStatisticsBinding(
        split=split,
        fold_ids=fold_ids,
        row_tensor_hashes=row_tensor_hashes,
        statistics_contract=f"{STATISTICS_ACCUMULATION_CONTRACT}:terminal_fold_{TERMINAL_REDUCTION}",
        statistics_hash=accumulator.statistics_hash(),
        statistics_summary=accumulator.summary(),
        metric_hash=_tensor_list_hash(metric.d, metric.c, metric.a),
        mgda_hash=_mgda_hash(mgda),
        mgda_accepted=bool(mgda.accepted),
        mgda_common_descent=bool(mgda.common_descent),
        mgda_reason=mgda.reason,
    )


def _real_module_record(
    *,
    module_name: str,
    state: SliceState,
    dev_accumulator: FoldStreamingRouteAccumulator,
    audit_accumulator: FoldStreamingRouteAccumulator,
    row_hashes: Mapping[str, Mapping[str, str]],
) -> ModuleGateBRecord:
    dev_metric, dev_mgda = _metric_and_mgda(state, dev_accumulator)
    audit_metric, audit_mgda = _metric_and_mgda(state, audit_accumulator)
    dev_binding = _binding_from_real_accumulator(
        split="development",
        fold_ids=CONSTRUCTION_DEV_FOLD_IDS,
        row_tensor_hashes=tuple((fold_id, row_hashes[fold_id]) for fold_id in CONSTRUCTION_DEV_FOLD_IDS),
        accumulator=dev_accumulator,
        state=state,
        metric=dev_metric,
        mgda=dev_mgda,
    )
    audit_binding = _binding_from_real_accumulator(
        split="audit",
        fold_ids=CONSTRUCTION_AUDIT_FOLD_IDS,
        row_tensor_hashes=tuple((fold_id, row_hashes[fold_id]) for fold_id in CONSTRUCTION_AUDIT_FOLD_IDS),
        accumulator=audit_accumulator,
        state=state,
        metric=audit_metric,
        mgda=audit_mgda,
    )
    if not (dev_mgda.accepted and dev_mgda.common_descent and audit_mgda.accepted and audit_mgda.common_descent):
        return ModuleGateBRecord(
            module_name=module_name,
            case="real_statistics_gate_b",
            status="mgda_rejected",
            dev_binding=dev_binding,
            audit_binding=audit_binding,
            v18_decision=None,
            v18_certificate_hash=None,
            v18_reason=None,
            v17_ran_dp=False,
            v17_frontier_counts=(),
            profile_count=0,
            timing_seconds={},
            method_comparison=MethodComparison(
                v11_dev_route_hash=None,
                v11_dev_routable=None,
                v11_dev_objective_delta=None,
                v16_dev_joint_hash=None,
                v16_improvement_over_v11_incumbent=None,
                v17_certificate_hash=None,
                v17_status=None,
                v17_selected_dev_cost=None,
                v17_incumbent_dev_cost=None,
                v17_audit_gap_to_incumbent=None,
                support_jaccard_v11_v16=None,
                support_jaccard_v11_v17=None,
                scale_support_jaccard_v11_v16=None,
                scale_support_jaccard_v11_v17=None,
                objective_gap_v16_minus_v11=None,
                objective_gap_v17_minus_v11=None,
            ),
            reject_reason=f"MGDA rejected: dev={dev_mgda.reason}; audit={audit_mgda.reason}",
        )
    routing_started = time.perf_counter()
    timing_seconds: dict[str, float] = {}
    stage_started = time.perf_counter()
    v11 = dev_accumulator.route(
        module_name=module_name,
        state=state,
        limits=ROUTING_LIMITS,
        damping=DAMPING,
        terminal_reduction=TERMINAL_REDUCTION,
        abs_norm_eps=ABS_NORM_EPS,
        rel_norm_eps=REL_NORM_EPS,
    )
    validate_streaming_route_certificate(
        module_name=module_name,
        state=state,
        accumulator=dev_accumulator,
        certificate=v11,
        terminal_reduction=TERMINAL_REDUCTION,
    )
    timing_seconds["v11_dev_sequential"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    v16 = solve_v11_with_v16_joint_projection(
        module_name=module_name,
        state=state,
        mgda=dev_mgda,
        metric=dev_metric,
        limits=ROUTING_LIMITS,
        statistics_reduction_contract=dev_binding.statistics_contract,
        routing_statistics_hash=dev_binding.statistics_hash,
    )
    timing_seconds["v16_dev_joint"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    groups, *_ = construct_v17_groups_from_v11_twofold(
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=ROUTING_LIMITS,
        dev_statistics_contract=dev_binding.statistics_contract,
        audit_statistics_contract=audit_binding.statistics_contract,
        dev_statistics_hash=dev_binding.statistics_hash,
        audit_statistics_hash=audit_binding.statistics_hash,
        dev_fold_ids=dev_binding.fold_ids,
        audit_fold_ids=audit_binding.fold_ids,
    )
    timing_seconds["v17_local_menu_construction"] = time.perf_counter() - stage_started
    code_budget, scale_budget = _budgets(state, ROUTING_LIMITS)
    stage_started = time.perf_counter()
    pre = solve_fold_dominance_precertificate(
        groups,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_epsilon=AUDIT_EPSILON,
        subgradient_steps=V18_SUBGRADIENT_STEPS,
    )
    validate_fold_dominance_precertificate(pre, groups)
    comparison_tolerance = 2e-6 * max(
        1.0,
        abs(float(v11.surrogate_objective_delta)),
        abs(float(v16.certificate.v16_incumbent_delta)),
        abs(float(pre.incumbent_dev_cost)),
    )
    if not math.isclose(
        float(v11.surrogate_objective_delta),
        float(v16.certificate.v16_incumbent_delta),
        rel_tol=2e-6,
        abs_tol=comparison_tolerance,
    ):
        raise RuntimeError("V16 dev incumbent objective does not reproduce the V11 sequential route")
    if not math.isclose(
        float(v11.surrogate_objective_delta),
        float(pre.incumbent_dev_cost),
        rel_tol=2e-6,
        abs_tol=comparison_tolerance,
    ):
        raise RuntimeError("V17/V18 dev incumbent objective does not reproduce the V11 sequential route")
    timing_seconds["v18_precertificate_and_validation"] = time.perf_counter() - stage_started
    v17: V17V11FoldAdapterResult | None = None
    if pre.decision == "survivor":
        stage_started = time.perf_counter()
        v17 = solve_v11_with_v17_twofold_projection(
            module_name=module_name,
            state=state,
            dev_mgda=dev_mgda,
            audit_mgda=audit_mgda,
            dev_metric=dev_metric,
            audit_metric=audit_metric,
            limits=ROUTING_LIMITS,
            dev_statistics_contract=dev_binding.statistics_contract,
            audit_statistics_contract=audit_binding.statistics_contract,
            dev_statistics_hash=dev_binding.statistics_hash,
            audit_statistics_hash=audit_binding.statistics_hash,
            dev_fold_ids=dev_binding.fold_ids,
            audit_fold_ids=audit_binding.fold_ids,
            audit_epsilon=AUDIT_EPSILON,
            max_frontier_states=V17_FRONTIER_CAP,
        )
        validate_fold_certificate(v17.fold_certificate, v17.groups)
        validate_v17_v11_fold_adapter_certificate(
            v17.certificate,
            module_name=module_name,
            state=state,
            dev_mgda=dev_mgda,
            audit_mgda=audit_mgda,
            dev_metric=dev_metric,
            audit_metric=audit_metric,
            limits=ROUTING_LIMITS,
            dev_statistics_contract=dev_binding.statistics_contract,
            audit_statistics_contract=audit_binding.statistics_contract,
            dev_statistics_hash=dev_binding.statistics_hash,
            audit_statistics_hash=audit_binding.statistics_hash,
            dev_fold_ids=dev_binding.fold_ids,
            audit_fold_ids=audit_binding.fold_ids,
            audit_epsilon=AUDIT_EPSILON,
            max_frontier_states=V17_FRONTIER_CAP,
        )
        timing_seconds["v17_exact_dp_adapter_and_validation"] = time.perf_counter() - stage_started
    else:
        timing_seconds["v17_exact_dp_adapter_and_validation"] = 0.0
    timing_seconds["total_module_routing"] = time.perf_counter() - routing_started
    v17_code_indices: tuple[int, ...] = tuple(v11.selected_code_indices)
    v17_scale_indices: tuple[int, ...] = tuple(v11.selected_scale_group_indices)
    v17_hash: str | None = None
    v17_status: str | None = "certified_skip_incumbent"
    v17_selected_dev_cost: float | None = pre.incumbent_dev_cost
    v17_audit_gap: float | None = 0.0
    frontier_counts: tuple[int, ...] = ()
    if v17 is not None:
        v17_code_indices = tuple(v17.certificate.selected_code_indices)
        v17_scale_indices = tuple(v17.certificate.selected_scale_group_indices)
        v17_hash = v17.certificate.certificate_hash
        v17_status = v17.fold_certificate.status
        v17_selected_dev_cost = float(v17.fold_certificate.selected.dev_cost)
        v17_audit_gap = float(v17.fold_certificate.audit_gap_to_incumbent)
        frontier_counts = v17.fold_certificate.frontier_counts
    return ModuleGateBRecord(
        module_name=module_name,
        case="real_statistics_gate_b",
        status="ok",
        dev_binding=dev_binding,
        audit_binding=audit_binding,
        v18_decision=pre.decision,
        v18_certificate_hash=pre.certificate_hash,
        v18_reason=pre.reason,
        v17_ran_dp=v17 is not None,
        v17_frontier_counts=frontier_counts,
        profile_count=pre.total_option_count,
        timing_seconds=timing_seconds,
        method_comparison=MethodComparison(
            v11_dev_route_hash=v11.certificate_hash,
            v11_dev_routable=v11.routable,
            v11_dev_objective_delta=float(v11.surrogate_objective_delta),
            v16_dev_joint_hash=v16.certificate.certificate_hash,
            v16_improvement_over_v11_incumbent=float(v16.certificate.v16_joint_improvement_over_incumbent),
            v17_certificate_hash=v17_hash,
            v17_status=v17_status,
            v17_selected_dev_cost=v17_selected_dev_cost,
            v17_incumbent_dev_cost=pre.incumbent_dev_cost,
            v17_audit_gap_to_incumbent=v17_audit_gap,
            support_jaccard_v11_v16=_support_jaccard(v11.selected_code_indices, v16.certificate.selected_code_indices),
            support_jaccard_v11_v17=_support_jaccard(v11.selected_code_indices, v17_code_indices),
            scale_support_jaccard_v11_v16=_support_jaccard(
                v11.selected_scale_group_indices, v16.certificate.selected_scale_group_indices
            ),
            scale_support_jaccard_v11_v17=_support_jaccard(
                v11.selected_scale_group_indices, v17_scale_indices
            ),
            objective_gap_v16_minus_v11=float(v16.certificate.surrogate_objective_delta - v11.surrogate_objective_delta),
            objective_gap_v17_minus_v11=None
            if v17_selected_dev_cost is None
            else float(v17_selected_dev_cost - v11.surrogate_objective_delta),
        ),
        reject_reason=None,
    )


def run_cuda_statistics_gate_b(
    config: StatisticsGateBConfig,
    output_dir: Path,
    *,
    protocol_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    _prepare_output_dir(output_dir, config)
    protocol_file_sha256 = sha256_file(protocol_path)
    counts = {
        "full_forward_backward_passes": 0,
        "baseline_forward": 0,
        "backward": 0,
        "full_model_replays": 0,
        "hard_materializations": 0,
        "candidate_checkpoints": 0,
        "temporary_checkpoints": 0,
    }
    try:
        import torch.nn.functional as F
        from research_propagation.select_counterfactual_blocks import load_checkpoint  # type: ignore[import-untyped]

        formal_protocol = _load_formal_protocol(protocol_path)
        manifest = protocol_manifest(config)
        validate_protocol_manifest(manifest)
        enforce_cuda_environment(config)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        construction_manifest = _construction_manifest(config.manifest_path)
        construction = _load_construction_tensor(construction_manifest["construction"])
        anchor_index = load_index(config.anchor_model_dir)
        fp_index = load_index(config.fp_model_dir)
        model_identity = model_disk_identity(config, anchor_index, fp_index)  # type: ignore[arg-type]
        construction_identity = construction_disk_identity(config)  # type: ignore[arg-type]
        if model_identity["model_disk_identity_hash"] != formal_protocol.get("model_disk_identity_hash"):
            raise ValueError("formal protocol model disk identity hash mismatch")
        if construction_identity["construction_disk_identity_hash"] != formal_protocol.get(
            "construction_disk_identity_hash"
        ):
            raise ValueError("formal protocol construction disk identity hash mismatch")
        model, _ = load_checkpoint(
            str(config.anchor_model_dir),
            loader="transformers",
            dtype=torch.bfloat16,
            device=torch.device(LOGICAL_CUDA_DEVICE),
            gptq_backend="torch",
        )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = {name: model.get_submodule(name) for name in MODULE_UNIVERSE}
        states = {name: _load_module_state(module) for name, module in modules.items()}
        fp_weights = {name: _load_fp_weight(config, fp_index, name) for name in MODULE_UNIVERSE}
        collector = CUDATwoFoldStatisticsCollector(states=states, fp_weights=fp_weights)
        handles = []

        def make_hook(module_name: str) -> Any:
            def hook(_module: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                x_gpu = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                retained_x, token_count = collector.add_forward_fold(module_name, x_gpu)
                if not output.requires_grad:
                    output.requires_grad_(True)

                def backward(gradient: torch.Tensor) -> torch.Tensor:
                    grad_gpu = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                    terminal_weight_grad = grad_gpu.t() @ retained_x.to(grad_gpu.device)
                    collector.add_backward_fold(module_name, terminal_weight_grad, token_count)
                    return gradient

                output.register_hook(backward)

            return hook

        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        try:
            for row_index, row in enumerate(construction):
                collector.set_active_split(row_index)
                ids = row.reshape(1, -1).to(LOGICAL_CUDA_DEVICE)
                logits = model(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
                counts["baseline_forward"] += 1
                loss.backward()
                counts["backward"] += 1
                collector.assert_fold_counts(completed_rows=counts["backward"])
        finally:
            for handle in handles:
                handle.remove()
        counts["full_forward_backward_passes"] = counts["backward"]
        if counts["full_forward_backward_passes"] != FULL_FORWARD_BACKWARD_PASSES:
            raise RuntimeError("Gate-B must execute exactly three construction forward/backward passes")
        row_hashes = {
            fold_id: {
                "input_ids_hash": tensor_sha256(construction[index].detach().cpu()),
                "input_ids_shape": str(tuple(construction[index].shape)),
            }
            for index, fold_id in enumerate((*CONSTRUCTION_DEV_FOLD_IDS, *CONSTRUCTION_AUDIT_FOLD_IDS))
        }
        module_records = tuple(
            _real_module_record(
                module_name=name,
                state=states[name],
                dev_accumulator=collector.dev_accumulators[name],
                audit_accumulator=collector.audit_accumulators[name],
                row_hashes=row_hashes,
            )
            for name in MODULE_UNIVERSE
        )
        accumulator_bytes = sum(
            int(record.dev_binding.statistics_summary["accumulator_bytes"])
            + int(record.audit_binding.statistics_summary["accumulator_bytes"])
            for record in module_records
        )
        result = {
            "runner_version": RUNNER_VERSION,
            "mode": "cuda_statistics_gate_b",
            "status": "pass",
            "formal_protocol_path": str(protocol_path.resolve()),
            "protocol_file_sha256": protocol_file_sha256,
            "protocol_manifest": manifest,
            "source_manifest": source_manifest(),
            "source_manifest_hash": source_manifest_hash(),
            "model_manifest_hash": model_identity["model_disk_identity_hash"],
            "model_disk_identity": model_identity,
            "construction_manifest_hash": construction_identity["construction_disk_identity_hash"],
            "construction_disk_identity": construction_identity,
            "module_records": tuple(dataclasses.asdict(record) for record in module_records),
            "module_records_hash": _sha256_json(tuple(dataclasses.asdict(record) for record in module_records)),
            "counts": counts,
            "cost_counters": {
                "wall_seconds": time.perf_counter() - started,
                "cpu_rss_bytes": _rss_bytes(),
                "cuda_allocated_peak_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                "cuda_reserved_peak_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
                "full_forward_backward_passes": counts["full_forward_backward_passes"],
                "full_model_replays": 0,
                "candidate_checkpoint_bytes": 0,
                "temporary_checkpoint_bytes": 0,
                "hard_materialized_patch_bytes": 0,
                "accumulator_bytes": accumulator_bytes,
            },
            "artifact_bytes": {
                "candidate_checkpoint": 0,
                "temporary_checkpoint": 0,
                "hard_materialized_patch": 0,
            },
            "wall_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        }
    except Exception as exc:
        result = {
            "runner_version": RUNNER_VERSION,
            "mode": "cuda_statistics_gate_b_protocol_guard",
            "status": "hard_fail",
            "failure": repr(exc),
            "formal_protocol_path": str(protocol_path.resolve()),
            "protocol_file_sha256": protocol_file_sha256,
            "protocol_manifest": protocol_manifest(config),
            "artifact_bytes": {
                "candidate_checkpoint": 0,
                "temporary_checkpoint": 0,
                "hard_materialized_patch": 0,
            },
            "wall_seconds": time.perf_counter() - started,
        }
    result["selfhash"] = _sha256_json({key: value for key, value in result.items() if key != "selfhash"})
    _write_json_exclusive(output_dir / "result.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--preflight-only", action="store_true", help="run CPU synthetic preflight only")
    parser.add_argument("--cuda", action="store_true", help="enter the explicit CUDA protocol guard")
    parser.add_argument("--protocol", type=Path, default=None, help="frozen formal protocol JSON (required by --cuda)")
    args = parser.parse_args(argv)
    config = StatisticsGateBConfig()
    if args.cuda:
        if args.output_dir is None:
            raise ValueError("--cuda requires --output-dir")
        if args.protocol is None:
            raise ValueError("--cuda requires --protocol")
        cuda_result = run_cuda_statistics_gate_b(config, args.output_dir, protocol_path=args.protocol)
        print(json.dumps({"status": cuda_result["status"], "mode": cuda_result["mode"]}, sort_keys=True))
        return 0
    preflight_result = run_cpu_preflight(config if args.output_dir is not None else None, args.output_dir)
    print(json.dumps({"status": preflight_result.status, "mode": preflight_result.mode}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
