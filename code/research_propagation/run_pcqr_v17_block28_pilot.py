#!/usr/bin/env python3
"""AIR-PCQR V17 block-28 runner preflight.

This file intentionally starts with a CPU-only synthetic preflight.  It locks
the real-run protocol before any CUDA model loading is added:

* construction rows 0 and 1 are merged into the development fold;
* construction row 2 is kept as a disjoint audit fold;
* every module owns separate dev/audit fold-streaming accumulators;
* V17 calls the fold-audited V11 adapter and records fold identities/hashes;
* frontier hard-cap fallback returns the incumbent and is never labelled as an
  approximate optimum.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import resource
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import RoutingLimits  # type: ignore[import-untyped]
from research_propagation.pcqr_v11_streaming_statistics import (  # type: ignore[import-untyped]
    STATISTICS_ACCUMULATION_CONTRACT,
    FoldStreamingRouteAccumulator,
)
from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    VERSION as V17_CORE_VERSION,
    validate_fold_certificate,
)
from research_propagation.pcqr_v17_v11_fold_adapter import (  # type: ignore[import-untyped]
    ADAPTER_VERSION as V17_ADAPTER_VERSION,
    V17V11FoldAdapterResult,
    solve_v11_with_v17_twofold_projection,
    validate_v17_v11_fold_adapter_certificate,
)


RUNNER_VERSION = "air_pcqr_v17_block28_pilot_runner_v1"
MODEL_NAME = "Qwen3-4B-Instruct-2507"
QUANTIZATION_BACKBONE = "AutoRound-W3-G128"
PHYSICAL_GPU = "2"
LOGICAL_CUDA_DEVICE = "cuda:0"
BLOCK_INDEX = 28
CONSTRUCTION_DEV_FOLD_IDS = ("construction_row_0", "construction_row_1")
CONSTRUCTION_AUDIT_FOLD_IDS = ("construction_row_2",)
TERMINAL_REDUCTION = "mean"
AUDIT_EPSILON = 0.0
SYNTHETIC_FRONTIER_CAP = 1_000
SYNTHETIC_CAP_PROBE_FRONTIER_CAP = 1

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

SYNTHETIC_CASE_MODULES = MODULE_UNIVERSE[:2]
SYNTHETIC_ROUTING_LIMITS = RoutingLimits(
    max_code_flips=2,
    max_flip_fraction=1.0,
    max_scale_groups=1,
    max_scale_fraction=1.0,
    max_abs_log_scale_step=1.0,
    scale_alpha=1.0,
)


@dataclass(frozen=True)
class PilotConfig:
    physical_gpu: str = PHYSICAL_GPU
    logical_cuda_device: str = LOGICAL_CUDA_DEVICE
    enforce_code_output_root: bool = True

    def __post_init__(self) -> None:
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
class FoldBinding:
    split: str
    fold_ids: tuple[str, ...]
    row_tensor_hashes: tuple[tuple[str, Mapping[str, str]], ...]
    statistics_contract: str
    statistics_hash: str
    accumulator_summary: Mapping[str, Any]


@dataclass(frozen=True)
class ModulePreflightRecord:
    module_name: str
    case: str
    fold_bindings: tuple[FoldBinding, FoldBinding]
    adapter_version: str
    core_version: str
    certificate_hash: str
    fold_certificate_hash: str
    fold_status: str
    fallback_reason: str | None
    selected_dev_cost: float
    incumbent_dev_cost: float
    selected_audit_cost: float
    incumbent_audit_cost: float
    audit_gap_to_incumbent: float
    frontier_counts: tuple[int, ...]
    max_frontier_states: int
    total_option_count: int
    selected_code_indices: tuple[int, ...]
    selected_scale_group_indices: tuple[int, ...]


@dataclass(frozen=True)
class PilotCostCounters:
    cpu_rss_bytes: int
    cuda_allocated_peak_bytes: int
    cuda_reserved_peak_bytes: int
    wall_seconds: float
    measured_full_forward_backward_passes: int
    measured_full_model_replays: int
    candidate_checkpoint_bytes: int
    temporary_checkpoint_bytes: int
    accumulator_bytes: int
    result_json_bytes: int


@dataclass(frozen=True)
class PilotPreflightResult:
    runner_version: str
    mode: str
    protocol_manifest: Mapping[str, Any]
    source_manifest_hash: str
    module_order: tuple[str, ...]
    module_records: tuple[ModulePreflightRecord, ...]
    cap_probe: ModulePreflightRecord
    cost_counters: PilotCostCounters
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


def _mgda(direction: torch.Tensor, *, reason: str) -> MGDAResult:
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


def _strict_dev_metric() -> ArrowheadPullbackMetric:
    return ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.0, 0.0], [-0.9, 0.0]]], dtype=torch.float32),
        a=torch.tensor([[1.0, 1.0]], dtype=torch.float32),
        group_size=2,
    )


def _safe_audit_metric() -> ArrowheadPullbackMetric:
    return _strict_dev_metric()


def _harmful_audit_metric() -> ArrowheadPullbackMetric:
    return ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.0, 0.0], [4.0, 0.0]]], dtype=torch.float32),
        a=torch.tensor([[1.0, 20.0]], dtype=torch.float32),
        group_size=2,
    )


def _strict_direction() -> torch.Tensor:
    return torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.2], dtype=torch.float32)


def _zero_direction() -> torch.Tensor:
    return torch.zeros(6, dtype=torch.float32)


def _build_fold_accumulators(
    state: SliceState,
) -> tuple[FoldStreamingRouteAccumulator, FoldStreamingRouteAccumulator, tuple[SyntheticConstructionRow, ...]]:
    rows = _synthetic_construction_rows()
    by_fold = {row.fold_id: row for row in rows}
    dev_accumulator = FoldStreamingRouteAccumulator.create(state)
    audit_accumulator = FoldStreamingRouteAccumulator.create(state)
    for fold_id in CONSTRUCTION_DEV_FOLD_IDS:
        row = by_fold[fold_id]
        dev_accumulator.add_reconstruction_fold(state, x=row.x, y_float=row.y_float)
        dev_accumulator.add_terminal_fold(
            state,
            terminal_weight_grad=row.terminal_weight_grad,
            token_count=int(row.x.shape[0]),
        )
    for fold_id in CONSTRUCTION_AUDIT_FOLD_IDS:
        row = by_fold[fold_id]
        audit_accumulator.add_reconstruction_fold(state, x=row.x, y_float=row.y_float)
        audit_accumulator.add_terminal_fold(
            state,
            terminal_weight_grad=row.terminal_weight_grad,
            token_count=int(row.x.shape[0]),
        )
    return dev_accumulator, audit_accumulator, rows


def _binding(
    *,
    split: str,
    fold_ids: tuple[str, ...],
    rows: Sequence[SyntheticConstructionRow],
    accumulator: FoldStreamingRouteAccumulator,
) -> FoldBinding:
    by_fold = {row.fold_id: row for row in rows}
    return FoldBinding(
        split=split,
        fold_ids=fold_ids,
        row_tensor_hashes=tuple((fold_id, by_fold[fold_id].hashes()) for fold_id in fold_ids),
        statistics_contract=f"{STATISTICS_ACCUMULATION_CONTRACT}:terminal_fold_{TERMINAL_REDUCTION}",
        statistics_hash=accumulator.statistics_hash(),
        accumulator_summary=accumulator.summary(),
    )


def _solve_module_case(
    *,
    module_name: str,
    case: str,
    audit_metric: ArrowheadPullbackMetric,
    audit_direction: torch.Tensor,
    max_frontier_states: int,
) -> ModulePreflightRecord:
    state = _state()
    dev_accumulator, audit_accumulator, rows = _build_fold_accumulators(state)
    dev_binding = _binding(
        split="development",
        fold_ids=CONSTRUCTION_DEV_FOLD_IDS,
        rows=rows,
        accumulator=dev_accumulator,
    )
    audit_binding = _binding(
        split="audit",
        fold_ids=CONSTRUCTION_AUDIT_FOLD_IDS,
        rows=rows,
        accumulator=audit_accumulator,
    )
    result = solve_v11_with_v17_twofold_projection(
        module_name=module_name,
        state=state,
        dev_mgda=_mgda(_strict_direction(), reason=f"{case}_dev_common_descent"),
        audit_mgda=_mgda(audit_direction, reason=f"{case}_audit_common_descent"),
        dev_metric=_strict_dev_metric(),
        audit_metric=audit_metric,
        limits=SYNTHETIC_ROUTING_LIMITS,
        dev_statistics_contract=dev_binding.statistics_contract,
        audit_statistics_contract=audit_binding.statistics_contract,
        dev_statistics_hash=dev_binding.statistics_hash,
        audit_statistics_hash=audit_binding.statistics_hash,
        dev_fold_ids=dev_binding.fold_ids,
        audit_fold_ids=audit_binding.fold_ids,
        audit_epsilon=AUDIT_EPSILON,
        max_frontier_states=max_frontier_states,
    )
    _validate_adapter_result(result, module_name=module_name, state=state, dev_binding=dev_binding, audit_binding=audit_binding)
    return _record_from_result(module_name, case, result, dev_binding, audit_binding)


def _validate_adapter_result(
    result: V17V11FoldAdapterResult,
    *,
    module_name: str,
    state: SliceState,
    dev_binding: FoldBinding,
    audit_binding: FoldBinding,
) -> None:
    validate_fold_certificate(result.fold_certificate, result.groups)
    validate_v17_v11_fold_adapter_certificate(
        result.certificate,
        module_name=module_name,
        state=state,
        dev_mgda=_mgda(_strict_direction(), reason="validation_dev_common_descent"),
        audit_mgda=_mgda(
            _zero_direction() if result.fold_certificate.status == "incumbent_fallback" else _strict_direction(),
            reason="validation_audit_common_descent",
        ),
        dev_metric=_strict_dev_metric(),
        audit_metric=_harmful_audit_metric()
        if result.fold_certificate.status == "incumbent_fallback"
        else _safe_audit_metric(),
        limits=SYNTHETIC_ROUTING_LIMITS,
        dev_statistics_contract=dev_binding.statistics_contract,
        audit_statistics_contract=audit_binding.statistics_contract,
        dev_statistics_hash=dev_binding.statistics_hash,
        audit_statistics_hash=audit_binding.statistics_hash,
        dev_fold_ids=dev_binding.fold_ids,
        audit_fold_ids=audit_binding.fold_ids,
        audit_epsilon=AUDIT_EPSILON,
        max_frontier_states=result.fold_certificate.max_frontier_states,
    )


def _record_from_result(
    module_name: str,
    case: str,
    result: V17V11FoldAdapterResult,
    dev_binding: FoldBinding,
    audit_binding: FoldBinding,
) -> ModulePreflightRecord:
    fold = result.fold_certificate
    return ModulePreflightRecord(
        module_name=module_name,
        case=case,
        fold_bindings=(dev_binding, audit_binding),
        adapter_version=V17_ADAPTER_VERSION,
        core_version=V17_CORE_VERSION,
        certificate_hash=result.certificate.certificate_hash,
        fold_certificate_hash=fold.certificate_hash,
        fold_status=fold.status,
        fallback_reason=fold.fallback_reason,
        selected_dev_cost=float(fold.selected.dev_cost),
        incumbent_dev_cost=float(fold.incumbent.dev_cost),
        selected_audit_cost=float(fold.selected.audit_cost),
        incumbent_audit_cost=float(fold.incumbent.audit_cost),
        audit_gap_to_incumbent=float(fold.audit_gap_to_incumbent),
        frontier_counts=fold.frontier_counts,
        max_frontier_states=int(fold.max_frontier_states),
        total_option_count=int(fold.total_option_count),
        selected_code_indices=tuple(result.certificate.selected_code_indices),
        selected_scale_group_indices=tuple(result.certificate.selected_scale_group_indices),
    )


def protocol_manifest(config: PilotConfig | None = None) -> dict[str, Any]:
    cfg = PilotConfig(enforce_code_output_root=False) if config is None else config
    payload: dict[str, Any] = {
        "runner_version": RUNNER_VERSION,
        "adapter_version": V17_ADAPTER_VERSION,
        "core_version": V17_CORE_VERSION,
        "model_name": MODEL_NAME,
        "quantization_backbone": QUANTIZATION_BACKBONE,
        "physical_gpu": cfg.physical_gpu,
        "logical_cuda_device": cfg.logical_cuda_device,
        "block_index": BLOCK_INDEX,
        "module_universe": MODULE_UNIVERSE,
        "construction_split": {
            "development_fold_ids": CONSTRUCTION_DEV_FOLD_IDS,
            "audit_fold_ids": CONSTRUCTION_AUDIT_FOLD_IDS,
            "contract": "row0,row1 -> DEV; row2 -> AUDIT; no mixed accumulator or mixed statistics hash",
        },
        "routing_limits": dataclasses.asdict(ROUTING_LIMITS),
        "synthetic_fixture": {
            "case_modules": SYNTHETIC_CASE_MODULES,
            "routing_limits": dataclasses.asdict(SYNTHETIC_ROUTING_LIMITS),
            "scope": "CPU algebra fixture only; not the real block-28 route universe or budget",
        },
        "audit_epsilon": AUDIT_EPSILON,
        "frontier_cap_policy": (
            "exact frontier overflow returns the V10-style incumbent and must not be reported as approximate optimal"
        ),
        "checkpoint_policy": "synthetic preflight creates no candidate or temporary checkpoints",
    }
    return {**payload, "protocol_manifest_hash": _sha256_json(payload)}


def source_manifest_hash() -> str:
    return _sha256_json(
        {
            "runner_version": RUNNER_VERSION,
            "adapter_version": V17_ADAPTER_VERSION,
            "core_version": V17_CORE_VERSION,
            "entrypoint": "run_pcqr_v17_block28_pilot.py",
        }
    )


def _prepare_output_dir(output_dir: Path, config: PilotConfig) -> None:
    resolved = output_dir.resolve()
    code_root = (Path.cwd() / "code").resolve()
    if config.enforce_code_output_root and code_root not in (resolved, *resolved.parents):
        raise ValueError("output_dir must be under code/ unless enforce_code_output_root=False")
    resolved.mkdir(parents=False, exist_ok=False)


def _write_json_exclusive(path: Path, payload: object) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.write("\n")


def run_cpu_preflight(config: PilotConfig | None = None, output_dir: Path | None = None) -> PilotPreflightResult:
    cfg = PilotConfig(enforce_code_output_root=False) if config is None else config
    started = time.perf_counter()
    if output_dir is not None:
        _prepare_output_dir(output_dir, cfg)
    manifest = protocol_manifest(cfg)
    strict = _solve_module_case(
        module_name=SYNTHETIC_CASE_MODULES[0],
        case="strict_dev_improvement",
        audit_metric=_safe_audit_metric(),
        audit_direction=_strict_direction(),
        max_frontier_states=SYNTHETIC_FRONTIER_CAP,
    )
    fallback = _solve_module_case(
        module_name=SYNTHETIC_CASE_MODULES[1],
        case="audit_safe_incumbent_fallback",
        audit_metric=_harmful_audit_metric(),
        audit_direction=_zero_direction(),
        max_frontier_states=SYNTHETIC_FRONTIER_CAP,
    )
    cap_probe = _solve_module_case(
        module_name=f"{SYNTHETIC_CASE_MODULES[0]}:frontier_cap_probe",
        case="frontier_cap_incumbent_fallback",
        audit_metric=_safe_audit_metric(),
        audit_direction=_strict_direction(),
        max_frontier_states=SYNTHETIC_CAP_PROBE_FRONTIER_CAP,
    )
    records = (strict, fallback)
    if strict.fold_status != "optimal" or not strict.selected_dev_cost < strict.incumbent_dev_cost:
        raise RuntimeError("synthetic strict-improvement case did not produce a strict V17 improvement")
    if fallback.fold_status != "incumbent_fallback" or fallback.audit_gap_to_incumbent != 0.0:
        raise RuntimeError("synthetic audit-safety case did not return the incumbent")
    if cap_probe.fold_status != "frontier_cap_fallback" or cap_probe.fallback_reason != "frontier_state_hard_cap_exceeded":
        raise RuntimeError("synthetic frontier-cap probe did not use hard-cap incumbent fallback")
    accumulator_bytes = sum(
        int(binding.accumulator_summary["accumulator_bytes"])
        for record in (*records, cap_probe)
        for binding in record.fold_bindings
    )
    cost_counters = PilotCostCounters(
        cpu_rss_bytes=_rss_bytes(),
        cuda_allocated_peak_bytes=0,
        cuda_reserved_peak_bytes=0,
        wall_seconds=time.perf_counter() - started,
        measured_full_forward_backward_passes=0,
        measured_full_model_replays=0,
        candidate_checkpoint_bytes=0,
        temporary_checkpoint_bytes=0,
        accumulator_bytes=accumulator_bytes,
        result_json_bytes=0,
    )
    unsigned = PilotPreflightResult(
        runner_version=RUNNER_VERSION,
        mode="cpu_synthetic_preflight",
        protocol_manifest=manifest,
        source_manifest_hash=source_manifest_hash(),
        module_order=MODULE_UNIVERSE,
        module_records=records,
        cap_probe=cap_probe,
        cost_counters=cost_counters,
        status="pass",
    )
    measured_bytes = len(_json_bytes(unsigned))
    result = dataclasses.replace(
        unsigned,
        cost_counters=dataclasses.replace(cost_counters, result_json_bytes=measured_bytes),
    )
    if output_dir is not None:
        _write_json_exclusive(output_dir / "preflight_result.json", dataclasses.asdict(result))
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.preflight_only:
        raise RuntimeError("V17 real CUDA path is not implemented in this protocol-locking runner yet")
    result = run_cpu_preflight(output_dir=args.output_dir)
    print(json.dumps({"status": result.status, "mode": result.mode}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
