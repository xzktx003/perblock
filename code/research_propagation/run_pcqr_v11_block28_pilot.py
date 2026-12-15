#!/usr/bin/env python3
"""AIR-PCQR V11 block-28 Gate-C runner.

CPU preflight is synthetic and never touches CUDA.  The CUDA entrypoint is the
real receipt-writing path shape: it validates the frozen environment, uses the
V10.2 loader/packing helpers, restores qparams in outer ``finally``, and records
hard-fail receipts instead of falling back to a CPU success path.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    ArrowheadPullbackMetric,
    MaterializedSlice,
    SliceState,
    direct_response_sse_delta,
    tensor_sha256,
)
from research_propagation.pcqr_v11_global_plan import GlobalRoutePlan, build_global_route_plan
from research_propagation.pcqr_v11_global_transaction import (
    GlobalTransactionReceipt,
    HardGateResult,
    materialize_route_certificate,
    run_atomic_global_transaction,
    validate_global_transaction_receipt,
)
from research_propagation.pcqr_v11_module_router import BicardinalityRouteCertificate, RoutingLimits
from research_propagation.pcqr_v11_module_router import route_certificate_hash
from research_propagation.pcqr_v11_streaming_statistics import (
    FoldStreamingRouteAccumulator,
    group_arrowhead_metric_from_input_energy,
    validate_streaming_route_certificate,
)
from research_propagation.run_pcqr_v102_single_module import (
    ANCHOR_MODEL_DIR,
    EXPECTED_CONSTRUCTION_FILE_SHA256,
    EXPECTED_CONSTRUCTION_SHAPE,
    EXPECTED_CONSTRUCTION_TENSOR_SHA256,
    FP_MODEL_DIR,
    MANIFEST_PATH,
    apply_materialized_to_module,
    audit_real_packed_kernel,
    build_anchor_from_tensors,
    canonical_json_hash,
    enforce_postconditions,
    finalize_result_hash_and_artifact_bytes,
    json_artifact_nbytes,
    load_index,
    raw_qparam_hashes,
    restore_module_qparams,
    sha256_file,
    snapshot_module_qparams,
    write_json_exclusive,
    _all_shard_paths,
    _construction_manifest,
    _load_construction_tensor,
    _load_one_tensor,
    _target_weight_map,
)


RUNNER_VERSION = "air_pcqr_v11_block28_gate_c_runner_v2"
PROTOCOL_AMENDMENT = "v2_terminal_tolerance_log_1p005_and_control_diagnostics"
MODEL_NAME = "Qwen3-4B-Instruct-2507"
QUANTIZATION_BACKBONE = "AutoRound-W3-G128"
PHYSICAL_GPU = "2"
LOGICAL_CUDA_DEVICE = "cuda:0"
BLOCK_INDEX = 28
TOP_M = 2
CONSTRUCTION_SEGMENTS = (4, 5, 6)
CALIBRATION_SEQUENCE_LENGTH = 2048
TERMINAL_REDUCTION = "mean"
REQUIRE_PROJECTED_COMMON_DESCENT = True
FULL_FORWARD_BACKWARD_PASSES = 3
FULL_MODEL_REPLAY_BUDGET = 1
DAMPING = 1e-6
ABS_NORM_EPS = 1e-12
REL_NORM_EPS = 0.0
TERMINAL_TOLERANCE = 0.004987541511038968
KERNEL_AUDIT_ATOL = 2e-2
KERNEL_AUDIT_RTOL = 2e-2

MODULE_UNIVERSE = (
    "model.layers.28.self_attn.q_proj",
    "model.layers.28.self_attn.k_proj",
    "model.layers.28.self_attn.v_proj",
    "model.layers.28.self_attn.o_proj",
    "model.layers.28.mlp.gate_proj",
    "model.layers.28.mlp.up_proj",
    "model.layers.28.mlp.down_proj",
)
FIXED_O_PROJ = "model.layers.28.self_attn.o_proj"

ROUTING_LIMITS = RoutingLimits(
    max_code_flips=512,
    max_flip_fraction=5e-5,
    max_scale_groups=32,
    max_scale_fraction=4e-4,
    max_abs_log_scale_step=1e-3,
    scale_alpha=1.0,
)


@dataclasses.dataclass(frozen=True)
class PilotConfig:
    anchor_model_dir: Path = ANCHOR_MODEL_DIR
    fp_model_dir: Path = FP_MODEL_DIR
    manifest_path: Path = MANIFEST_PATH
    physical_gpu: str = PHYSICAL_GPU
    logical_cuda_device: str = LOGICAL_CUDA_DEVICE
    top_m: int = TOP_M
    terminal_tolerance: float = TERMINAL_TOLERANCE
    kernel_audit_atol: float = KERNEL_AUDIT_ATOL
    kernel_audit_rtol: float = KERNEL_AUDIT_RTOL
    enforce_code_output_root: bool = True

    def __post_init__(self) -> None:
        if self.anchor_model_dir != ANCHOR_MODEL_DIR:
            raise ValueError("anchor_model_dir must remain the pre-registered AutoRound anchor path")
        if self.fp_model_dir != FP_MODEL_DIR:
            raise ValueError("fp_model_dir must remain the pre-registered FP model path")
        if self.manifest_path != MANIFEST_PATH:
            raise ValueError("manifest_path must remain the pre-registered construction manifest")
        if self.physical_gpu != PHYSICAL_GPU:
            raise ValueError("physical_gpu must remain the frozen physical GPU '2'")
        if self.logical_cuda_device != LOGICAL_CUDA_DEVICE:
            raise ValueError("logical_cuda_device must remain cuda:0")
        if self.top_m != TOP_M:
            raise ValueError("top_m must remain 2")
        for name in ("terminal_tolerance", "kernel_audit_atol", "kernel_audit_rtol"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.terminal_tolerance != TERMINAL_TOLERANCE:
            raise ValueError("terminal_tolerance must remain the pre-registered log(1.005) value")
        if self.kernel_audit_atol != KERNEL_AUDIT_ATOL or self.kernel_audit_rtol != KERNEL_AUDIT_RTOL:
            raise ValueError("packed-kernel audit tolerances must remain frozen")


@dataclasses.dataclass(frozen=True)
class PilotCostCounters:
    cpu_rss_bytes: int
    cuda_allocated_peak_bytes: int
    cuda_reserved_peak_bytes: int
    wall_seconds: float
    full_forward_backward_passes: int
    full_model_replays: int
    replay_forwards: int
    fp_weight_reads: int
    fp_weight_read_bytes: int
    accumulator_bytes: int
    autograd_cuda_peak_increment_bytes: int
    terminal_grad_retained_bytes: int
    temporary_x_cache_peak_bytes: int
    route_json_bytes: int
    patch_json_bytes: int
    route_certificate_json_bytes: int
    result_json_bytes: int
    candidate_checkpoint_bytes: int
    temporary_checkpoint_bytes: int


@dataclasses.dataclass(frozen=True)
class PilotPreflightResult:
    runner_version: str
    mode: str
    protocol_manifest: dict[str, Any]
    source_manifest_hash: str
    model_identity_hash: str
    construction_identity_hash: str
    routing_protocol_hash: str
    control_diagnostics: dict[str, Any]
    preflight_count_semantics: dict[str, Any]
    module_order: tuple[str, ...]
    route_certificate_hashes: tuple[tuple[str, str], ...]
    streaming_statistics_hashes: tuple[tuple[str, str], ...]
    selected_modules: tuple[str, ...]
    plan_hash: str
    receipt: GlobalTransactionReceipt
    cost_counters: PilotCostCounters
    certificate_manifest_hash: str
    status: str


def _json_bytes(value: object) -> bytes:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _materialized_nbytes(materialized: MaterializedSlice) -> int:
    return int(
        _tensor_nbytes(materialized.codes)
        + _tensor_nbytes(materialized.scales)
        + _tensor_nbytes(materialized.qzeros)
        + _tensor_nbytes(materialized.hard_weight)
        + _tensor_nbytes(materialized.surrogate_weight)
    )


def _clone_materialized(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _append_failure(existing: str | None, message: str) -> str:
    return message if not existing else f"{existing}; {message}"


def _output_dir_is_under_code(output_dir: Path) -> bool:
    resolved = output_dir.resolve()
    code_root = (Path.cwd() / "code").resolve()
    return resolved == code_root or code_root in resolved.parents


def prepare_exclusive_output_dir(output_dir: Path, config: PilotConfig) -> None:
    if config.enforce_code_output_root and not _output_dir_is_under_code(output_dir):
        raise ValueError("output_dir must be under the repository code/ directory")
    output_dir.mkdir(parents=True, exist_ok=False)


def protocol_manifest(config: PilotConfig | None = None) -> dict[str, Any]:
    cfg = PilotConfig(enforce_code_output_root=False) if config is None else config
    return {
        "runner_version": RUNNER_VERSION,
        "protocol_amendment": PROTOCOL_AMENDMENT,
        "model": MODEL_NAME,
        "quantization_backbone": QUANTIZATION_BACKBONE,
        "block_index": BLOCK_INDEX,
        "module_universe": MODULE_UNIVERSE,
        "fixed_o_proj_control": FIXED_O_PROJ,
        "top_m": cfg.top_m,
        "construction_segments": CONSTRUCTION_SEGMENTS,
        "construction_manifest": str(cfg.manifest_path.resolve()),
        "construction_file_sha256": EXPECTED_CONSTRUCTION_FILE_SHA256,
        "construction_tensor_sha256": EXPECTED_CONSTRUCTION_TENSOR_SHA256,
        "construction_shape": EXPECTED_CONSTRUCTION_SHAPE,
        "anchor_model_dir": str(cfg.anchor_model_dir.resolve()),
        "fp_model_dir": str(cfg.fp_model_dir.resolve()),
        "calibration_sequence_length": CALIBRATION_SEQUENCE_LENGTH,
        "routing_limits": dataclasses.asdict(ROUTING_LIMITS),
        "require_projected_common_descent": REQUIRE_PROJECTED_COMMON_DESCENT,
        "terminal_reduction": TERMINAL_REDUCTION,
        "terminal_tolerance": cfg.terminal_tolerance,
        "terminal_tolerance_meaning": "construction_nll_delta<=log(1.005), i.e. construction perplexity ratio <= +0.5%",
        "damping": DAMPING,
        "abs_norm_eps": ABS_NORM_EPS,
        "rel_norm_eps": REL_NORM_EPS,
        "kernel_audit_atol": cfg.kernel_audit_atol,
        "kernel_audit_rtol": cfg.kernel_audit_rtol,
        "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
        "full_model_replay_budget": FULL_MODEL_REPLAY_BUDGET,
        "physical_gpu": cfg.physical_gpu,
        "logical_cuda_device": cfg.logical_cuda_device,
        "control_diagnostics": ("local_error", "terminal_norm", "bound_product", "fixed_o_proj"),
        "hard_constraints": {
            "one_physical_gpu_only": True,
            "candidate_checkpoint_bytes": 0,
            "temporary_checkpoint_bytes": 0,
            "selected_materialized_once": True,
            "restore_qparams_on_exit": True,
            "fallback_success_forbidden": True,
            "controls_not_materialized": True,
        },
    }


def validate_protocol_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest["model"] != MODEL_NAME:
        raise ValueError("protocol model identity drifted")
    if tuple(manifest["module_universe"]) != MODULE_UNIVERSE:
        raise ValueError("protocol module universe drifted")
    if manifest["top_m"] != TOP_M:
        raise ValueError("protocol Top-M drifted")
    if manifest["require_projected_common_descent"] is not REQUIRE_PROJECTED_COMMON_DESCENT:
        raise ValueError("protocol projected common-descent gate drifted")
    if tuple(manifest["construction_segments"]) != CONSTRUCTION_SEGMENTS:
        raise ValueError("protocol construction segments drifted")
    if manifest["construction_file_sha256"] != EXPECTED_CONSTRUCTION_FILE_SHA256:
        raise ValueError("protocol construction file hash drifted")
    if manifest["construction_tensor_sha256"] != EXPECTED_CONSTRUCTION_TENSOR_SHA256:
        raise ValueError("protocol construction tensor hash drifted")
    if manifest["terminal_reduction"] != TERMINAL_REDUCTION:
        raise ValueError("protocol terminal reduction drifted")
    if not math.isclose(float(manifest["terminal_tolerance"]), TERMINAL_TOLERANCE, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("protocol terminal tolerance drifted")
    if manifest["kernel_audit_atol"] != KERNEL_AUDIT_ATOL or manifest["kernel_audit_rtol"] != KERNEL_AUDIT_RTOL:
        raise ValueError("protocol packed-kernel audit tolerances drifted")
    if manifest["physical_gpu"] != PHYSICAL_GPU or manifest["logical_cuda_device"] != LOGICAL_CUDA_DEVICE:
        raise ValueError("protocol CUDA device binding drifted")
    if manifest["hard_constraints"]["candidate_checkpoint_bytes"] != 0:
        raise ValueError("protocol must forbid candidate checkpoints")
    if manifest["hard_constraints"]["temporary_checkpoint_bytes"] != 0:
        raise ValueError("protocol must forbid temporary checkpoints")


def source_manifest() -> dict[str, str]:
    here = Path(__file__).resolve()
    test_path = here.parent / "tests" / "test_run_pcqr_v11_block28_pilot.py"
    paths = {
        "runner": here,
        "streaming_statistics": here.with_name("pcqr_v11_streaming_statistics.py"),
        "global_plan": here.with_name("pcqr_v11_global_plan.py"),
        "global_transaction": here.with_name("pcqr_v11_global_transaction.py"),
        "module_router": here.with_name("pcqr_v11_module_router.py"),
        "base_loader_helper": here.with_name("run_pcqr_v102_single_module.py"),
    }
    repo_root = here.parents[2]
    protocol_paths = {
        "v1_preregistered_protocol_json": repo_root
        / "code/research_propagation/results/pcqr_v11_block28_gate_c_preregister_20260916-112720/protocol.json",
        "v1_preregistered_protocol_report": repo_root
        / "report/pcqr_v11_block28_gate_c_preregistered_protocol_20260916-112720.md",
        "v2_protocol_amendment_json": repo_root
        / "code/research_propagation/results/pcqr_v11_block28_gate_c_preregister_v2_20260916-113618/protocol_amendment.json",
        "v2_protocol_amendment_report": repo_root
        / "report/pcqr_v11_block28_gate_c_preregister_v2_amendment_20260916-113618.md",
    }
    out = {name: sha256_file(path) for name, path in {**paths, **protocol_paths}.items()}
    out["runner_test"] = sha256_file(test_path) if test_path.is_file() else "missing"
    out["protocol_amendment"] = PROTOCOL_AMENDMENT
    return out


def source_manifest_hash() -> str:
    return _sha256_json(source_manifest())


def model_identity_hash() -> str:
    return _sha256_json({"model": MODEL_NAME, "quantization_backbone": QUANTIZATION_BACKBONE})


def model_disk_identity(config: PilotConfig, anchor_index: Mapping[str, Any], fp_index: Mapping[str, Any]) -> dict[str, Any]:
    anchor_paths = _all_shard_paths(config.anchor_model_dir, dict(anchor_index))
    fp_paths = _all_shard_paths(config.fp_model_dir, dict(fp_index))
    payload = {
        "anchor_model_dir": str(config.anchor_model_dir),
        "fp_model_dir": str(config.fp_model_dir),
        "anchor_index_sha256": sha256_file(config.anchor_model_dir / "model.safetensors.index.json"),
        "fp_index_sha256": sha256_file(config.fp_model_dir / "model.safetensors.index.json"),
        "anchor_shards": tuple((str(path), sha256_file(path)) for path in anchor_paths),
        "fp_shards": tuple((str(path), sha256_file(path)) for path in fp_paths),
    }
    return {**payload, "model_disk_identity_hash": _sha256_json(payload)}


def construction_identity_hash() -> str:
    return _sha256_json(
        {
            "segments": CONSTRUCTION_SEGMENTS,
            "sequence_length": CALIBRATION_SEQUENCE_LENGTH,
            "file_sha256": EXPECTED_CONSTRUCTION_FILE_SHA256,
            "tensor_sha256": EXPECTED_CONSTRUCTION_TENSOR_SHA256,
            "shape": EXPECTED_CONSTRUCTION_SHAPE,
            "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
        }
    )


def construction_disk_identity(config: PilotConfig) -> dict[str, Any]:
    manifest = _construction_manifest(config.manifest_path)
    path = Path(manifest["construction"]["path"])
    payload = {
        "manifest_path": str(config.manifest_path),
        "manifest_sha256": sha256_file(config.manifest_path),
        "construction_path": str(path),
        "construction_file_sha256": sha256_file(path),
        "construction_tensor_sha256": EXPECTED_CONSTRUCTION_TENSOR_SHA256,
        "construction_shape": EXPECTED_CONSTRUCTION_SHAPE,
        "construction_segments": CONSTRUCTION_SEGMENTS,
    }
    return {**payload, "construction_disk_identity_hash": _sha256_json(payload)}


def routing_protocol_hash() -> str:
    return _sha256_json(
        {
            "limits": dataclasses.asdict(ROUTING_LIMITS),
            "terminal_reduction": TERMINAL_REDUCTION,
            "terminal_tolerance": TERMINAL_TOLERANCE,
            "damping": DAMPING,
            "abs_norm_eps": ABS_NORM_EPS,
            "rel_norm_eps": REL_NORM_EPS,
            "top_m": TOP_M,
            "require_projected_common_descent": REQUIRE_PROJECTED_COMMON_DESCENT,
        }
    )


def enforce_cuda_environment(config: PilotConfig) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != config.physical_gpu or "," in (visible or ""):
        raise RuntimeError(f"AIR-PCQR V11 requires CUDA_VISIBLE_DEVICES exactly {config.physical_gpu!r}; got {visible!r}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("AIR-PCQR V11 requires exactly one visible CUDA device")
    if torch.device(config.logical_cuda_device).index != 0:
        raise RuntimeError("AIR-PCQR V11 logical CUDA device must be cuda:0")


def terminal_weight_grad_from_qparam_gradient(state: SliceState, qparam_gradient: torch.Tensor) -> torch.Tensor:
    code_numel = state.anchor_spec.codes.numel()
    if qparam_gradient.numel() < code_numel:
        raise ValueError("qparam_gradient does not contain all code coordinates")
    grad_nu = qparam_gradient[:code_numel].reshape_as(state.anchor_spec.codes).float()
    expanded_scales = state.anchor_spec.expand_group_tensor(state.current.scales).float()
    if torch.any(expanded_scales == 0):
        raise ValueError("cannot reconstruct terminal weight gradient with zero scales")
    grad_w = grad_nu / expanded_scales
    if not torch.isfinite(grad_w).all():
        raise ValueError("reconstructed terminal weight gradient is non-finite")
    return grad_w


def terminal_weight_grad_from_accumulator(
    state: SliceState,
    accumulator: FoldStreamingRouteAccumulator,
    *,
    terminal_reduction: str = TERMINAL_REDUCTION,
) -> torch.Tensor:
    if terminal_reduction not in {"mean", "sum"}:
        raise ValueError("terminal_reduction must be 'mean' or 'sum'")
    if accumulator.terminal_folds <= 0:
        raise ValueError("terminal accumulator has no folds")
    gradient = accumulator.terminal_qparam_gradient_sum
    if terminal_reduction == "mean":
        gradient = gradient / accumulator.terminal_folds
    return terminal_weight_grad_from_qparam_gradient(state, gradient.to(dtype=torch.float32, device=state.current.scales.device))


def validate_budget_and_trust_bounds(route: BicardinalityRouteCertificate) -> None:
    if len(route.selected_code_indices) > route.code_budget:
        raise ValueError("route code support exceeds certified budget")
    if len(route.selected_scale_group_indices) > route.scale_budget:
        raise ValueError("route scale support exceeds certified budget")
    if any(abs(step) > ROUTING_LIMITS.max_abs_log_scale_step + 1e-12 for step in route.selected_scale_log_steps):
        raise ValueError("route scale step exceeds trust bound")


def validate_local_hard_gate(
    *,
    state: SliceState,
    route: BicardinalityRouteCertificate,
    materialized: MaterializedSlice,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
) -> HardGateResult:
    validate_budget_and_trust_bounds(route)
    current_w = state.current.hard_weight.to(device=x.device, dtype=torch.float64)
    materialized_w = materialized.hard_weight.to(device=x.device, dtype=torch.float64)
    sse_delta = float(direct_response_sse_delta(x.detach().double(), y_float.detach().double(), current_w, materialized_w).item())
    terminal_delta = float(torch.sum((materialized.hard_weight.float() - state.current.hard_weight.float()) * terminal_weight_grad.float()).item())
    passed = sse_delta <= 0.0 and terminal_delta <= 0.0
    return HardGateResult(
        passed,
        "local_hard_gate_pass" if passed else "local_hard_gate_positive_delta",
        metrics=(("hard_reconstruction_sse_delta", sse_delta), ("hard_terminal_weight_linear_delta", terminal_delta)),
    )


def metric_dual_norm(gradient: torch.Tensor, metric: ArrowheadPullbackMetric) -> float:
    solved = metric.solve(gradient.float())
    value = float(torch.sum(gradient.float().double() * solved.double()).item())
    if not math.isfinite(value) or value < 0:
        raise ValueError("metric dual norm square must be finite and non-negative")
    return math.sqrt(max(value, 0.0))


def route_is_control_eligible(route: BicardinalityRouteCertificate) -> bool:
    projected = (route.projected_reconstruction_linear_delta, route.projected_terminal_linear_delta)
    projected_ok = all(value is not None and value <= 0.0 for value in projected)
    return bool(route.routable and projected_ok)


def control_diagnostics_from_routes(
    scalars: Mapping[str, Mapping[str, float | bool]],
    *,
    top_m: int = TOP_M,
    fixed_o_proj: str = FIXED_O_PROJ,
) -> dict[str, Any]:
    eligible = {name: values for name, values in scalars.items() if bool(values.get("eligible", False))}

    def top_by(key: str) -> tuple[str, ...]:
        return tuple(
            name
            for name, _values in sorted(
                eligible.items(),
                key=lambda item: (-float(item[1][key]), item[0]),
            )[:top_m]
        )

    payload = {
        "selection_policy": {
            "eligible": "same AIR routable + projected reconstruction/terminal common-descent universe",
            "local_error": "top2 unchanged-anchor reconstruction SSE descending",
            "terminal_norm": "top2 sqrt(gT^T M^-1 gT) in same arrowhead metric descending; gT uses fold mean",
            "bound_product": "top2 sqrt(local_error)*terminal_norm descending",
            "fixed_o_proj": fixed_o_proj,
        },
        "module_scalars": {name: dict(values) for name, values in sorted(scalars.items())},
        "eligible_modules": tuple(sorted(eligible)),
        "top2": {
            "local_error": top_by("local_error"),
            "terminal_norm": top_by("terminal_norm"),
            "bound_product": top_by("bound_product"),
        },
        "fixed_o_proj": fixed_o_proj,
    }
    return {**payload, "control_manifest_hash": _sha256_json(payload)}


def control_diagnostics_from_scalars(
    scalars: Mapping[str, Mapping[str, float]],
    *,
    top_m: int = TOP_M,
    fixed_o_proj: str = FIXED_O_PROJ,
) -> dict[str, Any]:
    return control_diagnostics_from_routes(
        {name: {**values, "eligible": True} for name, values in scalars.items()},
        top_m=top_m,
        fixed_o_proj=fixed_o_proj,
    )


@dataclasses.dataclass
class LiveStreamingFoldCollector:
    states: Mapping[str, SliceState]
    fp_weights: Mapping[str, torch.Tensor]
    accumulators: dict[str, FoldStreamingRouteAccumulator]
    hard_gate_x_cache: dict[str, list[torch.Tensor]]
    local_errors: dict[str, float]
    temporary_x_cache_peak_bytes: int = 0
    terminal_grad_retained_bytes: int = 0

    @classmethod
    def create(
        cls,
        *,
        states: Mapping[str, SliceState],
        fp_weights: Mapping[str, torch.Tensor],
    ) -> LiveStreamingFoldCollector:
        return cls(
            states=states,
            fp_weights=fp_weights,
            accumulators={name: FoldStreamingRouteAccumulator.create(state) for name, state in states.items()},
            hard_gate_x_cache={name: [] for name in states},
            local_errors={name: 0.0 for name in states},
        )

    def _retained_x_cache_bytes(self) -> int:
        return sum(_tensor_nbytes(x) for cache in self.hard_gate_x_cache.values() for x in cache)

    def add_forward_fold(self, module_name: str, x: torch.Tensor) -> torch.Tensor:
        state = self.states[module_name]
        x_flat = x.detach().reshape(-1, x.shape[-1]).float()
        y_float = x_flat.to(self.fp_weights[module_name].device) @ self.fp_weights[module_name].float().t()
        self.accumulators[module_name].add_reconstruction_fold(state, x=x_flat.to(state.current.hard_weight.device), y_float=y_float.to(state.current.hard_weight.device))
        hard_gate_x = x_flat.detach().cpu().contiguous()
        self.hard_gate_x_cache[module_name].append(hard_gate_x)
        self.temporary_x_cache_peak_bytes = max(self.temporary_x_cache_peak_bytes, self._retained_x_cache_bytes())
        current_weight = state.current.hard_weight.to(device=x_flat.device, dtype=torch.float64)
        pred = x_flat.double() @ current_weight.t()
        self.local_errors[module_name] += float(torch.sum((pred - y_float.detach().double()).square()).item())
        return hard_gate_x

    def add_backward_fold(self, module_name: str, terminal_weight_grad: torch.Tensor, token_count: int) -> None:
        self.accumulators[module_name].add_terminal_fold(
            self.states[module_name],
            terminal_weight_grad=terminal_weight_grad.to(self.states[module_name].current.hard_weight.device),
            token_count=token_count,
        )

    def assert_fold_counts(self, expected_folds: int) -> None:
        for name, accumulator in self.accumulators.items():
            if accumulator.reconstruction_folds != expected_folds or accumulator.terminal_folds != expected_folds:
                raise RuntimeError(f"module {name} fold counts are incomplete")
            if accumulator.reconstruction_fold_tokens != accumulator.terminal_fold_tokens:
                raise RuntimeError(f"module {name} reconstruction/terminal token counts differ")


def _identity_kwargs() -> dict[str, str]:
    return {
        "source_manifest_hash": source_manifest_hash(),
        "model_identity_hash": model_identity_hash(),
        "construction_identity_hash": construction_identity_hash(),
        "routing_protocol_hash": routing_protocol_hash(),
    }


def _formal_identity_kwargs(formal_identity: Mapping[str, Any]) -> dict[str, str]:
    construction = formal_identity["construction_disk_identity"]
    model = formal_identity["model_disk_identity"]
    return {
        "source_manifest_hash": str(formal_identity["source_manifest_hash"]),
        "model_identity_hash": str(model["model_disk_identity_hash"]),
        "construction_identity_hash": str(construction["construction_disk_identity_hash"]),
        "routing_protocol_hash": routing_protocol_hash(),
    }


def _synthetic_state(module_index: int) -> SliceState:
    out_features = 20
    groups = 128
    group_size = 128
    in_features = groups * group_size
    codes = torch.full((out_features, in_features), 3, dtype=torch.int64)
    codes[:, 0::257] = 2
    codes[:, 31::257] = 4
    signs = torch.where(torch.arange(groups).reshape(1, groups) % 2 == 0, 1.0, -1.0)
    scales = torch.ones((out_features, groups), dtype=torch.float32) * signs * (1.0 + 0.001 * module_index)
    qzeros = torch.full((out_features, groups), 3, dtype=torch.int64)
    anchor = AnchorW3(codes=codes, scales=scales, qzeros=qzeros, group_size=group_size, deployment_dtype=torch.float32)
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone_materialized(current))


def _synthetic_folds() -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    in_features = 128 * 128
    out_features = 20
    x0 = torch.zeros((1, in_features), dtype=torch.float32)
    x1 = torch.zeros((1, in_features), dtype=torch.float32)
    x2 = torch.zeros((1, in_features), dtype=torch.float32)
    x0[0, [0, 129, 258, 387, 516]] = torch.tensor([1.0, -0.5, 0.25, -0.25, 0.125])
    x1[0, [31, 160, 289, 418, 547]] = torch.tensor([0.5, -1.0, 0.5, -0.25, 0.25])
    x2[0, [63, 192, 321, 450, 579]] = torch.tensor([-0.25, 0.5, -1.0, 0.5, -0.125])
    y0 = torch.zeros((1, out_features), dtype=torch.float32)
    y1 = torch.zeros((1, out_features), dtype=torch.float32)
    y2 = torch.zeros((1, out_features), dtype=torch.float32)
    y0[0, 0:5] = torch.tensor([0.4, -0.2, 0.1, -0.1, 0.05])
    y1[0, 5:10] = torch.tensor([-0.3, 0.2, -0.1, 0.1, -0.05])
    y2[0, 10:15] = torch.tensor([0.2, -0.4, 0.2, -0.1, 0.05])
    t0 = torch.zeros((out_features, in_features), dtype=torch.float32)
    t1 = torch.zeros((out_features, in_features), dtype=torch.float32)
    t2 = torch.zeros((out_features, in_features), dtype=torch.float32)
    t0[0:5, [0, 129, 258, 387, 516]] = torch.tensor([0.2, -0.1, 0.05, -0.05, 0.025])
    t1[5:10, [31, 160, 289, 418, 547]] = torch.tensor([-0.1, 0.2, -0.1, 0.05, -0.05])
    t2[10:15, [63, 192, 321, 450, 579]] = torch.tensor([0.05, -0.1, 0.2, -0.1, 0.025])
    return ((x0, y0, t0), (x1, y1, t1), (x2, y2, t2))


def _route_from_streaming_statistics(
    module_name: str,
    state: SliceState,
) -> tuple[BicardinalityRouteCertificate, FoldStreamingRouteAccumulator]:
    accumulator = FoldStreamingRouteAccumulator.create(state)
    for x, y_float, terminal_weight_grad in _synthetic_folds():
        accumulator.add_reconstruction_fold(state, x=x, y_float=y_float)
        accumulator.add_terminal_fold(state, terminal_weight_grad=terminal_weight_grad, token_count=int(x.shape[0]))
    certificate = accumulator.route(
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
        accumulator=accumulator,
        certificate=certificate,
        terminal_reduction=TERMINAL_REDUCTION,
    )
    return certificate, accumulator


class _FakeModules:
    def __init__(self, states: Mapping[str, SliceState]) -> None:
        self.states = dict(states)
        self.live = {name: _clone_materialized(state.current) for name, state in states.items()}
        self.materialized_once: dict[str, int] = {name: 0 for name in states}
        self.fp_weight_read_bytes = 0
        self.patch_json_bytes = 0

    def snapshot(self, name: str) -> MaterializedSlice:
        self.fp_weight_read_bytes += _tensor_nbytes(self.live[name].hard_weight)
        return _clone_materialized(self.live[name])

    def module_hash(self, name: str) -> str:
        return self.states[name].full_hash(self.live[name])

    def apply(self, name: str, materialized: MaterializedSlice) -> None:
        self.materialized_once[name] += 1
        self.patch_json_bytes += len(_json_bytes({"module": name, "hash": self.states[name].full_hash(materialized)}))
        self.live[name] = _clone_materialized(materialized)

    def restore(self, name: str, snapshot: Any) -> None:
        if not isinstance(snapshot, MaterializedSlice):
            raise TypeError("snapshot must be a MaterializedSlice")
        self.live[name] = _clone_materialized(snapshot)

    def audit(self, name: str, materialized: MaterializedSlice) -> None:
        self.fp_weight_read_bytes += _materialized_nbytes(materialized)
        if self.module_hash(name) != self.states[name].full_hash(materialized):
            raise RuntimeError(f"packed-kernel audit detected live state drift: {name}")


def _build_synthetic_universe() -> tuple[dict[str, SliceState], tuple[BicardinalityRouteCertificate, ...], tuple[FoldStreamingRouteAccumulator, ...]]:
    states = {name: _synthetic_state(index) for index, name in enumerate(MODULE_UNIVERSE)}
    routes: list[BicardinalityRouteCertificate] = []
    accumulators: list[FoldStreamingRouteAccumulator] = []
    for name in MODULE_UNIVERSE:
        route, accumulator = _route_from_streaming_statistics(name, states[name])
        routes.append(route)
        accumulators.append(accumulator)
    return states, tuple(routes), tuple(accumulators)


def run_cpu_preflight(config: PilotConfig | None = None, output_dir: Path | None = None) -> PilotPreflightResult:
    cfg = PilotConfig(enforce_code_output_root=False) if config is None else config
    started = time.perf_counter()
    if output_dir is not None:
        prepare_exclusive_output_dir(output_dir, cfg)
    manifest = protocol_manifest(cfg)
    validate_protocol_manifest(manifest)
    states, routes, accumulators = _build_synthetic_universe()
    expected_route_hashes = {route.module_name: route.certificate_hash for route in routes}
    plan = build_global_route_plan(
        routes,
        route_states=states,
        expected_route_certificate_hashes=expected_route_hashes,
        module_order=MODULE_UNIVERSE,
        top_m=cfg.top_m,
        require_projected_common_descent=REQUIRE_PROJECTED_COMMON_DESCENT,
        **_identity_kwargs(),
    )
    fake_modules = _FakeModules(states)
    receipt = run_atomic_global_transaction(
        plan=plan,
        routes=routes,
        states=states,
        expected_route_certificate_hashes=expected_route_hashes,
        module_order=MODULE_UNIVERSE,
        top_m=cfg.top_m,
        require_projected_common_descent=REQUIRE_PROJECTED_COMMON_DESCENT,
        snapshot_module=fake_modules.snapshot,
        module_hash=fake_modules.module_hash,
        apply_materialized=fake_modules.apply,
        restore_module=fake_modules.restore,
        hard_gate=lambda _name, _state, _proposal: HardGateResult(True, "synthetic_local_pass"),
        global_hard_gate=lambda _materialized: HardGateResult(True, "synthetic_global_pass"),
        packed_kernel_audit=fake_modules.audit,
        true_terminal_risk=lambda _materialized: 0.99,
        true_terminal_start=1.0,
        terminal_tolerance=0.02,
        **_identity_kwargs(),
    )
    validate_global_transaction_receipt(plan, receipt)
    selected = tuple(record.module_name for record in plan.selected_routes)
    control_scalars = {
        route.module_name: {
            "local_error": max(0.0, -float(route.surrogate_objective_delta)),
            "terminal_norm": abs(float(route.projected_terminal_linear_delta or route.surrogate_objective_delta)),
            "bound_product": math.sqrt(max(0.0, -float(route.surrogate_objective_delta)))
            * abs(float(route.projected_terminal_linear_delta or route.surrogate_objective_delta)),
        }
        for route in routes
    }
    controls = control_diagnostics_from_scalars(control_scalars)
    preflight_count_semantics = {
        "kind": "synthetic_cpu_protocol_contract_not_formal_measurement",
        "contract_full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
        "contract_full_model_replay_budget": FULL_MODEL_REPLAY_BUDGET,
        "measured_full_forward_backward_passes": 0,
        "measured_full_model_replays": 0,
    }
    cost_counters = PilotCostCounters(
        cpu_rss_bytes=_rss_bytes(),
        cuda_allocated_peak_bytes=0,
        cuda_reserved_peak_bytes=0,
        wall_seconds=time.perf_counter() - started,
        full_forward_backward_passes=0,
        full_model_replays=0,
        replay_forwards=0,
        fp_weight_reads=0,
        fp_weight_read_bytes=fake_modules.fp_weight_read_bytes,
        accumulator_bytes=sum(int(accumulator.summary()["accumulator_bytes"]) for accumulator in accumulators),
        autograd_cuda_peak_increment_bytes=0,
        terminal_grad_retained_bytes=0,
        temporary_x_cache_peak_bytes=0,
        route_json_bytes=len(_json_bytes(plan)) + len(_json_bytes(controls)),
        patch_json_bytes=fake_modules.patch_json_bytes,
        route_certificate_json_bytes=sum(len(_json_bytes(route)) for route in routes),
        result_json_bytes=0,
        candidate_checkpoint_bytes=receipt.candidate_checkpoint_bytes,
        temporary_checkpoint_bytes=receipt.temporary_checkpoint_bytes,
    )
    certificate_manifest = {
        "plan_hash": plan.plan_hash,
        "route_hashes": tuple((route.module_name, route.certificate_hash) for route in routes),
        "statistics_hashes": tuple((route.module_name, accumulator.statistics_hash()) for route, accumulator in zip(routes, accumulators, strict=True)),
        "control_diagnostics": controls,
        "preflight_count_semantics": preflight_count_semantics,
        "receipt_hash": receipt.receipt_hash,
        "cost_counters": dataclasses.asdict(cost_counters),
    }
    result = PilotPreflightResult(
        runner_version=RUNNER_VERSION,
        mode="cpu_synthetic_preflight",
        protocol_manifest=manifest,
        source_manifest_hash=source_manifest_hash(),
        model_identity_hash=model_identity_hash(),
        construction_identity_hash=construction_identity_hash(),
        routing_protocol_hash=routing_protocol_hash(),
        control_diagnostics=controls,
        preflight_count_semantics=preflight_count_semantics,
        module_order=MODULE_UNIVERSE,
        route_certificate_hashes=tuple((route.module_name, route.certificate_hash) for route in routes),
        streaming_statistics_hashes=tuple((route.module_name, accumulator.statistics_hash()) for route, accumulator in zip(routes, accumulators, strict=True)),
        selected_modules=selected,
        plan_hash=plan.plan_hash,
        receipt=receipt,
        cost_counters=cost_counters,
        certificate_manifest_hash=_sha256_json(certificate_manifest),
        status=receipt.status,
    )
    if output_dir is not None:
        payload = dataclasses.asdict(result)
        payload["artifact_bytes"] = {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0}
        finalize_result_hash_and_artifact_bytes(payload)
        write_json_exclusive(output_dir / "preflight_result.json", payload)
    return result


def _empty_counts() -> dict[str, int]:
    return {
        "full_forward_backward_passes": 0,
        "baseline_forward": 0,
        "backward": 0,
        "replay_forward": 0,
        "full_model_replays": 0,
        "route_certificates": 0,
        "streaming_validations": 0,
        "materializations_receipt": 0,
        "apply_callbacks": 0,
        "local_hard_gates": 0,
        "global_hard_gates": 0,
        "packed_audits": 0,
        "restores": 0,
    }


def _hard_fail_result(config: PilotConfig, started: float, failure: str, counts: Mapping[str, int] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "runner": RUNNER_VERSION,
        "mode": "cuda_pilot",
        "status": "hard_fail",
        "failure": failure,
        "protocol": protocol_manifest(config),
        "counts": dict(_empty_counts() if counts is None else counts),
        "wall_seconds": {"total": time.perf_counter() - started},
        "receipt": None,
        "sparse_patch": None,
        "pre_restore_hashes": None,
        "post_restore_hashes": None,
        "restored": False,
        "disk_hashes_pre": {},
        "disk_hashes_post": {},
        "disk_hashes_equal": False,
        "peak_cuda_allocated_bytes": 0,
        "peak_cuda_reserved_bytes": 0,
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
        "cost_counters": None,
    }
    return finalize_result_stable(result)


def finalize_result_stable(result: dict[str, Any]) -> dict[str, Any]:
    artifact = result.setdefault("artifact_bytes", {})
    if not isinstance(artifact, dict):
        raise TypeError("artifact_bytes must be a dict")
    artifact.setdefault("candidate_checkpoint", 0)
    artifact.setdefault("temporary_checkpoint", 0)
    cost = result.get("cost_counters")
    for _ in range(12):
        artifact["receipt_json"] = json_artifact_nbytes({key: value for key, value in result.items() if key != "selfhash"})
        if isinstance(cost, dict):
            cost["result_json_bytes"] = artifact["receipt_json"]
        next_hash = canonical_json_hash({key: value for key, value in result.items() if key != "selfhash"})
        if result.get("selfhash") == next_hash:
            return result
        result["selfhash"] = next_hash
    raise RuntimeError("result selfhash/artifact byte fixpoint did not converge")


def insufficient_eligible_result(
    *,
    routes: Sequence[BicardinalityRouteCertificate],
    top_m: int = TOP_M,
) -> dict[str, Any]:
    eligible = tuple(route.module_name for route in routes if route_is_control_eligible(route))
    return {
        "status": "reject",
        "failure": "insufficient_eligible",
        "eligible_modules": eligible,
        "required_top_m": top_m,
        "route_certificate_hashes": tuple((route.module_name, route.certificate_hash) for route in routes),
    }


def _source_hashes() -> dict[str, str]:
    return source_manifest()


def _tracked_disk_paths(config: PilotConfig, anchor_index: Mapping[str, Any], fp_index: Mapping[str, Any]) -> list[Path]:
    paths = [
        config.manifest_path,
        config.anchor_model_dir / "model.safetensors.index.json",
        config.fp_model_dir / "model.safetensors.index.json",
        Path(__file__).resolve(),
        Path(__file__).with_name("run_pcqr_v102_single_module.py").resolve(),
    ]
    paths.extend(_all_shard_paths(config.anchor_model_dir, dict(anchor_index)))
    paths.extend(_all_shard_paths(config.fp_model_dir, dict(fp_index)))
    return sorted(set(paths))


def _load_module_state(module: Any) -> SliceState:
    anchor_cpu = build_anchor_from_tensors(
        {"qweight": module.qweight.detach().cpu(), "qzeros": module.qzeros.detach().cpu(), "scales": module.scales.detach().cpu()}
    )
    anchor = AnchorW3(
        codes=anchor_cpu.codes.to(LOGICAL_CUDA_DEVICE),
        scales=anchor_cpu.scales.to(LOGICAL_CUDA_DEVICE),
        qzeros=anchor_cpu.qzeros.to(LOGICAL_CUDA_DEVICE),
        group_size=anchor_cpu.group_size,
        qmin=anchor_cpu.qmin,
        qmax=anchor_cpu.qmax,
        deployment_dtype=anchor_cpu.deployment_dtype,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone_materialized(current))


def _load_fp_weight(config: PilotConfig, fp_index: Mapping[str, Any], module_name: str) -> torch.Tensor:
    tensor_name = f"{module_name}.weight"
    shard = config.fp_model_dir / _target_weight_map(dict(fp_index), [tensor_name])[tensor_name]
    return _load_one_tensor(shard, tensor_name).to(LOGICAL_CUDA_DEVICE).float()


def _live_module_hash(module: Any, state: SliceState) -> str:
    anchor_cpu = build_anchor_from_tensors(
        {"qweight": module.qweight.detach().cpu(), "qzeros": module.qzeros.detach().cpu(), "scales": module.scales.detach().cpu()}
    )
    live = anchor_cpu.materialize_anchor()
    converted = MaterializedSlice(
        live.codes.to(state.current.codes.device),
        live.scales.to(state.current.scales.device),
        live.qzeros.to(state.current.qzeros.device),
        live.hard_weight.to(state.current.hard_weight.device),
        live.surrogate_weight.to(state.current.surrogate_weight.device),
    )
    return state.full_hash(converted)


def _make_sparse_patch(
    plan: GlobalRoutePlan,
    receipt: GlobalTransactionReceipt,
    *,
    routes: Sequence[BicardinalityRouteCertificate],
    formal_identity: Mapping[str, Any] | None,
) -> dict[str, Any]:
    route_by_name = {route.module_name: route for route in routes}
    route_universe = tuple(dataclasses.asdict(route_by_name[name]) for name in plan.module_order)
    streaming_statistics_hashes = tuple((name, route_by_name[name].routing_statistics_hash) for name in plan.module_order)
    selected_routes = tuple(dataclasses.asdict(route_by_name[name]) for name in receipt.selected_modules)
    payload = {
        "patch_format": "air_pcqr_v11_sparse_route_patch_v1",
        "plan_hash": plan.plan_hash,
        "receipt_hash": receipt.receipt_hash,
        "route_universe_hash": plan.route_universe_hash,
        "selected_route_hash": plan.selected_route_hash,
        "streaming_statistics_hashes": streaming_statistics_hashes,
        "streaming_statistics_manifest_hash": _sha256_json(streaming_statistics_hashes),
        "model_identity_hash": plan.model_identity_hash,
        "construction_identity_hash": plan.construction_identity_hash,
        "source_manifest_hash": plan.source_manifest_hash,
        "routing_protocol_hash": plan.routing_protocol_hash,
        "formal_identity": formal_identity,
        "route_universe": route_universe,
        "selected_modules": receipt.selected_modules,
        "materialized_hashes": receipt.materialized_hashes,
        "selected_route_payloads": selected_routes,
        "candidate_checkpoint_bytes": receipt.candidate_checkpoint_bytes,
        "temporary_checkpoint_bytes": receipt.temporary_checkpoint_bytes,
    }
    return {**payload, "patch_selfhash": _sha256_json(payload)}


def validate_sparse_patch(
    patch: Mapping[str, Any],
    *,
    states: Mapping[str, SliceState],
) -> None:
    payload = {key: value for key, value in patch.items() if key != "patch_selfhash"}
    if patch.get("patch_selfhash") != _sha256_json(payload):
        raise ValueError("sparse patch selfhash mismatch")
    route_universe_payloads = tuple(patch.get("route_universe", ()))
    if len(route_universe_payloads) != len(states):
        raise ValueError("sparse patch route universe count mismatch")
    if patch.get("route_universe_hash") != _sha256_json(route_universe_payloads):
        raise ValueError("sparse patch route universe hash mismatch")
    statistics_hashes = tuple(tuple(item) for item in patch.get("streaming_statistics_hashes", ()))
    if patch.get("streaming_statistics_manifest_hash") != _sha256_json(statistics_hashes):
        raise ValueError("sparse patch streaming statistics manifest hash mismatch")
    if tuple(name for name, _value in statistics_hashes) != tuple(states):
        raise ValueError("sparse patch streaming statistics module order mismatch")
    universe_by_name: dict[str, Mapping[str, Any]] = {}
    for expected_module, route_payload in zip(states, route_universe_payloads, strict=True):
        route = route_from_patch_payload(route_payload)
        if route.module_name != expected_module:
            raise ValueError("sparse patch route universe order mismatch")
        if route.routing_statistics_hash != dict(statistics_hashes).get(route.module_name):
            raise ValueError("sparse patch route statistics hash mismatch")
        universe_by_name[route.module_name] = route_payload
    selected_modules = tuple(patch.get("selected_modules", ()))
    route_payloads = tuple(patch.get("selected_route_payloads", ()))
    if len(route_payloads) != len(selected_modules):
        raise ValueError("sparse patch selected route count mismatch")
    expected_hashes = dict(patch.get("materialized_hashes", ()))
    if tuple(expected_hashes) != selected_modules:
        raise ValueError("sparse patch materialized hash order mismatch")
    for module_name, route_payload in zip(selected_modules, route_payloads, strict=True):
        route = route_from_patch_payload(route_payload)
        if route.module_name != module_name or module_name not in states:
            raise ValueError("sparse patch route module mismatch")
        if route_payload != universe_by_name[module_name]:
            raise ValueError("sparse patch selected route is not bound to route universe")
        materialized = materialize_route_certificate(states[module_name], route)
        if states[module_name].full_hash(materialized) != expected_hashes[module_name]:
            raise ValueError("sparse patch materialized hash mismatch")


def route_from_patch_payload(payload: Mapping[str, Any]) -> BicardinalityRouteCertificate:
    data = dict(payload)
    limits = data.get("limits")
    if isinstance(limits, Mapping):
        data["limits"] = RoutingLimits(**limits)
    tuple_fields = {
        "selected_code_indices",
        "selected_code_directions",
        "selected_scale_group_indices",
        "selected_scale_log_steps",
        "selected_scale_storage_values",
    }
    for field in tuple_fields:
        if field in data:
            data[field] = tuple(data[field])
    route = BicardinalityRouteCertificate(**data)
    if route.certificate_hash != route_certificate_hash(route):
        raise ValueError("patch route payload certificate hash mismatch")
    return route


def run_cuda_pilot(config: PilotConfig, output_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    prepare_exclusive_output_dir(output_dir, config)
    counts = _empty_counts()
    try:
        validate_protocol_manifest(protocol_manifest(config))
        enforce_cuda_environment(config)
    except Exception as exc:
        result = _hard_fail_result(config, started, repr(exc), counts)
        write_json_exclusive(output_dir / "result.json", result)
        return result

    wall: dict[str, float] = {}
    modules: dict[str, Any] = {}
    module_snapshots: dict[str, Any] = {}
    original_raw_hashes: dict[str, dict[str, str]] = {}
    final_raw_hashes: dict[str, dict[str, str]] = {}
    pre_disk_hashes: dict[str, str] = {}
    post_disk_hashes: dict[str, str] = {}
    receipt: GlobalTransactionReceipt | None = None
    patch: dict[str, Any] | None = None
    failure: str | None = None
    status = "hard_fail"
    fp_weight_reads = 0
    fp_weight_read_bytes = 0
    temporary_x_cache_peak_bytes = 0
    autograd_cuda_peak_increment_bytes = 0
    accumulator_bytes = 0
    route_certificate_json_bytes = 0
    route_json_bytes = 0
    patch_json_bytes = 0
    controls: dict[str, Any] | None = None
    formal_identity: dict[str, Any] | None = None
    streaming_statistics_hashes: tuple[tuple[str, str], ...] = ()
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        anchor_index = load_index(config.anchor_model_dir)
        fp_index = load_index(config.fp_model_dir)
        construction_manifest = _construction_manifest(config.manifest_path)
        formal_identity = {
            "source_manifest": source_manifest(),
            "source_manifest_hash": source_manifest_hash(),
            "protocol_amendment": PROTOCOL_AMENDMENT,
            "construction_disk_identity": construction_disk_identity(config),
            "model_disk_identity": model_disk_identity(config, anchor_index, fp_index),
        }
        tracked = _tracked_disk_paths(config, anchor_index, fp_index)
        tracked.append(Path(construction_manifest["construction"]["path"]))
        pre_disk_hashes = {str(path): sha256_file(path) for path in sorted(set(tracked))}

        import torch.nn.functional as F
        from research_propagation.select_counterfactual_blocks import load_checkpoint

        t0 = time.perf_counter()
        construction = _load_construction_tensor(construction_manifest["construction"])
        model, _ = load_checkpoint(
            str(config.anchor_model_dir),
            loader="transformers",
            dtype=torch.bfloat16,
            device=torch.device(LOGICAL_CUDA_DEVICE),
            gptq_backend="torch",
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        modules = {name: model.get_submodule(name) for name in MODULE_UNIVERSE}
        module_snapshots = {name: snapshot_module_qparams(module) for name, module in modules.items()}
        original_raw_hashes = {name: raw_qparam_hashes(module) for name, module in modules.items()}
        states = {name: _load_module_state(module) for name, module in modules.items()}
        fp_weights = {name: _load_fp_weight(config, fp_index, name) for name in MODULE_UNIVERSE}
        fp_weight_reads = len(fp_weights)
        fp_weight_read_bytes = sum(_tensor_nbytes(weight) for weight in fp_weights.values())
        wall["load_model_and_states"] = time.perf_counter() - t0

        collector = LiveStreamingFoldCollector.create(states=states, fp_weights=fp_weights)
        handles = []

        def make_hook(module_name: str):
            def hook(_module: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                x_gpu = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                hard_gate_x = collector.add_forward_fold(module_name, x_gpu)
                token_count = int(hard_gate_x.shape[0])
                if not output.requires_grad:
                    output.requires_grad_(True)

                def backward(gradient: torch.Tensor) -> torch.Tensor:
                    grad_gpu = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                    terminal_weight_grad = grad_gpu.t() @ x_gpu
                    collector.add_backward_fold(module_name, terminal_weight_grad, token_count)
                    return gradient

                output.register_hook(backward)

            return hook

        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        baseline_nll: list[float] = []
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        allocated_before_fb = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
        try:
            for row in construction:
                ids = row.reshape(1, -1).to(LOGICAL_CUDA_DEVICE)
                logits = model(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
                baseline_nll.append(float(loss.detach().cpu().item()))
                counts["baseline_forward"] += 1
                loss.backward()
                counts["backward"] += 1
                collector.assert_fold_counts(counts["backward"])
        finally:
            for handle in handles:
                handle.remove()
        counts["full_forward_backward_passes"] = counts["backward"]
        if counts["baseline_forward"] != 3 or counts["backward"] != 3:
            raise RuntimeError("expected exactly three construction forward/backward folds")
        wall["three_fold_forward_backward"] = time.perf_counter() - t0
        autograd_cuda_peak_increment_bytes = max(
            0,
            (int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0) - allocated_before_fb,
        )

        routes: list[BicardinalityRouteCertificate] = []
        accumulators: dict[str, FoldStreamingRouteAccumulator] = {}
        terminal_weight_grads: dict[str, torch.Tensor] = {}
        control_scalars: dict[str, dict[str, float | bool]] = {}
        for name in MODULE_UNIVERSE:
            state = states[name]
            accumulator = collector.accumulators[name]
            route = accumulator.route(
                module_name=name,
                state=state,
                limits=ROUTING_LIMITS,
                damping=DAMPING,
                terminal_reduction=TERMINAL_REDUCTION,
                abs_norm_eps=ABS_NORM_EPS,
                rel_norm_eps=REL_NORM_EPS,
            )
            validate_streaming_route_certificate(
                module_name=name,
                state=state,
                accumulator=accumulator,
                certificate=route,
                terminal_reduction=TERMINAL_REDUCTION,
            )
            counts["route_certificates"] += 1
            counts["streaming_validations"] += 1
            accumulators[name] = accumulator
            routes.append(route)
            terminal_weight_grads[name] = terminal_weight_grad_from_accumulator(state, accumulator)
            metric = group_arrowhead_metric_from_input_energy(state, accumulator.input_energy, damping=DAMPING)
            terminal_qparam_mean = accumulator.terminal_qparam_gradient_sum.float() / accumulator.terminal_folds
            terminal_norm = metric_dual_norm(terminal_qparam_mean.to(metric.d.device), metric)
            control_scalars[name] = {
                "eligible": route_is_control_eligible(route),
                "local_error": collector.local_errors[name],
                "terminal_norm": terminal_norm,
                "bound_product": math.sqrt(max(collector.local_errors[name], 0.0)) * terminal_norm,
            }
        streaming_statistics_hashes = tuple(
            (name, accumulators[name].statistics_hash()) for name in MODULE_UNIVERSE
        )
        if any(
            route.routing_statistics_hash != dict(streaming_statistics_hashes)[route.module_name]
            for route in routes
        ):
            raise RuntimeError("route certificate is not bound to the streaming statistics manifest")
        controls = control_diagnostics_from_routes(control_scalars)
        temporary_x_cache_peak_bytes = collector.temporary_x_cache_peak_bytes
        if collector.terminal_grad_retained_bytes != 0:
            raise RuntimeError("terminal gradients must not be retained outside streaming accumulators")

        accumulator_bytes = sum(int(acc.summary()["accumulator_bytes"]) for acc in accumulators.values())
        route_certificate_json_bytes = sum(len(_json_bytes(route)) for route in routes)
        route_json_bytes = len(_json_bytes(routes)) + len(_json_bytes(controls))
        insufficient = insufficient_eligible_result(routes=routes, top_m=config.top_m)
        if len(insufficient["eligible_modules"]) < config.top_m:
            status = "reject"
            failure = "insufficient_eligible"
            receipt = None
            patch = None
            raise StopIteration("insufficient_eligible")
        formal_kwargs = _formal_identity_kwargs(formal_identity)
        plan = build_global_route_plan(
            routes,
            route_states=states,
            expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
            module_order=MODULE_UNIVERSE,
            top_m=config.top_m,
            require_projected_common_descent=REQUIRE_PROJECTED_COMMON_DESCENT,
            **formal_kwargs,
        )
        if len(plan.selected_routes) != config.top_m:
            status = "reject"
            failure = "insufficient_eligible"
            receipt = None
            patch = None
            raise StopIteration("insufficient_eligible")
        route_json_bytes += len(_json_bytes(plan))
        materialized_once: dict[str, int] = {name: 0 for name in MODULE_UNIVERSE}

        def snapshot(name: str) -> Any:
            return snapshot_module_qparams(modules[name])

        def module_hash(name: str) -> str:
            return _live_module_hash(modules[name], states[name])

        def apply(name: str, materialized: MaterializedSlice) -> None:
            materialized_once[name] += 1
            apply_materialized_to_module(modules[name], materialized)
            counts["apply_callbacks"] += 1

        def restore(name: str, snap: Any) -> None:
            restore_module_qparams(modules[name], snap)
            counts["restores"] += 1

        def local_gate(name: str, state: SliceState, materialized: MaterializedSlice) -> HardGateResult:
            counts["local_hard_gates"] += 1
            route = next(item for item in routes if item.module_name == name)
            x_selected = torch.cat(collector.hard_gate_x_cache[name]).to(LOGICAL_CUDA_DEVICE)
            y_selected = x_selected @ fp_weights[name].t()
            return validate_local_hard_gate(
                state=state,
                route=route,
                materialized=materialized,
                x=x_selected,
                y_float=y_selected,
                terminal_weight_grad=terminal_weight_grads[name],
            )

        def global_gate(materialized: Mapping[str, MaterializedSlice]) -> HardGateResult:
            counts["global_hard_gates"] += 1
            code_events = sum(len(next(route for route in routes if route.module_name == name).selected_code_indices) for name in materialized)
            scale_events = sum(len(next(route for route in routes if route.module_name == name).selected_scale_group_indices) for name in materialized)
            passed = code_events <= TOP_M * ROUTING_LIMITS.max_code_flips and scale_events <= TOP_M * ROUTING_LIMITS.max_scale_groups
            return HardGateResult(
                passed,
                "global_budget_pass" if passed else "global_budget_exceeded",
                metrics=(("selected_code_events", float(code_events)), ("selected_scale_events", float(scale_events))),
            )

        def packed_audit(name: str, materialized: MaterializedSlice) -> None:
            audit_real_packed_kernel(
                modules[name],
                collector.hard_gate_x_cache[name][0][: min(8, collector.hard_gate_x_cache[name][0].shape[0])],
                materialized.hard_weight,
                atol=config.kernel_audit_atol,
                rtol=config.kernel_audit_rtol,
            )
            counts["packed_audits"] += 1

        def true_terminal(_materialized: Mapping[str, MaterializedSlice]) -> float:
            counts["full_model_replays"] += 1
            values: list[float] = []
            with torch.no_grad():
                for row in construction:
                    ids = row.reshape(1, -1).to(LOGICAL_CUDA_DEVICE)
                    logits = model(input_ids=ids, use_cache=False).logits
                    values.append(float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).cpu().item()))
                    counts["replay_forward"] += 1
            return float(sum(values) / len(values))

        t0 = time.perf_counter()
        receipt = run_atomic_global_transaction(
            plan=plan,
            routes=routes,
            states=states,
            expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
            module_order=MODULE_UNIVERSE,
            top_m=config.top_m,
            require_projected_common_descent=REQUIRE_PROJECTED_COMMON_DESCENT,
            snapshot_module=snapshot,
            module_hash=module_hash,
            apply_materialized=apply,
            restore_module=restore,
            hard_gate=local_gate,
            global_hard_gate=global_gate,
            packed_kernel_audit=packed_audit,
            true_terminal_risk=true_terminal,
            true_terminal_start=float(sum(baseline_nll) / len(baseline_nll)),
            terminal_tolerance=config.terminal_tolerance,
            **formal_kwargs,
        )
        wall["transaction_and_replay"] = time.perf_counter() - t0
        validate_global_transaction_receipt(plan, receipt)
        status = receipt.status
        counts["materializations_receipt"] = receipt.counts.materializations
        patch = _make_sparse_patch(plan, receipt, routes=routes, formal_identity=formal_identity) if status == "global_commit" else None
        if patch is not None:
            validate_sparse_patch(patch, states=states)
        patch_json_bytes = 0 if patch is None else len(_json_bytes(patch))
        if any(materialized_once[name] > 1 for name in receipt.selected_modules):
            raise RuntimeError("selected module was materialized more than once")
        if counts["full_model_replays"] > 1 or counts["replay_forward"] not in (0, 3):
            raise RuntimeError("replay budget exceeded")
        if receipt.candidate_checkpoint_bytes != 0 or receipt.temporary_checkpoint_bytes != 0:
            raise RuntimeError("checkpoint bytes are forbidden")
    except StopIteration:
        pass
    except Exception as exc:
        failure = repr(exc)
        status = "hard_fail"
    finally:
        for name, module in modules.items():
            if name not in module_snapshots:
                continue
            try:
                restore_module_qparams(module, module_snapshots[name])
                final_raw_hashes[name] = raw_qparam_hashes(module)
            except Exception as exc:
                failure = _append_failure(failure, f"restore_failed:{name}:{exc!r}")
                status = "hard_fail"
        try:
            post_disk_hashes = {path: sha256_file(Path(path)) for path in pre_disk_hashes}
        except Exception as exc:
            failure = _append_failure(failure, f"post_disk_hash_failed:{exc!r}")
            status = "hard_fail"

    restored = bool(original_raw_hashes) and original_raw_hashes == final_raw_hashes
    disk_equal = bool(pre_disk_hashes) and pre_disk_hashes == post_disk_hashes
    result = {
        "runner": RUNNER_VERSION,
        "mode": "cuda_pilot",
        "status": status,
        "failure": failure,
        "protocol": protocol_manifest(config),
        "formal_identity": formal_identity,
        "control_diagnostics": controls,
        "counts": counts,
        "wall_seconds": {**wall, "total": time.perf_counter() - started},
        "receipt": None if receipt is None else dataclasses.asdict(receipt),
        "sparse_patch": patch,
        "streaming_statistics_hashes": streaming_statistics_hashes,
        "streaming_statistics_manifest_hash": _sha256_json(streaming_statistics_hashes),
        "pre_restore_hashes": original_raw_hashes,
        "post_restore_hashes": final_raw_hashes,
        "restored": restored,
        "disk_hashes_pre": pre_disk_hashes,
        "disk_hashes_post": post_disk_hashes,
        "disk_hashes_equal": disk_equal,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "cost_measurement_semantics": {
            "autograd_cuda_peak_increment_bytes": "max_memory_allocated_during_three_fold_forward_backward_minus_allocated_before_forward_backward",
            "temporary_x_cache_peak_bytes": "sum of all retained CPU hard-gate x cache storages across 7 modules and 3 folds",
            "terminal_grad_retained_bytes": "must remain zero; terminal gradients are streamed into accumulators in backward hooks",
        },
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
        "cost_counters": dataclasses.asdict(
            PilotCostCounters(
                cpu_rss_bytes=_rss_bytes(),
                cuda_allocated_peak_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                cuda_reserved_peak_bytes=int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
                wall_seconds=time.perf_counter() - started,
                full_forward_backward_passes=counts["full_forward_backward_passes"],
                full_model_replays=counts["full_model_replays"],
                replay_forwards=counts["replay_forward"],
                fp_weight_reads=fp_weight_reads,
                fp_weight_read_bytes=fp_weight_read_bytes,
                accumulator_bytes=accumulator_bytes,
                autograd_cuda_peak_increment_bytes=autograd_cuda_peak_increment_bytes,
                terminal_grad_retained_bytes=0,
                temporary_x_cache_peak_bytes=temporary_x_cache_peak_bytes,
                route_json_bytes=route_json_bytes,
                patch_json_bytes=patch_json_bytes,
                route_certificate_json_bytes=route_certificate_json_bytes,
                result_json_bytes=0,
                candidate_checkpoint_bytes=0,
                temporary_checkpoint_bytes=0,
            )
        ),
        "source_hashes": _source_hashes(),
    }
    enforce_postconditions(result, require_restore=True, require_disk_hashes=True)
    finalize_result_stable(result)
    write_json_exclusive(output_dir / "result.json", result)
    return result


def _load_config_from_args(args: argparse.Namespace) -> PilotConfig:
    return PilotConfig(anchor_model_dir=args.anchor_model_dir, fp_model_dir=args.fp_model_dir, manifest_path=args.manifest_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-model-dir", type=Path, default=ANCHOR_MODEL_DIR)
    parser.add_argument("--fp-model-dir", type=Path, default=FP_MODEL_DIR)
    parser.add_argument("--manifest-path", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    config = _load_config_from_args(args)
    if args.preflight_only:
        preflight = run_cpu_preflight(config, args.output_dir)
        payload = {"status": preflight.status, "output_dir": str(args.output_dir)}
    else:
        result = run_cuda_pilot(config, args.output_dir)
        payload = {"status": result["status"], "output_dir": str(args.output_dir), "selfhash": result["selfhash"]}
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
