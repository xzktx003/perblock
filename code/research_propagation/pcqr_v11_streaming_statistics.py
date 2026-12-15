#!/usr/bin/env python3
"""Fold-streaming sufficient statistics for AIR-PCQR V11 routing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math

import torch

from research_propagation.pareto_code_proximal_refinement import (
    ArrowheadPullbackMetric,
    SliceState,
    reconstruction_gradients,
    scale_invariant_two_objective_mgda_metric,
    tensor_sha256,
    terminal_weight_gradients,
    validate_materialized_slice,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_bicardinality_supports,
    validate_route_certificate,
)


STATISTICS_VERSION = "air_pcqr_v11_fold_streaming_statistics_v1"
STATISTICS_ACCUMULATION_CONTRACT = "fold_streaming_fp32_sum_statistics_v1"


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def group_arrowhead_metric_from_input_energy(
    state: SliceState,
    input_energy: torch.Tensor,
    *,
    damping: float,
) -> ArrowheadPullbackMetric:
    """Build the V10 group-arrowhead metric without retaining activations."""

    if damping <= 0 or not math.isfinite(damping):
        raise ValueError("damping must be finite and positive")
    state.assert_anchor_unchanged()
    validate_materialized_slice(state.anchor_spec, state.current)
    energy = input_energy.detach().to(device=state.current.hard_weight.device, dtype=torch.float32).reshape(-1)
    if energy.numel() != state.anchor_spec.codes.shape[1]:
        raise ValueError("input energy width does not match module input features")
    if not torch.isfinite(energy).all() or torch.any(energy < 0):
        raise ValueError("input energy must be finite and non-negative")

    h_in = energy.repeat(state.anchor_spec.codes.shape[0], 1)
    h_group = h_in.reshape(
        state.anchor_spec.codes.shape[0],
        state.anchor_spec.groups,
        state.anchor_spec.group_size,
    )
    weight_group = state.current.hard_weight.float().reshape_as(h_group)
    scale_group = state.anchor_spec.expand_group_tensor(state.current.scales).float().reshape_as(h_group)
    d = h_group * scale_group.square() + damping
    c = h_group * scale_group * weight_group
    a = torch.sum(h_group * weight_group.square(), dim=2) + damping
    return ArrowheadPullbackMetric(d, c, a, state.anchor_spec.group_size)


@dataclasses.dataclass
class FoldStreamingRouteAccumulator:
    source_current_hash: str
    anchor_spec_hash: str
    code_coordinate_count: int
    scale_coordinate_count: int
    input_feature_count: int
    storage_device: str
    input_energy: torch.Tensor
    reconstruction_qparam_gradient: torch.Tensor
    terminal_qparam_gradient_sum: torch.Tensor
    reconstruction_folds: int = 0
    terminal_folds: int = 0
    reconstruction_tokens: int = 0
    reconstruction_fold_tokens: tuple[int, ...] = ()
    terminal_fold_tokens: tuple[int, ...] = ()

    @classmethod
    def create(
        cls,
        state: SliceState,
        *,
        storage_device: str | torch.device = "cpu",
    ) -> FoldStreamingRouteAccumulator:
        state.assert_anchor_unchanged()
        device = torch.device(storage_device)
        qparam_count = state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel()
        return cls(
            source_current_hash=state.current_hash(),
            anchor_spec_hash=state.anchor_spec.spec_hash(),
            code_coordinate_count=state.anchor_spec.codes.numel(),
            scale_coordinate_count=state.anchor_spec.scales.numel(),
            input_feature_count=state.anchor_spec.codes.shape[1],
            storage_device=str(device),
            input_energy=torch.zeros(state.anchor_spec.codes.shape[1], dtype=torch.float32, device=device),
            reconstruction_qparam_gradient=torch.zeros(qparam_count, dtype=torch.float32, device=device),
            terminal_qparam_gradient_sum=torch.zeros(qparam_count, dtype=torch.float32, device=device),
        )

    def _validate_state(self, state: SliceState) -> None:
        state.assert_anchor_unchanged()
        if state.current_hash() != self.source_current_hash:
            raise ValueError("streaming statistics source current state drifted")
        if state.anchor_spec.spec_hash() != self.anchor_spec_hash:
            raise ValueError("streaming statistics anchor spec drifted")
        if state.anchor_spec.codes.numel() != self.code_coordinate_count:
            raise ValueError("streaming statistics code geometry drifted")
        if state.anchor_spec.scales.numel() != self.scale_coordinate_count:
            raise ValueError("streaming statistics scale geometry drifted")

    def _validate_statistics_buffers(self) -> None:
        expected = {
            "input_energy": (self.input_energy, (self.input_feature_count,)),
            "reconstruction_qparam_gradient": (
                self.reconstruction_qparam_gradient,
                (self.code_coordinate_count + self.scale_coordinate_count,),
            ),
            "terminal_qparam_gradient_sum": (
                self.terminal_qparam_gradient_sum,
                (self.code_coordinate_count + self.scale_coordinate_count,),
            ),
        }
        expected_device = torch.device(self.storage_device)
        for name, (tensor, shape) in expected.items():
            if tensor.dtype != torch.float32 or tensor.device != expected_device or tuple(tensor.shape) != shape:
                raise ValueError(f"streaming statistics {name} buffer contract drifted")
            if not tensor.is_contiguous() or tensor.storage_offset() != 0:
                raise ValueError(f"streaming statistics {name} must own a contiguous zero-offset buffer")
            expected_bytes = tensor.numel() * tensor.element_size()
            if tensor.untyped_storage().nbytes() != expected_bytes:
                raise ValueError(f"streaming statistics {name} retains storage beyond its sufficient statistic")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"streaming statistics {name} must be finite")
        if torch.any(self.input_energy < 0):
            raise ValueError("streaming statistics input energy must be non-negative")

    def add_reconstruction_fold(
        self,
        state: SliceState,
        *,
        x: torch.Tensor,
        y_float: torch.Tensor,
    ) -> None:
        self._validate_state(state)
        self._validate_statistics_buffers()
        gradient = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
        energy = torch.sum(x.float().square(), dim=0)
        if not torch.isfinite(gradient).all() or not torch.isfinite(energy).all():
            raise ValueError("reconstruction fold produced non-finite statistics")
        self.reconstruction_qparam_gradient.add_(
            gradient.detach().to(device=self.reconstruction_qparam_gradient.device, dtype=torch.float32)
        )
        self.input_energy.add_(energy.detach().to(device=self.input_energy.device, dtype=torch.float32))
        self.reconstruction_folds += 1
        self.reconstruction_tokens += int(x.shape[0])
        self.reconstruction_fold_tokens += (int(x.shape[0]),)

    def add_terminal_fold(
        self,
        state: SliceState,
        *,
        terminal_weight_grad: torch.Tensor,
        token_count: int,
    ) -> None:
        self._validate_state(state)
        self._validate_statistics_buffers()
        if token_count <= 0:
            raise ValueError("terminal fold token_count must be positive")
        gradient = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
        if not torch.isfinite(gradient).all():
            raise ValueError("terminal fold produced non-finite statistics")
        self.terminal_qparam_gradient_sum.add_(
            gradient.detach().to(device=self.terminal_qparam_gradient_sum.device, dtype=torch.float32)
        )
        self.terminal_folds += 1
        self.terminal_fold_tokens += (int(token_count),)

    def summary(self) -> dict[str, object]:
        self._validate_statistics_buffers()
        return {
            "statistics_version": STATISTICS_VERSION,
            "statistics_accumulation_contract": STATISTICS_ACCUMULATION_CONTRACT,
            "source_current_hash": self.source_current_hash,
            "anchor_spec_hash": self.anchor_spec_hash,
            "code_coordinate_count": self.code_coordinate_count,
            "scale_coordinate_count": self.scale_coordinate_count,
            "input_feature_count": self.input_feature_count,
            "storage_device": self.storage_device,
            "reconstruction_folds": self.reconstruction_folds,
            "terminal_folds": self.terminal_folds,
            "reconstruction_tokens": self.reconstruction_tokens,
            "reconstruction_fold_tokens": self.reconstruction_fold_tokens,
            "terminal_fold_tokens": self.terminal_fold_tokens,
            "input_energy_hash": tensor_sha256(self.input_energy),
            "reconstruction_qparam_gradient_hash": tensor_sha256(self.reconstruction_qparam_gradient),
            "terminal_qparam_gradient_sum_hash": tensor_sha256(self.terminal_qparam_gradient_sum),
            "dense_activation_bytes_retained": 0,
            "accumulator_bytes": int(
                self.input_energy.untyped_storage().nbytes()
                + self.reconstruction_qparam_gradient.untyped_storage().nbytes()
                + self.terminal_qparam_gradient_sum.untyped_storage().nbytes()
            ),
        }

    def statistics_hash(self) -> str:
        return _canonical_hash(self.summary())

    def route(
        self,
        *,
        module_name: str,
        state: SliceState,
        limits: RoutingLimits,
        damping: float,
        terminal_reduction: str = "mean",
        abs_norm_eps: float = 1e-12,
        rel_norm_eps: float = 0.0,
    ) -> BicardinalityRouteCertificate:
        self._validate_state(state)
        self._validate_statistics_buffers()
        if self.reconstruction_folds <= 0 or self.terminal_folds <= 0:
            raise ValueError("streaming route requires reconstruction and terminal folds")
        if self.reconstruction_folds != self.terminal_folds:
            raise ValueError("reconstruction and terminal fold counts must match")
        if self.reconstruction_fold_tokens != self.terminal_fold_tokens:
            raise ValueError("reconstruction and terminal fold token counts must match")
        if terminal_reduction not in {"mean", "sum"}:
            raise ValueError("terminal_reduction must be 'mean' or 'sum'")
        metric = group_arrowhead_metric_from_input_energy(state, self.input_energy, damping=damping)
        device = metric.d.device
        g_r = self.reconstruction_qparam_gradient.to(device=device, dtype=torch.float32)
        terminal_gradient = self.terminal_qparam_gradient_sum
        if terminal_reduction == "mean":
            terminal_gradient = terminal_gradient / self.terminal_folds
        g_t = terminal_gradient.to(device=device, dtype=torch.float32)
        mgda = scale_invariant_two_objective_mgda_metric(
            g_r,
            g_t,
            metric,
            abs_norm_eps=abs_norm_eps,
            rel_norm_eps=rel_norm_eps,
        )
        if not mgda.accepted:
            raise ValueError(f"scale-invariant MGDA did not produce common descent: {mgda.reason}")
        return route_bicardinality_supports(
            module_name=module_name,
            state=state,
            mgda=mgda,
            metric=metric,
            limits=limits,
            reconstruction_qparam_grad=g_r,
            terminal_qparam_grad=g_t,
            statistics_reduction_contract=f"{STATISTICS_ACCUMULATION_CONTRACT}:terminal_fold_{terminal_reduction}",
            routing_statistics_hash=self.statistics_hash(),
        )


def validate_streaming_route_certificate(
    *,
    module_name: str,
    state: SliceState,
    accumulator: FoldStreamingRouteAccumulator,
    certificate: BicardinalityRouteCertificate,
    terminal_reduction: str,
) -> None:
    """Bind a route certificate to its independently retained fold statistics."""

    if terminal_reduction not in {"mean", "sum"}:
        raise ValueError("terminal_reduction must be 'mean' or 'sum'")
    accumulator._validate_state(state)
    accumulator._validate_statistics_buffers()
    if certificate.module_name != module_name:
        raise ValueError("streaming route certificate module name mismatch")
    expected_contract = f"{STATISTICS_ACCUMULATION_CONTRACT}:terminal_fold_{terminal_reduction}"
    if certificate.statistics_reduction_contract != expected_contract:
        raise ValueError("streaming route certificate reduction contract mismatch")
    if certificate.routing_statistics_hash != accumulator.statistics_hash():
        raise ValueError("streaming route certificate statistics hash mismatch")
    validate_route_certificate(state, certificate)
