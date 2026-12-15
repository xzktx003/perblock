"""CPU gate for PCQR-V9.3 Pareto code-space proximal refinement.

This file is a CPU-only mathematical gate for packed W3 toy slices.  It is not
a CUDA path, not packed checkpoint IO, and not a real-model quality claim.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import torch


_TRIAL_BUILDER_TOKEN = object()


def _require_tensor(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not torch.isfinite(tensor.float()).all():
        raise ValueError(f"{name} contains NaN or Inf")


def _require_same_shape(name: str, lhs: torch.Tensor, rhs: torch.Tensor) -> None:
    if lhs.shape != rhs.shape:
        raise ValueError(f"{name} shape mismatch: {tuple(lhs.shape)} vs {tuple(rhs.shape)}")


def _shares_storage(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    return lhs.numel() > 0 and rhs.numel() > 0 and lhs.untyped_storage().data_ptr() == rhs.untyped_storage().data_ptr()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash raw tensor storage bytes; BF16 uses its uint16 payload exactly."""

    contiguous = tensor.detach().cpu().contiguous()
    if contiguous.dtype is torch.bfloat16:
        raw = contiguous.view(torch.uint16).numpy().tobytes()
    else:
        raw = contiguous.numpy().tobytes()
    header = f"{tuple(contiguous.shape)}|{contiguous.dtype}|".encode("utf-8")
    return hashlib.sha256(header + raw).hexdigest()


def _hash_strings(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def _hash_tensor_payload(tensor: torch.Tensor) -> str:
    return tensor_sha256(tensor.detach().cpu().contiguous())


def _hash_float(value: float | None) -> str:
    return "None" if value is None else f"{float(value):.17g}"


def round_ste_surrogate(offset: torch.Tensor) -> torch.Tensor:
    """Hard-round forward value with identity surrogate gradient."""

    _require_tensor("offset", offset)
    return offset + (torch.round(offset) - offset).detach()


@dataclass(frozen=True)
class AnchorW3:
    """Immutable packed-W3 qparam slice.

    ``deployment_dtype`` is the tensor dtype used for deployed dequantized
    weights.  The default mirrors the torch backend path used elsewhere in the
    repo: native scale multiply, cast to BF16, then float for CPU auditing.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    qzeros: torch.Tensor
    group_size: int
    qmin: int = 0
    qmax: int = 7
    deployment_dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.group_size <= 0:
            raise ValueError("group_size must be positive")
        if self.qmin >= self.qmax:
            raise ValueError("qmin must be smaller than qmax")
        _require_tensor("codes", self.codes)
        _require_tensor("scales", self.scales)
        _require_tensor("qzeros", self.qzeros)
        if self.codes.ndim != 2:
            raise ValueError("codes must have shape (out_features, in_features)")
        if self.scales.ndim != 2 or self.qzeros.ndim != 2:
            raise ValueError("scales and qzeros must have shape (out_features, groups)")
        out_features, in_features = self.codes.shape
        if in_features % self.group_size != 0:
            raise ValueError("in_features must be divisible by group_size")
        groups = in_features // self.group_size
        if self.scales.shape != (out_features, groups) or self.qzeros.shape != (out_features, groups):
            raise ValueError("scales/qzeros must match (out_features, in_features // group_size)")
        if not torch.allclose(self.codes.float(), torch.round(self.codes.float())):
            raise ValueError("anchor codes must be integer-valued")
        if int(self.codes.min().item()) < self.qmin or int(self.codes.max().item()) > self.qmax:
            raise ValueError("anchor codes are outside the W3 code range")
        if torch.any(self.scales.float() == 0):
            raise ValueError("anchor scales must be finite and nonzero")
        if not torch.allclose(self.qzeros.float(), torch.round(self.qzeros.float())):
            raise ValueError("qzeros must be integer-valued")
        if self.deployment_dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            raise ValueError("deployment_dtype must be a floating dtype")

    @property
    def groups(self) -> int:
        return self.scales.shape[1]

    def expand_group_tensor(self, grouped: torch.Tensor) -> torch.Tensor:
        _require_same_shape("group tensor", grouped, self.scales)
        return grouped.repeat_interleave(self.group_size, dim=1)

    def spec_hash(self) -> str:
        return _hash_strings(
            tensor_sha256(self.codes),
            tensor_sha256(self.scales),
            tensor_sha256(self.qzeros),
            str(self.group_size),
            str(self.qmin),
            str(self.qmax),
            str(self.deployment_dtype),
        )

    def materialize_anchor(self) -> "MaterializedSlice":
        return materialize_w3_slice(
            self,
            torch.zeros_like(self.codes, dtype=torch.float32),
            torch.zeros_like(self.scales, dtype=torch.float32),
        )


@dataclass(frozen=True)
class MaterializedSlice:
    codes: torch.Tensor
    scales: torch.Tensor
    qzeros: torch.Tensor
    hard_weight: torch.Tensor
    surrogate_weight: torch.Tensor

    @property
    def weight(self) -> torch.Tensor:
        return self.hard_weight


def _deployment_dequant(anchor: AnchorW3, codes: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor) -> torch.Tensor:
    _require_same_shape("codes/anchor", codes, anchor.codes)
    _require_same_shape("scales/anchor", scales, anchor.scales)
    _require_same_shape("qzeros/anchor", qzeros, anchor.qzeros)
    native_scale = anchor.expand_group_tensor(scales)
    native_zero = anchor.expand_group_tensor(qzeros).to(dtype=native_scale.dtype)
    native_code = codes.to(dtype=native_scale.dtype)
    return (native_scale * (native_code - native_zero)).to(anchor.deployment_dtype)


def _hard_weight_float(anchor: AnchorW3, codes: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor) -> torch.Tensor:
    return _deployment_dequant(anchor, codes, scales, qzeros).float()


def validate_materialized_slice(
    anchor: AnchorW3,
    materialized: MaterializedSlice,
    *,
    reference_qzeros: torch.Tensor | None = None,
    require_storage_dtype: bool = True,
) -> None:
    _require_tensor("codes", materialized.codes)
    _require_tensor("scales", materialized.scales)
    _require_tensor("qzeros", materialized.qzeros)
    _require_tensor("hard_weight", materialized.hard_weight)
    _require_tensor("surrogate_weight", materialized.surrogate_weight)
    _require_same_shape("codes/anchor", materialized.codes, anchor.codes)
    _require_same_shape("scales/anchor", materialized.scales, anchor.scales)
    _require_same_shape("qzeros/anchor", materialized.qzeros, anchor.qzeros)
    _require_same_shape("hard_weight/anchor", materialized.hard_weight, anchor.codes.float())
    _require_same_shape("surrogate_weight/anchor", materialized.surrogate_weight, anchor.codes.float())
    if require_storage_dtype and materialized.codes.dtype != anchor.codes.dtype:
        raise ValueError("materialized codes dtype must match anchor storage dtype")
    if require_storage_dtype and materialized.scales.dtype != anchor.scales.dtype:
        raise ValueError("materialized scales dtype must match anchor storage dtype")
    if require_storage_dtype and materialized.qzeros.dtype != anchor.qzeros.dtype:
        raise ValueError("materialized qzeros dtype must match anchor storage dtype")
    if not torch.allclose(materialized.codes.float(), torch.round(materialized.codes.float())):
        raise ValueError("materialized codes must be integer-valued")
    if int(materialized.codes.min().item()) < anchor.qmin or int(materialized.codes.max().item()) > anchor.qmax:
        raise ValueError("materialized codes are outside the W3 code range")
    if torch.any(materialized.scales.float() == 0):
        raise ValueError("materialized scales must be finite and nonzero")
    if torch.any(torch.sign(materialized.scales.float()) != torch.sign(anchor.scales.float())):
        raise ValueError("materialized scales must preserve anchor scale signs")
    reference = anchor.qzeros if reference_qzeros is None else reference_qzeros
    if not torch.equal(materialized.qzeros.detach().cpu(), reference.detach().cpu()):
        raise ValueError("materialized qzeros must remain fixed")
    recomputed = _hard_weight_float(anchor, materialized.codes, materialized.scales, materialized.qzeros)
    if not torch.equal(materialized.hard_weight.detach().cpu(), recomputed.detach().cpu()):
        raise ValueError("materialized hard_weight is not exactly consistent with deployment dequant")


def materialize_w3_slice(anchor: AnchorW3, nu: torch.Tensor, sigma: torch.Tensor) -> MaterializedSlice:
    """Materialize group-valid W3 QDQ, casting scale storage before dequant."""

    _require_tensor("nu", nu)
    _require_tensor("sigma", sigma)
    _require_same_shape("nu/codes", nu, anchor.codes)
    _require_same_shape("sigma/scales", sigma, anchor.scales)
    hard_codes = torch.clamp(anchor.codes.long() + torch.round(nu.float()).long(), anchor.qmin, anchor.qmax).to(
        dtype=anchor.codes.dtype
    )
    ste_codes = torch.clamp(anchor.codes.float() + round_ste_surrogate(nu.float()), anchor.qmin, anchor.qmax)
    scale_storage = (anchor.scales.float() * torch.exp(sigma.float())).to(dtype=anchor.scales.dtype)
    qzeros = anchor.qzeros.detach().clone()
    hard_weight = _hard_weight_float(anchor, hard_codes, scale_storage, qzeros).detach().clone()
    scale_expanded = anchor.expand_group_tensor(scale_storage).float()
    qzero_expanded = anchor.expand_group_tensor(qzeros).float()
    surrogate_weight = (ste_codes - qzero_expanded) * scale_expanded
    out = MaterializedSlice(hard_codes.detach().clone(), scale_storage.detach().clone(), qzeros, hard_weight, surrogate_weight)
    validate_materialized_slice(anchor, out)
    return out


def materialize_w3_slice_from_storage(
    anchor: AnchorW3,
    codes: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
) -> MaterializedSlice:
    """Materialize an already-cast storage state exactly.

    V10 uses this path after analytically choosing signed scale storage values:
    the stored scale tensor is the certificate-bearing object, so it must not
    be regenerated through a second exp/cast round trip.
    """

    _require_tensor("codes", codes)
    _require_tensor("scales", scales)
    _require_same_shape("codes/anchor", codes, anchor.codes)
    _require_same_shape("scales/anchor", scales, anchor.scales)
    hard_codes = codes.detach().clone().to(dtype=anchor.codes.dtype)
    storage_scales = scales.detach().clone().to(dtype=anchor.scales.dtype)
    storage_qzeros = anchor.qzeros.detach().clone() if qzeros is None else qzeros.detach().clone().to(dtype=anchor.qzeros.dtype)
    hard_weight = _hard_weight_float(anchor, hard_codes, storage_scales, storage_qzeros).detach().clone()
    surrogate_weight = hard_weight.detach().clone()
    out = MaterializedSlice(hard_codes, storage_scales, storage_qzeros, hard_weight, surrogate_weight)
    validate_materialized_slice(anchor, out)
    return out


@dataclass(frozen=True)
class MGDAResult:
    accepted: bool
    reason: str
    lambd: float
    direction: torch.Tensor
    combined_gradient: torch.Tensor
    g_r_dot_d: float
    g_t_dot_d: float
    denominator: float
    kkt_stationarity: float
    kkt_checked: bool
    common_descent: bool
    normalization_mode: str = "raw"
    dual_norm_r: float = 0.0
    dual_norm_t: float = 0.0
    dual_norm_floor: float = 0.0
    active_r: bool = True
    active_t: bool = True
    normalized_g_r_dot_d: float = 0.0
    normalized_g_t_dot_d: float = 0.0


class MetricOperator:
    def solve(self, vector: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def inner_inv(self, lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return torch.sum(lhs.float() * self.solve(rhs).float())


@dataclass(frozen=True)
class DiagonalMetric(MetricOperator):
    diag: torch.Tensor

    def __post_init__(self) -> None:
        _require_tensor("diag", self.diag)
        if not (self.diag.float() > 0).all():
            raise ValueError("diag must be strictly positive")

    def solve(self, vector: torch.Tensor) -> torch.Tensor:
        _require_same_shape("vector/diag", vector, self.diag)
        return vector.float() / self.diag.float()


@dataclass(frozen=True)
class ArrowheadPullbackMetric(MetricOperator):
    """Group-arrowhead approximation of ``J^T H_resp J + damping I``."""

    d: torch.Tensor
    c: torch.Tensor
    a: torch.Tensor
    group_size: int

    def __post_init__(self) -> None:
        _require_tensor("d", self.d)
        _require_tensor("c", self.c)
        _require_tensor("a", self.a)
        if self.group_size <= 0:
            raise ValueError("group_size must be positive")
        if self.d.shape != self.c.shape or self.d.ndim != 3:
            raise ValueError("d/c must have shape (out_features, groups, group_size)")
        if self.a.shape != self.d.shape[:2]:
            raise ValueError("a must have shape (out_features, groups)")
        if not (self.d.float() > 0).all():
            raise ValueError("arrowhead D must be positive")
        if not (self.schur().float() > 0).all():
            raise ValueError("arrowhead Schur complement must be positive")

    @property
    def codes_shape(self) -> tuple[int, int]:
        return (self.d.shape[0], self.d.shape[1] * self.group_size)

    @property
    def scales_shape(self) -> tuple[int, int]:
        return tuple(self.a.shape)  # type: ignore[return-value]

    @property
    def numel(self) -> int:
        return int(self.d.numel() + self.a.numel())

    def schur(self) -> torch.Tensor:
        return self.a.float() - torch.sum(self.c.float().square() / self.d.float(), dim=2)

    def schur_formula(self, h: torch.Tensor, w: torch.Tensor, s: torch.Tensor, damping: float) -> torch.Tensor:
        """Explicit SPD formula: mu + sum h*w^2*mu/(h*s^2+mu)."""

        return damping + torch.sum(h.float() * w.float().square() * damping / (h.float() * s.float().square() + damping), dim=2)

    def split(self, vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if vector.numel() != self.numel:
            raise ValueError(f"vector has {vector.numel()} elements, expected {self.numel}")
        flat = vector.float().reshape(-1)
        code_numel = self.d.numel()
        code = flat[:code_numel].reshape_as(self.d)
        scale = flat[code_numel:].reshape_as(self.a)
        return code, scale

    def join(self, code: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.cat([code.reshape(-1), scale.reshape(-1)])

    def solve(self, vector: torch.Tensor) -> torch.Tensor:
        b_code, b_scale = self.split(vector)
        d = self.d.float()
        c = self.c.float()
        schur = self.schur()
        sigma = (b_scale.float() - torch.sum(c * b_code.float() / d, dim=2)) / schur
        code = (b_code.float() - c * sigma.unsqueeze(-1)) / d
        return self.join(code, sigma)

    def dense_matrix(self) -> torch.Tensor:
        mat = torch.zeros((self.numel, self.numel), dtype=torch.float64)
        cursor = 0
        scale_cursor = self.d.numel()
        for row in range(self.d.shape[0]):
            for group in range(self.d.shape[1]):
                code_indices = list(range(cursor, cursor + self.group_size))
                scale_index = scale_cursor + row * self.d.shape[1] + group
                for local, idx in enumerate(code_indices):
                    mat[idx, idx] = float(self.d[row, group, local])
                    mat[idx, scale_index] = float(self.c[row, group, local])
                    mat[scale_index, idx] = float(self.c[row, group, local])
                mat[scale_index, scale_index] = float(self.a[row, group])
                cursor += self.group_size
        return mat


def two_objective_mgda_metric(
    g_r: torch.Tensor,
    g_t: torch.Tensor,
    metric: MetricOperator,
    *,
    eps: float = 1e-12,
    boundary_tol: float = 1e-9,
) -> MGDAResult:
    _require_tensor("g_r", g_r)
    _require_tensor("g_t", g_t)
    _require_same_shape("g_r/g_t", g_r, g_t)
    zeros = torch.zeros_like(g_r.float())
    if float(g_r.float().norm().item()) <= eps or float(g_t.float().norm().item()) <= eps:
        return MGDAResult(False, "zero_gradient_rejected", 0.0, zeros, zeros, 0.0, 0.0, 0.0, 0.0, True, False)
    diff = g_r.float() - g_t.float()
    denominator_t = metric.inner_inv(diff, diff)
    denominator = float(denominator_t.item())
    if denominator <= eps:
        return MGDAResult(False, "near_degenerate_denominator_rejected", 0.0, zeros, zeros, 0.0, 0.0, denominator, denominator, True, False)
    numerator_t = metric.inner_inv(g_t.float(), g_t.float() - g_r.float())
    lambd_t = torch.clamp(numerator_t / denominator_t, 0.0, 1.0)
    lambd = float(lambd_t.item())
    combined = lambd_t * g_r.float() + (1.0 - lambd_t) * g_t.float()
    direction = -metric.solve(combined)
    g_r_dot_d = float(torch.sum(g_r.float() * direction).item())
    g_t_dot_d = float(torch.sum(g_t.float() * direction).item())
    stationarity = float(abs(metric.inner_inv(combined, diff).item()))
    common = g_r_dot_d < -eps and g_t_dot_d < -eps
    if lambd <= boundary_tol or lambd >= 1.0 - boundary_tol:
        return MGDAResult(False, "boundary_solution_rejected", lambd, direction, combined, g_r_dot_d, g_t_dot_d, denominator, stationarity, True, common)
    if not common:
        return MGDAResult(False, "no_common_descent_rejected", lambd, direction, combined, g_r_dot_d, g_t_dot_d, denominator, stationarity, True, False)
    return MGDAResult(True, "nonzero_common_descent", lambd, direction, combined, g_r_dot_d, g_t_dot_d, denominator, stationarity, True, True)


def _metric_dual_norm(gradient: torch.Tensor, metric: MetricOperator) -> float:
    solved = metric.solve(gradient.float())
    value = float(torch.sum(gradient.float().double() * solved.double()).item())
    if not math.isfinite(value) or value < 0:
        raise ValueError("metric dual norm square must be finite and non-negative")
    return math.sqrt(max(value, 0.0))


def scale_invariant_two_objective_mgda_metric(
    g_r: torch.Tensor,
    g_t: torch.Tensor,
    metric: MetricOperator,
    *,
    abs_norm_eps: float = 1e-12,
    rel_norm_eps: float = 0.0,
    eps: float = 1e-12,
    boundary_tol: float = 1e-9,
) -> MGDAResult:
    """Metric-dual normalized MGDA with conservative one-active handling."""

    _require_tensor("g_r", g_r)
    _require_tensor("g_t", g_t)
    _require_same_shape("g_r/g_t", g_r, g_t)
    if abs_norm_eps <= 0 or rel_norm_eps < 0:
        raise ValueError("normalization eps values must be non-negative with positive abs eps")
    zeros = torch.zeros_like(g_r.float())
    norm_r = _metric_dual_norm(g_r, metric)
    norm_t = _metric_dual_norm(g_t, metric)
    floor = max(float(abs_norm_eps), float(rel_norm_eps) * max(norm_r, norm_t, 1.0))
    active_r = norm_r > floor
    active_t = norm_t > floor
    if not active_r and not active_t:
        return MGDAResult(
            False,
            "scale_invariant_both_inactive_zero",
            0.0,
            zeros,
            zeros,
            0.0,
            0.0,
            0.0,
            0.0,
            True,
            False,
            "scale_invariant_dual_norm",
            norm_r,
            norm_t,
            floor,
            active_r,
            active_t,
            0.0,
            0.0,
        )
    if active_r and not active_t:
        normalized_r = g_r.float() / norm_r
        direction = -metric.solve(normalized_r)
        raw_r = float(torch.sum(g_r.float() * direction).item())
        raw_t = float(torch.sum(g_t.float() * direction).item())
        accepted = raw_r < -eps and raw_t <= eps
        return MGDAResult(
            accepted,
            "scale_invariant_one_active_r" if accepted else "scale_invariant_inactive_t_would_increase",
            1.0,
            direction,
            normalized_r,
            raw_r,
            raw_t,
            1.0,
            0.0,
            True,
            accepted,
            "scale_invariant_dual_norm",
            norm_r,
            norm_t,
            floor,
            active_r,
            active_t,
            float(torch.sum(normalized_r * direction).item()),
            0.0,
        )
    if active_t and not active_r:
        normalized_t = g_t.float() / norm_t
        direction = -metric.solve(normalized_t)
        raw_r = float(torch.sum(g_r.float() * direction).item())
        raw_t = float(torch.sum(g_t.float() * direction).item())
        accepted = raw_t < -eps and raw_r <= eps
        return MGDAResult(
            accepted,
            "scale_invariant_one_active_t" if accepted else "scale_invariant_inactive_r_would_increase",
            0.0,
            direction,
            normalized_t,
            raw_r,
            raw_t,
            1.0,
            0.0,
            True,
            accepted,
            "scale_invariant_dual_norm",
            norm_r,
            norm_t,
            floor,
            active_r,
            active_t,
            0.0,
            float(torch.sum(normalized_t * direction).item()),
        )

    normalized_r = g_r.float() / norm_r
    normalized_t = g_t.float() / norm_t
    normalized = two_objective_mgda_metric(normalized_r, normalized_t, metric, eps=eps, boundary_tol=boundary_tol)
    raw_r = float(torch.sum(g_r.float() * normalized.direction).item())
    raw_t = float(torch.sum(g_t.float() * normalized.direction).item())
    norm_r_dot = float(torch.sum(normalized_r * normalized.direction).item())
    norm_t_dot = float(torch.sum(normalized_t * normalized.direction).item())
    accepted = normalized.accepted and raw_r < -eps and raw_t < -eps and norm_r_dot < -eps and norm_t_dot < -eps
    reason = "scale_invariant_dual_active" if accepted else f"scale_invariant_rejected:{normalized.reason}"
    return MGDAResult(
        accepted,
        reason,
        normalized.lambd,
        normalized.direction,
        normalized.combined_gradient,
        raw_r,
        raw_t,
        normalized.denominator,
        normalized.kkt_stationarity,
        normalized.kkt_checked,
        accepted,
        "scale_invariant_dual_norm",
        norm_r,
        norm_t,
        floor,
        active_r,
        active_t,
        norm_r_dot,
        norm_t_dot,
    )


def closed_form_two_objective_mgda(g_r: torch.Tensor, g_t: torch.Tensor, metric_diag: torch.Tensor, **kwargs: float) -> MGDAResult:
    return two_objective_mgda_metric(g_r, g_t, DiagonalMetric(metric_diag), **kwargs)


def exact_response_sse_delta(x: torch.Tensor, residual_current: torch.Tensor, delta_weight: torch.Tensor) -> torch.Tensor:
    _require_tensor("x", x)
    _require_tensor("residual_current", residual_current)
    _require_tensor("delta_weight", delta_weight)
    if x.ndim != 2 or residual_current.ndim != 2 or delta_weight.ndim != 2:
        raise ValueError("x, residual_current, and delta_weight must be rank-2 tensors")
    response_delta = x.double() @ delta_weight.double().T
    return 2.0 * torch.sum(response_delta * residual_current.double()) + torch.sum(response_delta.square())


def direct_response_sse_delta(x: torch.Tensor, y_float: torch.Tensor, weight_current: torch.Tensor, weight_trial: torch.Tensor) -> torch.Tensor:
    current_residual = x.double() @ weight_current.double().T - y_float.double()
    trial_residual = x.double() @ weight_trial.double().T - y_float.double()
    return torch.sum(trial_residual.square()) - torch.sum(current_residual.square())


def _check_xy(anchor: AnchorW3, x: torch.Tensor, y_float: torch.Tensor) -> None:
    if x.ndim != 2 or y_float.ndim != 2:
        raise ValueError("x and y_float must be rank-2")
    if x.shape[1] != anchor.codes.shape[1] or y_float.shape != (x.shape[0], anchor.codes.shape[0]):
        raise ValueError("x/y_float shapes do not match slice")


def reconstruction_gradients(anchor: AnchorW3, materialized: MaterializedSlice, x: torch.Tensor, y_float: torch.Tensor) -> torch.Tensor:
    validate_materialized_slice(anchor, materialized)
    _check_xy(anchor, x, y_float)
    residual = x.float() @ materialized.hard_weight.float().T - y_float.float()
    grad_w = 2.0 * residual.T @ x.float()
    scales_expanded = anchor.expand_group_tensor(materialized.scales).float()
    grad_nu = grad_w * scales_expanded
    grad_sigma = (grad_w * materialized.hard_weight.float()).reshape(
        anchor.codes.shape[0], anchor.groups, anchor.group_size
    ).sum(dim=2)
    return torch.cat([grad_nu.reshape(-1), grad_sigma.reshape(-1)])


def terminal_weight_gradients(anchor: AnchorW3, materialized: MaterializedSlice, terminal_weight_grad: torch.Tensor) -> torch.Tensor:
    validate_materialized_slice(anchor, materialized)
    _require_same_shape("terminal_weight_grad/weight", terminal_weight_grad, materialized.hard_weight)
    grad_w = terminal_weight_grad.float()
    grad_nu = grad_w * anchor.expand_group_tensor(materialized.scales).float()
    grad_sigma = (grad_w * materialized.hard_weight.float()).reshape(
        anchor.codes.shape[0], anchor.groups, anchor.group_size
    ).sum(dim=2)
    return torch.cat([grad_nu.reshape(-1), grad_sigma.reshape(-1)])


def diagonal_pullback_metric(anchor: AnchorW3, materialized: MaterializedSlice, x: torch.Tensor, *, mu: float) -> torch.Tensor:
    if mu <= 0:
        raise ValueError("mu must be positive")
    validate_materialized_slice(anchor, materialized)
    h_in = torch.sum(x.float().square(), dim=0).repeat(anchor.codes.shape[0], 1)
    scales_expanded = anchor.expand_group_tensor(materialized.scales).float()
    metric_nu = h_in * scales_expanded.square() + mu
    metric_sigma = (h_in * materialized.hard_weight.float().square()).reshape(
        anchor.codes.shape[0], anchor.groups, anchor.group_size
    ).sum(dim=2) + mu
    return torch.cat([metric_nu.reshape(-1), metric_sigma.reshape(-1)])


def group_arrowhead_pullback_metric(anchor: AnchorW3, materialized: MaterializedSlice, x: torch.Tensor, *, damping: float) -> ArrowheadPullbackMetric:
    if damping <= 0:
        raise ValueError("damping must be positive")
    validate_materialized_slice(anchor, materialized)
    if x.ndim != 2 or x.shape[1] != anchor.codes.shape[1]:
        raise ValueError("x must have shape (batch, in_features)")
    h_in = torch.sum(x.float().square(), dim=0).repeat(anchor.codes.shape[0], 1)
    h_group = h_in.reshape(anchor.codes.shape[0], anchor.groups, anchor.group_size)
    w_group = materialized.hard_weight.float().reshape(anchor.codes.shape[0], anchor.groups, anchor.group_size)
    s_group = anchor.expand_group_tensor(materialized.scales).float().reshape_as(w_group)
    d = h_group * s_group.square() + damping
    c = h_group * s_group * w_group
    a = torch.sum(h_group * w_group.square(), dim=2) + damping
    return ArrowheadPullbackMetric(d, c, a, anchor.group_size)


@dataclass(frozen=True)
class HardBiasBound:
    max_element_error: float
    max_element_bound: float
    max_projection_rounding_error: float
    max_real_exp_remainder: float
    max_scale_storage_cast_error: float
    max_product_cast_error: float
    response_error_norm: float
    response_bound_norm: float
    tightness: float
    element_atol: float
    element_rtol: float
    response_atol: float
    response_rtol: float
    element_bound_satisfied: bool
    response_bound_satisfied: bool


def hard_materialization_bias_bound(
    anchor: AnchorW3,
    current: MaterializedSlice,
    trial_materialized: MaterializedSlice,
    continuous_target_step: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
    element_atol: float = 1e-10,
    element_rtol: float = 1e-9,
    response_atol: float = 1e-9,
    response_rtol: float = 1e-9,
) -> HardBiasBound:
    """Post-hoc bound for actual hard ΔW against original continuous target.

    ``continuous_target_step`` is the effective-alpha MGDA target in qparam
    coordinates, before budget projection and hard rounding.  The audit splits
    projection/rounding, real exp nonlinearity, scale-storage cast, and product
    cast terms.  It is not a terminal Hessian certificate.
    """

    validate_materialized_slice(anchor, current)
    validate_materialized_slice(anchor, trial_materialized, reference_qzeros=current.qzeros)
    if min(element_atol, element_rtol, response_atol, response_rtol) < 0:
        raise ValueError("bias audit tolerances must be non-negative")
    delta_nu, delta_sigma = _split_direction(anchor, continuous_target_step)
    delta_nu = delta_nu.double()
    delta_sigma = delta_sigma.double()
    s_current_group = current.scales.double()
    s_current = anchor.expand_group_tensor(current.scales).double()
    q_current = current.codes.double()
    z = anchor.expand_group_tensor(current.qzeros).double()
    q_cont = q_current + delta_nu
    q_hard = trial_materialized.codes.double()
    s_target_stored_group = trial_materialized.scales.double()
    s_target_stored = anchor.expand_group_tensor(trial_materialized.scales).double()
    s_target_cont_group = s_current_group * torch.exp(delta_sigma)
    s_target_cont = anchor.expand_group_tensor(s_target_cont_group).double()
    linear = s_current * delta_nu + (q_current - z) * anchor.expand_group_tensor(s_current_group * delta_sigma).double()
    current_no_cast = s_current * (q_current - z)
    target_cont_no_cast = s_target_cont * (q_cont - z)
    real_exp_remainder = (target_cont_no_cast - current_no_cast - linear).abs()
    projection_rounding = (s_target_cont * (q_hard - q_cont).abs()).abs()
    scale_storage_cast_error = (
        anchor.expand_group_tensor((s_target_stored_group - s_target_cont_group).abs()).double() * (q_hard - z).abs()
    )
    current_stored_product = s_current * (q_current - z)
    target_stored_product = s_target_stored * (q_hard - z)
    current_product_cast_error = (current.hard_weight.double() - current_stored_product).abs()
    target_product_cast_error = (trial_materialized.hard_weight.double() - target_stored_product).abs()
    product_cast_error = current_product_cast_error + target_product_cast_error
    actual = trial_materialized.hard_weight.double() - current.hard_weight.double()
    bound = projection_rounding + real_exp_remainder + scale_storage_cast_error + product_cast_error
    err = (actual - linear).abs()
    max_err = float(err.max().item())
    max_bound = float(bound.max().item())
    if x is None:
        response_err = max_err
        response_bound = max_bound
    else:
        response_err = float(torch.linalg.vector_norm(x.double() @ (actual - linear).T).item())
        response_bound = float(torch.linalg.vector_norm(torch.abs(x.double()) @ bound.T).item())
    element_ok = max_err <= max_bound + element_atol + element_rtol * max(max_bound, 1.0)
    response_ok = response_err <= response_bound + response_atol + response_rtol * max(response_bound, 1.0)
    return HardBiasBound(
        max_err,
        max_bound,
        float(projection_rounding.max().item()),
        float(real_exp_remainder.max().item()),
        float(scale_storage_cast_error.max().item()),
        float(product_cast_error.max().item()),
        response_err,
        response_bound,
        max_err / max(max_bound, 1e-30),
        element_atol,
        element_rtol,
        response_atol,
        response_rtol,
        bool(element_ok),
        bool(response_ok),
    )


@dataclass(frozen=True)
class TrustRegionLimits:
    step_code_flip: float
    anchor_code_flip: float
    step_response_ratio: float
    anchor_response_ratio: float
    eps: float = 1e-12
    max_step_scale_groups: int | None = None
    max_step_scale_fraction: float = math.inf
    max_anchor_scale_groups: int | None = None
    max_anchor_scale_fraction: float = math.inf
    max_step_abs_log_scale_drift: float = math.inf
    max_anchor_abs_log_scale_drift: float = math.inf

    def __post_init__(self) -> None:
        if min(self.step_code_flip, self.anchor_code_flip, self.step_response_ratio, self.anchor_response_ratio) < 0:
            raise ValueError("trust limits must be non-negative")
        if self.max_step_scale_groups is not None and self.max_step_scale_groups < 0:
            raise ValueError("max_step_scale_groups must be non-negative")
        if self.max_anchor_scale_groups is not None and self.max_anchor_scale_groups < 0:
            raise ValueError("max_anchor_scale_groups must be non-negative")
        scale_limits = (
            self.max_step_scale_fraction,
            self.max_anchor_scale_fraction,
            self.max_step_abs_log_scale_drift,
            self.max_anchor_abs_log_scale_drift,
        )
        if any(value < 0 for value in scale_limits):
            raise ValueError("scale trust limits must be non-negative")
        if self.eps <= 0:
            raise ValueError("eps must be positive")


@dataclass(frozen=True)
class RadiusPolicy:
    accept_threshold: float = 0.25
    high_threshold: float = 0.75
    min_pred_magnitude: float = 1e-8
    shrink: float = 0.5
    expand: float = 1.25
    min_radius: float = 1e-4
    max_radius: float = 2.0

    def __post_init__(self) -> None:
        if not (0 <= self.accept_threshold <= self.high_threshold):
            raise ValueError("radius thresholds must satisfy 0 <= accept <= high")
        if self.shrink <= 0 or self.shrink >= 1 or self.expand <= 1:
            raise ValueError("invalid shrink/expand factors")
        if self.min_radius <= 0 or self.max_radius < self.min_radius:
            raise ValueError("invalid radius range")
        if self.min_pred_magnitude <= 0:
            raise ValueError("min_pred_magnitude must be positive")


@dataclass(frozen=True)
class TrustGateResult:
    accepted: bool
    reason: str
    step_code_flip_count: int
    anchor_code_flip_count: int
    code_count: int
    step_code_flip: float
    anchor_code_flip: float
    step_response_numerator: float
    anchor_response_numerator: float
    response_denominator: float
    step_response_ratio: float
    anchor_response_ratio: float
    max_abs_scale_drift: float
    step_changed_scale_count: int
    anchor_changed_scale_count: int
    scale_group_count: int
    step_changed_scale_fraction: float
    anchor_changed_scale_fraction: float
    step_max_abs_log_scale_drift: float
    anchor_max_abs_log_scale_drift: float


def _code_flip_count(lhs: torch.Tensor, rhs: torch.Tensor) -> int:
    _require_same_shape("code flip operands", lhs, rhs)
    return int(torch.count_nonzero(lhs.long() != rhs.long()).item())


def _scale_change_contract(
    *,
    anchor_scales: torch.Tensor,
    current_scales: torch.Tensor,
    trial_scales: torch.Tensor,
) -> tuple[int, int, int, float, float, float, float]:
    _require_same_shape("anchor/current scales", anchor_scales, current_scales)
    _require_same_shape("anchor/trial scales", anchor_scales, trial_scales)
    count = max(int(anchor_scales.numel()), 1)
    step_count = int(torch.count_nonzero(trial_scales.detach().cpu() != current_scales.detach().cpu()).item())
    anchor_count = int(torch.count_nonzero(trial_scales.detach().cpu() != anchor_scales.detach().cpu()).item())
    step_log = torch.abs(torch.log(trial_scales.float() / current_scales.float()))
    anchor_log = torch.abs(torch.log(trial_scales.float() / anchor_scales.float()))
    return (
        step_count,
        anchor_count,
        count,
        step_count / count,
        anchor_count / count,
        float(step_log.max().item()),
        float(anchor_log.max().item()),
    )


def evaluate_trust_gates(
    *,
    x: torch.Tensor,
    fp_weight: torch.Tensor,
    anchor_weight: torch.Tensor,
    current_weight: torch.Tensor,
    trial_weight: torch.Tensor,
    anchor_codes: torch.Tensor,
    current_codes: torch.Tensor,
    trial_codes: torch.Tensor,
    anchor_scales: torch.Tensor,
    current_scales: torch.Tensor,
    trial_scales: torch.Tensor,
    limits: TrustRegionLimits,
) -> TrustGateResult:
    _require_same_shape("fp/anchor weight", fp_weight, anchor_weight)
    code_count = int(anchor_codes.numel())
    step_count = _code_flip_count(trial_codes, current_codes)
    anchor_count = _code_flip_count(trial_codes, anchor_codes)
    step_flip = 0.0 if code_count == 0 else step_count / code_count
    anchor_flip = 0.0 if code_count == 0 else anchor_count / code_count
    step_num = torch.sum((x.double() @ (trial_weight.double() - current_weight.double()).T).square())
    anchor_num = torch.sum((x.double() @ (trial_weight.double() - anchor_weight.double()).T).square())
    denom = torch.sum((x.double() @ (fp_weight.double() - anchor_weight.double()).T).square()) + limits.eps
    step_ratio = float((step_num / denom).item())
    anchor_ratio = float((anchor_num / denom).item())
    (
        step_scale_count,
        anchor_scale_count,
        scale_group_count,
        step_scale_fraction,
        anchor_scale_fraction,
        step_scale_drift,
        anchor_scale_drift,
    ) = _scale_change_contract(anchor_scales=anchor_scales, current_scales=current_scales, trial_scales=trial_scales)
    scale_drift = anchor_scale_drift
    checks = (
        (step_flip <= limits.step_code_flip, "step_code_flip_exceeded"),
        (anchor_flip <= limits.anchor_code_flip, "anchor_code_flip_exceeded"),
        (step_ratio <= limits.step_response_ratio, "step_response_trust_exceeded"),
        (anchor_ratio <= limits.anchor_response_ratio, "anchor_response_trust_exceeded"),
        (limits.max_step_scale_groups is None or step_scale_count <= limits.max_step_scale_groups, "step_scale_group_count_exceeded"),
        (step_scale_fraction <= limits.max_step_scale_fraction, "step_scale_fraction_exceeded"),
        (limits.max_anchor_scale_groups is None or anchor_scale_count <= limits.max_anchor_scale_groups, "anchor_scale_group_count_exceeded"),
        (anchor_scale_fraction <= limits.max_anchor_scale_fraction, "anchor_scale_fraction_exceeded"),
        (step_scale_drift <= limits.max_step_abs_log_scale_drift, "step_scale_drift_exceeded"),
        (anchor_scale_drift <= limits.max_anchor_abs_log_scale_drift, "anchor_scale_drift_exceeded"),
    )
    for ok, reason in checks:
        if not ok:
            return TrustGateResult(False, reason, step_count, anchor_count, code_count, step_flip, anchor_flip, float(step_num.item()), float(anchor_num.item()), float(denom.item()), step_ratio, anchor_ratio, scale_drift, step_scale_count, anchor_scale_count, scale_group_count, step_scale_fraction, anchor_scale_fraction, step_scale_drift, anchor_scale_drift)
    return TrustGateResult(True, "trust_gates_passed", step_count, anchor_count, code_count, step_flip, anchor_flip, float(step_num.item()), float(anchor_num.item()), float(denom.item()), step_ratio, anchor_ratio, scale_drift, step_scale_count, anchor_scale_count, scale_group_count, step_scale_fraction, anchor_scale_fraction, step_scale_drift, anchor_scale_drift)


@dataclass
class SliceState:
    anchor_spec: AnchorW3
    anchor: MaterializedSlice
    current: MaterializedSlice
    trust_radius: float = 1.0
    _anchor_initial_hash: str = field(init=False, repr=False)
    _anchor_spec_hash: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        validate_materialized_slice(self.anchor_spec, self.anchor)
        validate_materialized_slice(self.anchor_spec, self.current, reference_qzeros=self.anchor.qzeros)
        for name, lhs, rhs in (
            ("codes", self.anchor.codes, self.current.codes),
            ("scales", self.anchor.scales, self.current.scales),
            ("qzeros", self.anchor.qzeros, self.current.qzeros),
            ("hard_weight", self.anchor.hard_weight, self.current.hard_weight),
        ):
            if _shares_storage(lhs, rhs):
                raise ValueError(f"anchor and current {name} must not alias")
        object.__setattr__(self, "_anchor_initial_hash", self.anchor_hash())
        object.__setattr__(self, "_anchor_spec_hash", self.anchor_spec.spec_hash())

    def full_hash(self, materialized: MaterializedSlice) -> str:
        return _hash_strings(
            tensor_sha256(materialized.codes),
            tensor_sha256(materialized.scales),
            tensor_sha256(materialized.qzeros),
            tensor_sha256(materialized.hard_weight),
            self.anchor_spec.spec_hash(),
        )

    def current_hash(self) -> str:
        return self.full_hash(self.current)

    def anchor_hash(self) -> str:
        return self.full_hash(self.anchor)

    def assert_anchor_unchanged(self) -> None:
        if self.anchor_spec.spec_hash() != self._anchor_spec_hash or self.anchor_hash() != self._anchor_initial_hash:
            raise ValueError("anchor mutation detected")
        validate_materialized_slice(self.anchor_spec, self.anchor)


class TrialKind(str, Enum):
    NONZERO = "nonzero"
    ZERO = "zero"
    FALLBACK = "fallback"
    REJECT = "reject"
    ROLLBACK = "rollback"


@dataclass(frozen=True)
class ProximalTrial:
    materialized: MaterializedSlice
    continuous_terminal_delta: float
    alpha: float
    effective_alpha: float
    mgda: MGDAResult | None
    source_current_hash: str
    trial_hash: str
    certificate_hash: str
    continuous_target_step: torch.Tensor
    qparam_direction: torch.Tensor
    selected_code_indices: tuple[int, ...] = ()
    selected_code_directions: tuple[int, ...] = ()
    max_code_flips: int | None = None
    max_flip_fraction: float | None = None
    radius_at_build: float = 1.0
    builder_config: str = ""
    touched_code_budget_boundary: bool = False
    is_fallback: bool = False
    claimed_reconstruction_delta: float | None = None
    selected_scale_group_indices: tuple[int, ...] = ()
    realized_scale_step: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    scale_costs: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    max_scale_groups: int | None = None
    max_scale_fraction: float | None = None
    max_abs_log_scale_step: float | None = None
    touched_scale_budget_boundary: bool = False
    zero_objective: float | None = None
    trial_objective: float | None = None
    _builder_token: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class TrialReceipt:
    kind: TrialKind
    success: bool
    reason: str
    reconstruction_delta: float
    direct_reconstruction_delta: float
    delta_audit_abs_error: float
    delta_audit_relative_error: float
    continuous_terminal_delta: float
    hard_terminal_linear_delta: float
    trust: TrustGateResult | None
    anchor_hash_before: str
    anchor_hash_after: str
    current_hash_before: str
    current_hash_after: str
    trial_hash: str | None
    alpha: float
    mgda_lambda: float | None
    mgda_kkt_stationarity: float | None
    bias_tightness: float | None
    changed_scale_groups: int
    changed_scale_fraction: float
    certificate_hash: str | None
    radius_before: float
    radius_after: float
    rho: float | None
    decision: str
    true_terminal_start: float | None
    true_terminal_end: float | None
    true_terminal_calls: int
    rollback: bool


def _coordinates_from_materialized(anchor: AnchorW3, materialized: MaterializedSlice) -> tuple[torch.Tensor, torch.Tensor]:
    validate_materialized_slice(anchor, materialized)
    return materialized.codes.float() - anchor.codes.float(), torch.log(materialized.scales.float() / anchor.scales.float())


def _split_direction(anchor: AnchorW3, direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    expected = anchor.codes.numel() + anchor.scales.numel()
    if direction.numel() != expected:
        raise ValueError(f"direction has {direction.numel()} elements, expected {expected}")
    flat = direction.float().reshape(-1)
    n = anchor.codes.numel()
    return flat[:n].reshape_as(anchor.codes), flat[n:].reshape_as(anchor.scales)


def qparam_step_from_current_to_trial(anchor: AnchorW3, current: MaterializedSlice, trial: MaterializedSlice) -> torch.Tensor:
    validate_materialized_slice(anchor, current)
    validate_materialized_slice(anchor, trial, reference_qzeros=current.qzeros)
    code_step = trial.codes.float() - current.codes.float()
    scale_step = torch.log(trial.scales.float() / current.scales.float())
    return torch.cat([code_step.reshape(-1), scale_step.reshape(-1)])


def _mgda_summary_hash(mgda: MGDAResult | None) -> str:
    if mgda is None:
        return "mgda:none"
    return _hash_strings(
        str(mgda.accepted),
        mgda.reason,
        _hash_float(mgda.lambd),
        _hash_tensor_payload(mgda.direction.float()),
        _hash_tensor_payload(mgda.combined_gradient.float()),
        _hash_float(mgda.g_r_dot_d),
        _hash_float(mgda.g_t_dot_d),
        _hash_float(mgda.denominator),
        _hash_float(mgda.kkt_stationarity),
        str(mgda.common_descent),
        mgda.normalization_mode,
        _hash_float(mgda.dual_norm_r),
        _hash_float(mgda.dual_norm_t),
        _hash_float(mgda.dual_norm_floor),
        str(bool(mgda.active_r)),
        str(bool(mgda.active_t)),
        _hash_float(mgda.normalized_g_r_dot_d),
        _hash_float(mgda.normalized_g_t_dot_d),
    )


def trial_certificate_hash(
    *,
    materialized_hash: str,
    source_current_hash: str,
    continuous_target_step: torch.Tensor,
    projected_qparam_step: torch.Tensor,
    selected_code_indices: tuple[int, ...],
    selected_code_directions: tuple[int, ...],
    max_code_flips: int | None,
    max_flip_fraction: float | None,
    touched_code_budget_boundary: bool,
    radius_at_build: float,
    effective_alpha: float,
    alpha: float,
    mgda: MGDAResult | None,
    builder_config: str,
    continuous_terminal_delta: float = 0.0,
    selected_scale_group_indices: tuple[int, ...] = (),
    realized_scale_step: torch.Tensor | None = None,
    scale_costs: torch.Tensor | None = None,
    max_scale_groups: int | None = None,
    max_scale_fraction: float | None = None,
    max_abs_log_scale_step: float | None = None,
    touched_scale_budget_boundary: bool = False,
    zero_objective: float | None = None,
    trial_objective: float | None = None,
) -> str:
    empty = torch.empty(0)
    return _hash_strings(
        materialized_hash,
        source_current_hash,
        _hash_tensor_payload(continuous_target_step.float()),
        _hash_tensor_payload(projected_qparam_step.float()),
        repr(tuple(selected_code_indices)),
        repr(tuple(selected_code_directions)),
        repr(max_code_flips),
        repr(max_flip_fraction),
        str(bool(touched_code_budget_boundary)),
        _hash_float(radius_at_build),
        _hash_float(effective_alpha),
        _hash_float(alpha),
        _mgda_summary_hash(mgda),
        builder_config,
        _hash_float(continuous_terminal_delta),
        repr(tuple(selected_scale_group_indices)),
        _hash_tensor_payload(empty if realized_scale_step is None else realized_scale_step.float()),
        _hash_tensor_payload(empty if scale_costs is None else scale_costs.float()),
        repr(max_scale_groups),
        repr(max_scale_fraction),
        repr(max_abs_log_scale_step),
        str(bool(touched_scale_budget_boundary)),
        _hash_float(zero_objective),
        _hash_float(trial_objective),
    )


def changed_scale_group_count(current: MaterializedSlice, trial: MaterializedSlice) -> int:
    _require_same_shape("current/trial scales", current.scales, trial.scales)
    return int(torch.count_nonzero(current.scales.detach().cpu() != trial.scales.detach().cpu()).item())


def arrowhead_quadratic_objective(metric: ArrowheadPullbackMetric, z_step: torch.Tensor, target_step: torch.Tensor) -> float:
    """Return ``0.5 * (z - target)^T M (z - target)`` for the arrowhead metric."""

    z_code, z_scale = metric.split(z_step)
    t_code, t_scale = metric.split(target_step)
    residual_code = (z_code - t_code).double()
    residual_scale = (z_scale - t_scale).double()
    d = metric.d.double()
    c = metric.c.double()
    a = metric.a.double()
    value = 0.5 * torch.sum(d * residual_code.square())
    value = value + torch.sum(c * residual_code * residual_scale.unsqueeze(-1))
    value = value + 0.5 * torch.sum(a * residual_scale.square())
    return float(value.item())


def continuous_terminal_delta_from_target(raw_terminal_qparam_grad: torch.Tensor, continuous_target_step: torch.Tensor) -> float:
    _require_same_shape("terminal gradient/target step", raw_terminal_qparam_grad, continuous_target_step)
    return float(torch.sum(raw_terminal_qparam_grad.float() * continuous_target_step.float()).item())


def build_direct_proximal_trial(
    state: SliceState,
    mgda: MGDAResult,
    *,
    alpha: float,
    continuous_terminal_delta: float,
) -> ProximalTrial:
    if not (mgda.accepted and mgda.common_descent):
        raise ValueError("build_direct_proximal_trial requires accepted common-descent MGDA")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    state.assert_anchor_unchanged()
    nu, sigma = _coordinates_from_materialized(state.anchor_spec, state.current)
    d_nu, d_sigma = _split_direction(state.anchor_spec, mgda.direction)
    continuous_target_step = alpha * mgda.direction.detach().clone().float()
    materialized = materialize_w3_slice(state.anchor_spec, nu + alpha * d_nu, sigma + alpha * d_sigma)
    projected_step = qparam_step_from_current_to_trial(state.anchor_spec, state.current, materialized)
    projected_code = projected_step[: state.anchor_spec.codes.numel()]
    selected_indices = tuple(int(i) for i in torch.nonzero(projected_code, as_tuple=False).flatten().tolist())
    selected_directions = tuple(int(torch.sign(projected_code[i]).item()) for i in selected_indices)
    source_hash = state.current_hash()
    materialized_hash = state.full_hash(materialized)
    certificate = trial_certificate_hash(
        materialized_hash=materialized_hash,
        source_current_hash=source_hash,
        continuous_target_step=continuous_target_step,
        projected_qparam_step=projected_step,
        selected_code_indices=selected_indices,
        selected_code_directions=selected_directions,
        max_code_flips=None,
        max_flip_fraction=None,
        touched_code_budget_boundary=False,
        radius_at_build=state.trust_radius,
        effective_alpha=float(alpha),
        alpha=float(alpha),
        mgda=mgda,
        builder_config="direct_proximal_v93",
        continuous_terminal_delta=float(continuous_terminal_delta),
    )
    return ProximalTrial(
        materialized,
        float(continuous_terminal_delta),
        float(alpha),
        float(alpha),
        mgda,
        source_hash,
        materialized_hash,
        certificate,
        continuous_target_step,
        projected_step,
        selected_indices,
        selected_directions,
        radius_at_build=state.trust_radius,
        builder_config="direct_proximal_v93",
        _builder_token=_TRIAL_BUILDER_TOKEN,
    )


def build_fallback_trial(state: SliceState, *, reason_direction_size: int | None = None) -> ProximalTrial:
    size = reason_direction_size or (state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel())
    zeros = torch.zeros(size)
    source_hash = state.current_hash()
    certificate = trial_certificate_hash(
        materialized_hash=source_hash,
        source_current_hash=source_hash,
        continuous_target_step=zeros,
        projected_qparam_step=zeros,
        selected_code_indices=(),
        selected_code_directions=(),
        max_code_flips=None,
        max_flip_fraction=None,
        touched_code_budget_boundary=False,
        radius_at_build=state.trust_radius,
        effective_alpha=0.0,
        alpha=0.0,
        mgda=None,
        builder_config="fallback_v93",
        continuous_terminal_delta=0.0,
    )
    return ProximalTrial(
        state.current,
        0.0,
        0.0,
        0.0,
        None,
        source_hash,
        source_hash,
        certificate,
        zeros,
        zeros,
        radius_at_build=state.trust_radius,
        builder_config="fallback_v93",
        is_fallback=True,
        _builder_token=_TRIAL_BUILDER_TOKEN,
    )


def build_budgeted_hard_proposal(
    state: SliceState,
    mgda: MGDAResult,
    *,
    metric: ArrowheadPullbackMetric,
    max_code_flips: int,
    max_flip_fraction: float,
    scale_alpha: float,
    continuous_terminal_delta: float,
) -> ProximalTrial:
    """Single deterministic conditional discrete metric-prox proposal.

    For a fixed group-scale step, each coordinate enumerates r in {-1,0,+1}
    subject to W3 legality and takes the r with the smallest negative full
    arrowhead distance increment relative to the continuous target.  Stable
    sorting then takes an exact budget prefix of positive improvements.
    """

    if not (mgda.accepted and mgda.common_descent):
        raise ValueError("budgeted proposal requires accepted common-descent MGDA")
    if max_code_flips < 0 or not (0 <= max_flip_fraction <= 1):
        raise ValueError("invalid code flip budget")
    state.assert_anchor_unchanged()
    d_nu, d_sigma = _split_direction(state.anchor_spec, mgda.direction)
    effective_alpha = float(scale_alpha * state.trust_radius)
    budget = min(max_code_flips, int(math.floor(max_flip_fraction * state.anchor_spec.codes.numel())))
    current_codes = state.current.codes.long().clone().reshape(-1)
    flat_dir = d_nu.reshape(-1)
    legal_plus = current_codes < state.anchor_spec.qmax
    legal_minus = current_codes > state.anchor_spec.qmin
    target_code_step = effective_alpha * flat_dir
    _, sigma_current = _coordinates_from_materialized(state.anchor_spec, state.current)
    sigma_step = effective_alpha * d_sigma
    target_sigma_step = sigma_step
    sigma_step = torch.clamp(target_sigma_step, -state.trust_radius, state.trust_radius)
    sigma_residual = (sigma_step - target_sigma_step).reshape_as(metric.a)
    d_flat = metric.d.reshape(-1)
    c_flat = metric.c.reshape(-1)
    sigma_residual_expanded = sigma_residual.unsqueeze(-1).expand_as(metric.c).reshape(-1)
    best_improvement = torch.zeros_like(flat_dir)
    best_event = torch.zeros_like(flat_dir, dtype=torch.int64)
    for event_value, legal_mask in ((-1, legal_minus), (1, legal_plus)):
        event = torch.full_like(flat_dir, float(event_value))
        distance_increment = (
            d_flat * (event.square() - 2.0 * event * target_code_step)
            + 2.0 * c_flat * event * sigma_residual_expanded
        )
        improvement = torch.where(legal_mask, -distance_increment, torch.zeros_like(distance_increment))
        take = improvement > best_improvement
        best_improvement = torch.where(take, improvement, best_improvement)
        best_event = torch.where(take, torch.full_like(best_event, event_value), best_event)
    prox_improvement = best_improvement
    ranked = torch.argsort(prox_improvement, descending=True, stable=True)
    ranked = ranked[prox_improvement[ranked] > 0][:budget]
    edited = current_codes.clone()
    signs = best_event[ranked].long()
    edited[ranked] += signs
    nu_target = edited.reshape_as(state.current.codes).float() - state.anchor_spec.codes.float()
    sigma_target = sigma_current + sigma_step
    materialized = materialize_w3_slice(state.anchor_spec, nu_target, sigma_target)
    projected_step = qparam_step_from_current_to_trial(state.anchor_spec, state.current, materialized)
    continuous_target_step = effective_alpha * mgda.direction.detach().clone().float()
    source_hash = state.current_hash()
    materialized_hash = state.full_hash(materialized)
    selected_indices = tuple(int(i) for i in ranked.tolist())
    selected_directions = tuple(int(i) for i in signs.tolist())
    builder_config = "conditional_discrete_metric_prox_v93"
    certificate = trial_certificate_hash(
        materialized_hash=materialized_hash,
        source_current_hash=source_hash,
        continuous_target_step=continuous_target_step,
        projected_qparam_step=projected_step,
        selected_code_indices=selected_indices,
        selected_code_directions=selected_directions,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        touched_code_budget_boundary=bool(len(ranked) == budget and budget > 0),
        radius_at_build=state.trust_radius,
        effective_alpha=effective_alpha,
        alpha=1.0,
        mgda=mgda,
        builder_config=builder_config,
        continuous_terminal_delta=float(continuous_terminal_delta),
    )
    return ProximalTrial(
        materialized,
        float(continuous_terminal_delta),
        1.0,
        effective_alpha,
        mgda,
        source_hash,
        materialized_hash,
        certificate,
        continuous_target_step,
        projected_step.detach().clone(),
        selected_indices,
        selected_directions,
        max_code_flips,
        max_flip_fraction,
        state.trust_radius,
        builder_config,
        bool(len(ranked) == budget and budget > 0),
        _builder_token=_TRIAL_BUILDER_TOKEN,
    )


def _validate_bicardinality_inputs(
    *,
    max_code_flips: int,
    max_flip_fraction: float,
    max_scale_groups: int,
    max_scale_fraction: float,
    max_abs_log_scale_step: float,
) -> None:
    if max_code_flips < 0 or not (0 <= max_flip_fraction <= 1):
        raise ValueError("invalid code flip budget")
    if max_scale_groups < 0 or not (0 <= max_scale_fraction <= 1):
        raise ValueError("invalid scale group budget")
    if max_abs_log_scale_step < 0 or not math.isfinite(float(max_abs_log_scale_step)):
        raise ValueError("max_abs_log_scale_step must be finite and non-negative")


def _candidate_signed_scales(
    anchor: AnchorW3,
    current: MaterializedSlice,
    target_sigma_step: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    candidate = (current.scales.float() * torch.exp(target_sigma_step.float())).to(dtype=anchor.scales.dtype)
    candidate_float = candidate.float()
    current_float = current.scales.float()
    if not torch.isfinite(candidate_float).all() or torch.any(candidate_float == 0):
        raise ValueError("candidate scales must be finite and nonzero")
    if torch.any(torch.sign(candidate_float) != torch.sign(current_float)):
        raise ValueError("candidate scales must preserve current scale signs")
    ratio = candidate_float / current_float
    if not torch.isfinite(ratio).all() or torch.any(ratio <= 0):
        raise ValueError("candidate/current scale ratios must be positive and finite")
    realized = torch.log(ratio)
    if not torch.isfinite(realized).all():
        raise ValueError("realized scale step must be finite")
    return candidate, realized


def bicardinality_clipped_target_step(
    metric: ArrowheadPullbackMetric,
    mgda: MGDAResult,
    *,
    scale_alpha: float,
    trust_radius: float,
    max_abs_log_scale_step: float,
) -> torch.Tensor:
    if max_abs_log_scale_step < 0 or not math.isfinite(float(max_abs_log_scale_step)):
        raise ValueError("max_abs_log_scale_step must be finite and non-negative")
    effective_alpha = float(scale_alpha * trust_radius)
    raw_target = effective_alpha * mgda.direction.detach().clone().float()
    target_code, target_scale_raw = metric.split(raw_target)
    target_scale = torch.clamp(target_scale_raw, -max_abs_log_scale_step, max_abs_log_scale_step)
    return metric.join(target_code, target_scale)


def build_bicardinality_hard_proposal(
    state: SliceState,
    mgda: MGDAResult,
    *,
    metric: ArrowheadPullbackMetric,
    max_code_flips: int,
    max_flip_fraction: float,
    max_scale_groups: int,
    max_scale_fraction: float,
    max_abs_log_scale_step: float,
    scale_alpha: float,
    continuous_terminal_delta: float,
) -> ProximalTrial:
    """Build one V10 bi-cardinality hard proposal with analytic scale support.

    The proposal first chooses one sparse signed-scale support by the closed
    form pure-scale conditional cost, then chooses one sparse code support by
    fixed-support arrowhead metric-prox increments.  It materializes exactly
    one hard state and rejects to fallback if the full arrowhead objective does
    not strictly improve over the zero proposal.
    """

    if not (mgda.accepted and mgda.common_descent):
        raise ValueError("bicardinality proposal requires accepted common-descent MGDA")
    _validate_bicardinality_inputs(
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
    )
    state.assert_anchor_unchanged()
    effective_alpha = float(scale_alpha * state.trust_radius)
    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=max_abs_log_scale_step,
    )
    target_code, target_scale = metric.split(target_step)
    scale_candidates, realized_all = _candidate_signed_scales(state.anchor_spec, state.current, target_scale)

    grouped_target_code = target_code.reshape_as(metric.c)
    cross_sum = torch.sum(metric.c.float() * grouped_target_code.float(), dim=2)
    scale_costs = 0.5 * metric.a.float() * realized_all.square() - metric.a.float() * realized_all * target_scale - realized_all * cross_sum
    num_scales = int(state.anchor_spec.scales.numel())
    scale_budget = min(max_scale_groups, int(math.floor(max_scale_fraction * num_scales)))
    flat_scale_costs = scale_costs.reshape(-1)
    scale_ranked = torch.argsort(flat_scale_costs, stable=True)
    scale_ranked = scale_ranked[flat_scale_costs[scale_ranked] < 0][:scale_budget]
    sparse_scale_step = torch.zeros_like(realized_all)
    flat_sparse_scale = sparse_scale_step.reshape(-1)
    flat_realized_all = realized_all.reshape(-1)
    flat_sparse_scale[scale_ranked] = flat_realized_all[scale_ranked]

    final_scales = state.current.scales.detach().clone()
    final_scales.reshape(-1)[scale_ranked] = scale_candidates.reshape(-1)[scale_ranked]
    if not torch.equal(final_scales.reshape(-1)[scale_ranked].cpu(), scale_candidates.reshape(-1)[scale_ranked].cpu()):
        raise ValueError("stored scale candidate was not preserved exactly")

    code_budget = min(max_code_flips, int(math.floor(max_flip_fraction * state.anchor_spec.codes.numel())))
    current_codes = state.current.codes.long().reshape(-1)
    d_flat = metric.d.reshape(-1).float()
    c_flat = metric.c.reshape(-1).float()
    target_code_flat = target_code.reshape(-1).float()
    scale_residual = (sparse_scale_step - target_scale).unsqueeze(-1).expand_as(metric.c).reshape(-1).float()
    legal_plus = current_codes < state.anchor_spec.qmax
    legal_minus = current_codes > state.anchor_spec.qmin
    best_increment = torch.zeros_like(target_code_flat)
    best_event = torch.zeros_like(current_codes)
    for event_value, legal_mask in ((-1, legal_minus), (1, legal_plus)):
        event = torch.full_like(target_code_flat, float(event_value))
        increment = 0.5 * d_flat * (event.square() - 2.0 * event * target_code_flat) + c_flat * event * scale_residual
        take = legal_mask & (increment < best_increment)
        best_increment = torch.where(take, increment, best_increment)
        best_event = torch.where(take, torch.full_like(best_event, event_value), best_event)
    code_ranked = torch.argsort(best_increment, stable=True)
    code_ranked = code_ranked[best_increment[code_ranked] < 0][:code_budget]
    final_codes = current_codes.clone()
    selected_directions_t = best_event[code_ranked].long()
    final_codes[code_ranked] += selected_directions_t
    materialized = materialize_w3_slice_from_storage(
        state.anchor_spec,
        final_codes.reshape_as(state.current.codes),
        final_scales,
        state.current.qzeros,
    )
    projected_step = qparam_step_from_current_to_trial(state.anchor_spec, state.current, materialized)
    zero_objective = arrowhead_quadratic_objective(metric, torch.zeros_like(target_step), target_step)
    trial_objective = arrowhead_quadratic_objective(metric, projected_step, target_step)
    if not trial_objective < zero_objective:
        return build_fallback_trial(state, reason_direction_size=metric.numel)

    source_hash = state.current_hash()
    materialized_hash = state.full_hash(materialized)
    selected_indices = tuple(int(i) for i in code_ranked.tolist())
    selected_directions = tuple(int(i) for i in selected_directions_t.tolist())
    selected_scale_indices = tuple(int(i) for i in scale_ranked.tolist())
    builder_config = "bicardinality_signed_scale_metric_prox_v10"
    touched_code_boundary = bool(len(code_ranked) == code_budget and code_budget > 0)
    touched_scale_boundary = bool(len(scale_ranked) == scale_budget and scale_budget > 0)
    certificate = trial_certificate_hash(
        materialized_hash=materialized_hash,
        source_current_hash=source_hash,
        continuous_target_step=target_step,
        projected_qparam_step=projected_step,
        selected_code_indices=selected_indices,
        selected_code_directions=selected_directions,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        touched_code_budget_boundary=touched_code_boundary,
        radius_at_build=state.trust_radius,
        effective_alpha=effective_alpha,
        alpha=1.0,
        mgda=mgda,
        builder_config=builder_config,
        continuous_terminal_delta=float(continuous_terminal_delta),
        selected_scale_group_indices=selected_scale_indices,
        realized_scale_step=sparse_scale_step,
        scale_costs=scale_costs,
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
        touched_scale_budget_boundary=touched_scale_boundary,
        zero_objective=zero_objective,
        trial_objective=trial_objective,
    )
    return ProximalTrial(
        materialized=materialized,
        continuous_terminal_delta=float(continuous_terminal_delta),
        alpha=1.0,
        effective_alpha=effective_alpha,
        mgda=mgda,
        source_current_hash=source_hash,
        trial_hash=materialized_hash,
        certificate_hash=certificate,
        continuous_target_step=target_step,
        qparam_direction=projected_step.detach().clone(),
        selected_code_indices=selected_indices,
        selected_code_directions=selected_directions,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        radius_at_build=state.trust_radius,
        builder_config=builder_config,
        touched_code_budget_boundary=touched_code_boundary,
        selected_scale_group_indices=selected_scale_indices,
        realized_scale_step=sparse_scale_step.detach().clone(),
        scale_costs=scale_costs.detach().clone(),
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
        touched_scale_budget_boundary=touched_scale_boundary,
        zero_objective=zero_objective,
        trial_objective=trial_objective,
        _builder_token=_TRIAL_BUILDER_TOKEN,
    )


def build_pcqr_pipeline_trial(
    state: SliceState,
    *,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    max_code_flips: int,
    max_flip_fraction: float,
    scale_alpha: float,
    damping: float,
) -> ProximalTrial:
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x, damping=damping)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    mgda = two_objective_mgda_metric(g_r, g_t, metric)
    if not mgda.accepted:
        raise ValueError(f"MGDA did not produce common descent: {mgda.reason}")
    return build_budgeted_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        scale_alpha=scale_alpha,
        continuous_terminal_delta=scale_alpha * state.trust_radius * mgda.g_t_dot_d,
    )


def build_pcqr_v10_pipeline_trial(
    state: SliceState,
    *,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    max_code_flips: int,
    max_flip_fraction: float,
    max_scale_groups: int,
    max_scale_fraction: float,
    max_abs_log_scale_step: float,
    scale_alpha: float,
    damping: float,
) -> ProximalTrial:
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x, damping=damping)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    mgda = two_objective_mgda_metric(g_r, g_t, metric)
    if not mgda.accepted:
        raise ValueError(f"MGDA did not produce common descent: {mgda.reason}")
    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=max_abs_log_scale_step,
    )
    return build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
        scale_alpha=scale_alpha,
        continuous_terminal_delta=continuous_terminal_delta_from_target(g_t, target_step),
    )


def build_pcqr_v101_pipeline_trial(
    state: SliceState,
    *,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    max_code_flips: int,
    max_flip_fraction: float,
    max_scale_groups: int,
    max_scale_fraction: float,
    max_abs_log_scale_step: float,
    scale_alpha: float,
    damping: float,
    abs_norm_eps: float = 1e-12,
    rel_norm_eps: float = 1e-6,
) -> ProximalTrial:
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x, damping=damping)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    mgda = scale_invariant_two_objective_mgda_metric(
        g_r,
        g_t,
        metric,
        abs_norm_eps=abs_norm_eps,
        rel_norm_eps=rel_norm_eps,
    )
    if not mgda.accepted:
        raise ValueError(f"scale-invariant MGDA did not produce common descent: {mgda.reason}")
    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=max_abs_log_scale_step,
    )
    return build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
        scale_alpha=scale_alpha,
        continuous_terminal_delta=continuous_terminal_delta_from_target(g_t, target_step),
    )


def build_pcqr_v102_pipeline_trial(
    state: SliceState,
    *,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    max_code_flips: int,
    max_flip_fraction: float,
    max_scale_groups: int,
    max_scale_fraction: float,
    max_abs_log_scale_step: float,
    scale_alpha: float,
    damping: float,
    abs_norm_eps: float = 1e-12,
    rel_norm_eps: float = 0.0,
) -> ProximalTrial:
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x, damping=damping)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    mgda = scale_invariant_two_objective_mgda_metric(
        g_r,
        g_t,
        metric,
        abs_norm_eps=abs_norm_eps,
        rel_norm_eps=rel_norm_eps,
    )
    if not mgda.accepted:
        raise ValueError(f"scale-invariant MGDA did not produce common descent: {mgda.reason}")
    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=max_abs_log_scale_step,
    )
    return build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=max_code_flips,
        max_flip_fraction=max_flip_fraction,
        max_scale_groups=max_scale_groups,
        max_scale_fraction=max_scale_fraction,
        max_abs_log_scale_step=max_abs_log_scale_step,
        scale_alpha=scale_alpha,
        continuous_terminal_delta=continuous_terminal_delta_from_target(g_t, target_step),
    )


def validate_trial_certificate(state: SliceState, trial: ProximalTrial, *, current_hash: str) -> None:
    projected_step = qparam_step_from_current_to_trial(state.anchor_spec, state.current, trial.materialized)
    if not torch.equal(projected_step.detach().cpu(), trial.qparam_direction.detach().cpu()):
        raise ValueError("trial projected qparam step metadata mismatch")
    code_step = projected_step[: state.anchor_spec.codes.numel()]
    indices = tuple(int(i) for i in torch.nonzero(code_step, as_tuple=False).flatten().tolist())
    directions = tuple(int(torch.sign(code_step[i]).item()) for i in indices)
    if indices != trial.selected_code_indices or directions != trial.selected_code_directions:
        raise ValueError("trial selected code metadata mismatch")
    scale_step = projected_step[state.anchor_spec.codes.numel() :].reshape_as(state.anchor_spec.scales)
    if trial.realized_scale_step.numel() > 0:
        if not torch.equal(scale_step.detach().cpu(), trial.realized_scale_step.detach().cpu()):
            raise ValueError("trial realized scale metadata mismatch")
        scale_indices = tuple(int(i) for i in torch.nonzero(scale_step.reshape(-1), as_tuple=False).flatten().tolist())
        if scale_indices != trial.selected_scale_group_indices:
            raise ValueError("trial selected scale metadata mismatch")
    expected = trial_certificate_hash(
        materialized_hash=state.full_hash(trial.materialized),
        source_current_hash=current_hash,
        continuous_target_step=trial.continuous_target_step,
        projected_qparam_step=projected_step,
        selected_code_indices=trial.selected_code_indices,
        selected_code_directions=trial.selected_code_directions,
        max_code_flips=trial.max_code_flips,
        max_flip_fraction=trial.max_flip_fraction,
        touched_code_budget_boundary=trial.touched_code_budget_boundary,
        radius_at_build=trial.radius_at_build,
        effective_alpha=trial.effective_alpha,
        alpha=trial.alpha,
        mgda=trial.mgda,
        builder_config=trial.builder_config,
        continuous_terminal_delta=trial.continuous_terminal_delta,
        selected_scale_group_indices=trial.selected_scale_group_indices,
        realized_scale_step=trial.realized_scale_step,
        scale_costs=trial.scale_costs,
        max_scale_groups=trial.max_scale_groups,
        max_scale_fraction=trial.max_scale_fraction,
        max_abs_log_scale_step=trial.max_abs_log_scale_step,
        touched_scale_budget_boundary=trial.touched_scale_budget_boundary,
        zero_objective=trial.zero_objective,
        trial_objective=trial.trial_objective,
    )
    if expected != trial.certificate_hash:
        raise ValueError("trial certificate hash mismatch")


def _reject_receipt(
    *,
    kind: TrialKind,
    reason: str,
    state: SliceState,
    trial: ProximalTrial | None,
    anchor_hash_before: str,
    current_hash_before: str,
    reconstruction_delta: float = 0.0,
    direct_delta: float = 0.0,
    audit_abs: float = 0.0,
    audit_rel: float = 0.0,
    hard_terminal_delta: float = 0.0,
    trust: TrustGateResult | None = None,
    bias: HardBiasBound | None = None,
    radius_before: float = 1.0,
    radius_after: float | None = None,
    rho: float | None = None,
    decision: str = "reject",
    true_terminal_start: float | None = None,
    true_terminal_end: float | None = None,
    true_terminal_calls: int = 0,
    rollback: bool = False,
) -> TrialReceipt:
    changed_scales = 0 if trial is None else changed_scale_group_count(state.current, trial.materialized)
    total_scales = max(int(state.current.scales.numel()), 1)
    return TrialReceipt(
        kind,
        False,
        reason,
        float(reconstruction_delta),
        float(direct_delta),
        float(audit_abs),
        float(audit_rel),
        float("nan") if trial is None else float(trial.continuous_terminal_delta),
        float(hard_terminal_delta),
        trust,
        anchor_hash_before,
        state.anchor_hash(),
        current_hash_before,
        state.current_hash(),
        None if trial is None else trial.trial_hash,
        0.0 if trial is None else trial.alpha,
        None if trial is None or trial.mgda is None else trial.mgda.lambd,
        None if trial is None or trial.mgda is None else trial.mgda.kkt_stationarity,
        None if bias is None else bias.tightness,
        changed_scales,
        changed_scales / total_scales,
        None if trial is None else trial.certificate_hash,
        radius_before,
        state.trust_radius if radius_after is None else radius_after,
        rho,
        decision,
        true_terminal_start,
        true_terminal_end,
        true_terminal_calls,
        rollback,
    )


def run_transactional_round(
    state: SliceState,
    trial: ProximalTrial,
    *,
    x: torch.Tensor,
    y_float: torch.Tensor,
    fp_weight: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    limits: TrustRegionLimits,
    radius_policy: RadiusPolicy,
    true_terminal_risk: Callable[[MaterializedSlice], float],
    true_terminal_start: float,
    terminal_tolerance: float = 0.0,
    delta_audit_atol: float = 1e-9,
    delta_audit_rtol: float = 1e-9,
    bias_element_atol: float = 1e-10,
    bias_element_rtol: float = 1e-9,
    bias_response_atol: float = 1e-9,
    bias_response_rtol: float = 1e-9,
) -> TrialReceipt:
    """One proposal, one true replay at most, adaptive trust radius."""

    if terminal_tolerance < 0:
        raise ValueError("terminal_tolerance must be non-negative")
    if not math.isfinite(float(true_terminal_start)):
        raise ValueError("true_terminal_start must be finite")
    _require_same_shape("terminal_weight_grad/current_weight", terminal_weight_grad, state.current.hard_weight)
    _require_tensor("terminal_weight_grad", terminal_weight_grad)
    state.assert_anchor_unchanged()
    radius_before = state.trust_radius
    anchor_hash_before = state.anchor_hash()
    current_hash_before = state.current_hash()
    validate_materialized_slice(state.anchor_spec, state.current, reference_qzeros=state.anchor.qzeros)
    round_start = MaterializedSlice(
        state.current.codes.detach().clone(),
        state.current.scales.detach().clone(),
        state.current.qzeros.detach().clone(),
        state.current.hard_weight.detach().clone(),
        state.current.surrogate_weight.detach().clone(),
    )
    if trial._builder_token is not _TRIAL_BUILDER_TOKEN:
        raise ValueError("trial must be created by a PCQR builder")
    if trial.source_current_hash != current_hash_before:
        return _reject_receipt(kind=TrialKind.REJECT, reason="trial_source_current_hash_mismatch", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, radius_before=radius_before, true_terminal_start=true_terminal_start)
    validate_materialized_slice(state.anchor_spec, trial.materialized, reference_qzeros=state.anchor.qzeros)
    if state.full_hash(trial.materialized) != trial.trial_hash:
        return _reject_receipt(kind=TrialKind.REJECT, reason="trial_hash_mismatch", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, radius_before=radius_before, true_terminal_start=true_terminal_start)
    validate_trial_certificate(state, trial, current_hash=current_hash_before)
    if trial.is_fallback:
        return _reject_receipt(kind=TrialKind.FALLBACK, reason="fallback_not_counted_as_success", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, radius_before=radius_before, true_terminal_start=true_terminal_start, decision="fallback")
    if torch.equal(trial.materialized.codes, state.current.codes) and torch.equal(trial.materialized.scales, state.current.scales):
        return _reject_receipt(kind=TrialKind.ZERO, reason="zero_step_rejected", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, radius_before=radius_before, true_terminal_start=true_terminal_start, decision="zero")

    residual = x.double() @ state.current.hard_weight.double().T - y_float.double()
    delta_weight = trial.materialized.hard_weight.double() - state.current.hard_weight.double()
    reconstruction_delta = exact_response_sse_delta(x, residual, delta_weight)
    direct_delta = direct_response_sse_delta(x, y_float, state.current.hard_weight, trial.materialized.hard_weight)
    audit_abs = abs(float(reconstruction_delta.item()) - float(direct_delta.item()))
    audit_rel = audit_abs / max(abs(float(direct_delta.item())), abs(float(reconstruction_delta.item())), 1.0)
    if audit_abs > delta_audit_atol + delta_audit_rtol * max(abs(float(direct_delta.item())), 1.0):
        return _reject_receipt(kind=TrialKind.REJECT, reason="reconstruction_delta_audit_mismatch", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, radius_before=radius_before, true_terminal_start=true_terminal_start)
    if trial.claimed_reconstruction_delta is not None and abs(float(trial.claimed_reconstruction_delta) - float(reconstruction_delta.item())) > delta_audit_atol:
        return _reject_receipt(kind=TrialKind.REJECT, reason="external_reconstruction_delta_claim_mismatch", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, radius_before=radius_before, true_terminal_start=true_terminal_start)
    hard_terminal_delta = float(torch.sum(terminal_weight_grad.float() * (trial.materialized.hard_weight.float() - state.current.hard_weight.float())).item())
    if hard_terminal_delta > 0:
        return _reject_receipt(kind=TrialKind.REJECT, reason="hard_terminal_linear_gate_rejected", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, radius_before=radius_before, true_terminal_start=true_terminal_start)
    if float(reconstruction_delta.item()) > 0:
        return _reject_receipt(kind=TrialKind.REJECT, reason="reconstruction_gate_rejected", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, radius_before=radius_before, true_terminal_start=true_terminal_start)

    trust = evaluate_trust_gates(
        x=x,
        fp_weight=fp_weight,
        anchor_weight=state.anchor.hard_weight,
        current_weight=state.current.hard_weight,
        trial_weight=trial.materialized.hard_weight,
        anchor_codes=state.anchor.codes,
        current_codes=state.current.codes,
        trial_codes=trial.materialized.codes,
        anchor_scales=state.anchor.scales,
        current_scales=state.current.scales,
        trial_scales=trial.materialized.scales,
        limits=limits,
    )
    bias = hard_materialization_bias_bound(
        state.anchor_spec,
        state.current,
        trial.materialized,
        trial.continuous_target_step,
        x=x,
        element_atol=bias_element_atol,
        element_rtol=bias_element_rtol,
        response_atol=bias_response_atol,
        response_rtol=bias_response_rtol,
    )
    if not bias.element_bound_satisfied:
        return _reject_receipt(kind=TrialKind.REJECT, reason="hard_bias_element_bound_rejected", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, trust=trust, bias=bias, radius_before=radius_before, true_terminal_start=true_terminal_start)
    if not bias.response_bound_satisfied:
        return _reject_receipt(kind=TrialKind.REJECT, reason="hard_bias_response_bound_rejected", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, trust=trust, bias=bias, radius_before=radius_before, true_terminal_start=true_terminal_start)
    if not trust.accepted:
        return _reject_receipt(kind=TrialKind.REJECT, reason=trust.reason, state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, trust=trust, bias=bias, radius_before=radius_before, true_terminal_start=true_terminal_start)

    state.current = trial.materialized
    true_terminal_end = float(true_terminal_risk(state.current))
    if not math.isfinite(true_terminal_end):
        state.current = round_start
        raise ValueError("true_terminal_risk returned NaN or Inf; rolled back current")
    state.assert_anchor_unchanged()
    if state.current_hash() != trial.trial_hash:
        state.current = round_start
        raise ValueError("true_terminal_risk mutated current state; rolled back current")
    replay_count = 1
    predicted_reduction_raw = -hard_terminal_delta
    predicted_reduction = max(predicted_reduction_raw, limits.eps)
    rho = (true_terminal_start - true_terminal_end) / predicted_reduction
    if true_terminal_end > true_terminal_start + terminal_tolerance:
        state.current = round_start
        state.trust_radius = max(radius_policy.min_radius, radius_before * radius_policy.shrink)
        return _reject_receipt(kind=TrialKind.ROLLBACK, reason="incumbent_true_terminal_worsened", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, trust=trust, bias=bias, radius_before=radius_before, rho=rho, decision="rollback_shrink_incumbent", true_terminal_start=true_terminal_start, true_terminal_end=true_terminal_end, true_terminal_calls=replay_count, rollback=True)
    if predicted_reduction_raw < radius_policy.min_pred_magnitude:
        changed_scales = changed_scale_group_count(round_start, state.current)
        total_scales = max(int(state.current.scales.numel()), 1)
        return TrialReceipt(
            TrialKind.NONZERO,
            True,
            "low_pred_magnitude_true_terminal_nonincreasing_committed_no_expand",
            float(reconstruction_delta.item()),
            float(direct_delta.item()),
            audit_abs,
            audit_rel,
            float(trial.continuous_terminal_delta),
            hard_terminal_delta,
            trust,
            anchor_hash_before,
            state.anchor_hash(),
            current_hash_before,
            state.current_hash(),
            trial.trial_hash,
            trial.alpha,
            None if trial.mgda is None else trial.mgda.lambd,
            None if trial.mgda is None else trial.mgda.kkt_stationarity,
            bias.tightness,
            changed_scales,
            changed_scales / total_scales,
            trial.certificate_hash,
            radius_before,
            state.trust_radius,
            None,
            "commit_no_expand_low_pred",
            true_terminal_start,
            true_terminal_end,
            replay_count,
            False,
        )
    if rho < radius_policy.accept_threshold:
        state.current = round_start
        state.trust_radius = max(radius_policy.min_radius, radius_before * radius_policy.shrink)
        return _reject_receipt(kind=TrialKind.ROLLBACK, reason="trust_model_rho_below_threshold", state=state, trial=trial, anchor_hash_before=anchor_hash_before, current_hash_before=current_hash_before, reconstruction_delta=float(reconstruction_delta.item()), direct_delta=float(direct_delta.item()), audit_abs=audit_abs, audit_rel=audit_rel, hard_terminal_delta=hard_terminal_delta, trust=trust, bias=bias, radius_before=radius_before, rho=rho, decision="rollback_shrink_trust_model", true_terminal_start=true_terminal_start, true_terminal_end=true_terminal_end, true_terminal_calls=replay_count, rollback=True)
    decision = "commit_keep_radius"
    if trial.touched_code_budget_boundary and rho >= radius_policy.high_threshold:
        state.trust_radius = min(radius_policy.max_radius, radius_before * radius_policy.expand)
        decision = "commit_expand_radius"
    changed_scales = changed_scale_group_count(round_start, state.current)
    total_scales = max(int(state.current.scales.numel()), 1)
    return TrialReceipt(
        TrialKind.NONZERO,
        True,
        "nonzero_trial_committed",
        float(reconstruction_delta.item()),
        float(direct_delta.item()),
        audit_abs,
        audit_rel,
        float(trial.continuous_terminal_delta),
        hard_terminal_delta,
        trust,
        anchor_hash_before,
        state.anchor_hash(),
        current_hash_before,
        state.current_hash(),
        trial.trial_hash,
        trial.alpha,
        None if trial.mgda is None else trial.mgda.lambd,
        None if trial.mgda is None else trial.mgda.kkt_stationarity,
        bias.tightness,
        changed_scales,
        changed_scales / total_scales,
        trial.certificate_hash,
        radius_before,
        state.trust_radius,
        rho,
        decision,
        true_terminal_start,
        true_terminal_end,
        replay_count,
        False,
    )
