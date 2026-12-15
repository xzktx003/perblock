#!/usr/bin/env python3
"""PCQR-V13 Gate-B CPU suffix-JVP source validation.

This module validates the source of logit responses used by V13 GNPIR on a
small CPU float64 suffix.  It uses ``torch.func.jvp`` as the primary JVP source
and an independent central finite-difference audit.  The certificate is only a
CPU toy/source validation; it does not claim anything about GPTQ, CUDA kernels,
or real model checkpoints.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch


CERTIFICATE_VERSION = "pcqr_v13_suffix_jvp_gate_b_cpu_v2"
CLAIM_BOUNDARY = "CPU float64 toy suffix-JVP source validation only; no GPTQ/real-model/CUDA guarantee"
FINITE_DIFF_TINY = 1e-30
FINITE_DIFF_MIN_EPSILON = 1e-7
FINITE_DIFF_MAX_EPSILON = 1e-2
AUDIT_ABS_ERROR_THRESHOLD = 5e-6
AUDIT_REL_ERROR_THRESHOLD = 5e-6
AUDIT_COSINE_MIN = 1.0 - 5e-8
SHA256_HEX_LENGTH = 64


@dataclasses.dataclass(frozen=True)
class SuffixJVPCertificate:
    certificate_version: str
    claim_boundary: str
    source_hash: str
    model_hash: str
    primal_hash: str
    tangent_hash: str
    logits_hash: str
    response_hash: str
    finite_difference_hash: str
    finite_difference_epsilon: float
    abs_error: float
    relative_error: float
    cosine: float
    audit_abs_error_threshold: float
    audit_rel_error_threshold: float
    audit_cosine_min: float
    jvp_calls: int
    forward_calls: int
    wall_seconds: float
    memory_bytes_approx: int
    status: str
    failure: str | None
    certificate_hash: str


@dataclasses.dataclass(frozen=True)
class ToySuffixParameters:
    rms_weight_1: torch.Tensor
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    rms_weight_2: torch.Tensor
    lm_head: torch.Tensor


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().to(device="cpu").contiguous()
    payload = {
        "dtype": str(cpu.dtype),
        "shape": tuple(cpu.shape),
        "bytes_sha256": hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
    }
    return canonical_hash(payload)


def certificate_hash(certificate: SuffixJVPCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return canonical_hash(payload)


def _require_sha256(name: str, value: str) -> None:
    if len(value) != SHA256_HEX_LENGTH or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a lowercase SHA256 hex digest")


def validate_suffix_jvp_certificate(
    certificate: SuffixJVPCertificate,
    *,
    expected_source_hash: str,
    expected_model_hash: str,
    expected_primal_hash: str,
    expected_tangent_hash: str,
    expected_logits_hash: str,
    expected_response_hash: str,
    expected_finite_difference_hash: str,
) -> None:
    """Validate a Gate-B certificate against independently supplied identities.

    The expected hashes deliberately come from the caller rather than from the
    certificate.  This makes a re-signed receipt with altered identity fields
    fail closed instead of merely proving internal JSON consistency.
    """

    expected_hashes = {
        "expected_source_hash": expected_source_hash,
        "expected_model_hash": expected_model_hash,
        "expected_primal_hash": expected_primal_hash,
        "expected_tangent_hash": expected_tangent_hash,
        "expected_logits_hash": expected_logits_hash,
        "expected_response_hash": expected_response_hash,
        "expected_finite_difference_hash": expected_finite_difference_hash,
    }
    for name, value in expected_hashes.items():
        _require_sha256(name, value)
    for name in (
        "source_hash",
        "model_hash",
        "primal_hash",
        "tangent_hash",
        "logits_hash",
        "response_hash",
        "finite_difference_hash",
        "certificate_hash",
    ):
        _require_sha256(name, getattr(certificate, name))

    if certificate.certificate_version != CERTIFICATE_VERSION:
        raise ValueError("certificate version mismatch")
    if certificate.claim_boundary != CLAIM_BOUNDARY:
        raise ValueError("certificate claim boundary mismatch")
    identity_pairs = (
        ("source", certificate.source_hash, expected_source_hash),
        ("model", certificate.model_hash, expected_model_hash),
        ("primal", certificate.primal_hash, expected_primal_hash),
        ("tangent", certificate.tangent_hash, expected_tangent_hash),
        ("logits", certificate.logits_hash, expected_logits_hash),
        ("response", certificate.response_hash, expected_response_hash),
        ("finite difference", certificate.finite_difference_hash, expected_finite_difference_hash),
    )
    for label, observed, expected in identity_pairs:
        if observed != expected:
            raise ValueError(f"{label} hash mismatch")
    if certificate.certificate_hash != certificate_hash(certificate):
        raise ValueError("certificate hash mismatch")

    if certificate.audit_abs_error_threshold != AUDIT_ABS_ERROR_THRESHOLD:
        raise ValueError("absolute-error threshold mismatch")
    if certificate.audit_rel_error_threshold != AUDIT_REL_ERROR_THRESHOLD:
        raise ValueError("relative-error threshold mismatch")
    if certificate.audit_cosine_min != AUDIT_COSINE_MIN:
        raise ValueError("cosine threshold mismatch")
    if not math.isfinite(certificate.finite_difference_epsilon) or not (
        FINITE_DIFF_MIN_EPSILON <= certificate.finite_difference_epsilon <= FINITE_DIFF_MAX_EPSILON
    ):
        raise ValueError("finite-difference epsilon is outside the frozen range")
    if not math.isfinite(certificate.abs_error) or not (0.0 <= certificate.abs_error <= AUDIT_ABS_ERROR_THRESHOLD):
        raise ValueError("absolute-error audit failed")
    if not math.isfinite(certificate.relative_error) or not (0.0 <= certificate.relative_error <= AUDIT_REL_ERROR_THRESHOLD):
        raise ValueError("relative-error audit failed")
    if not math.isfinite(certificate.cosine) or not (AUDIT_COSINE_MIN <= certificate.cosine <= 1.0 + 1e-12):
        raise ValueError("cosine audit failed")
    if certificate.jvp_calls != 2 or certificate.forward_calls != 2:
        raise ValueError("audit call-count contract mismatch")
    if not math.isfinite(certificate.wall_seconds) or certificate.wall_seconds < 0.0:
        raise ValueError("wall time must be finite and non-negative")
    if certificate.memory_bytes_approx <= 0:
        raise ValueError("accounted tensor bytes must be positive")
    if certificate.status != "pass" or certificate.failure is not None:
        raise ValueError("certificate does not represent a passing audit")


def toy_model_hash(parameters: ToySuffixParameters) -> str:
    return canonical_hash({name: tensor_sha256(value) for name, value in dataclasses.asdict(parameters).items()})


def default_toy_suffix_parameters() -> ToySuffixParameters:
    return ToySuffixParameters(
        rms_weight_1=torch.tensor([1.0, 0.75, 1.25, 0.5], dtype=torch.float64),
        w_gate=torch.tensor(
            [
                [0.20, -0.10, 0.05, 0.30, -0.20],
                [0.00, 0.25, -0.35, 0.10, 0.15],
                [-0.30, 0.05, 0.20, -0.10, 0.25],
                [0.15, -0.20, 0.10, 0.05, -0.05],
            ],
            dtype=torch.float64,
        ),
        w_up=torch.tensor(
            [
                [0.10, 0.20, -0.10, 0.00, 0.25],
                [-0.15, 0.05, 0.30, -0.20, 0.10],
                [0.25, -0.10, 0.00, 0.15, -0.05],
                [0.05, 0.10, -0.25, 0.20, 0.00],
            ],
            dtype=torch.float64,
        ),
        w_down=torch.tensor(
            [
                [0.15, -0.05, 0.10, 0.00],
                [-0.20, 0.25, 0.05, 0.10],
                [0.05, 0.15, -0.10, 0.20],
                [0.10, 0.00, 0.25, -0.15],
                [-0.05, 0.20, 0.00, 0.10],
            ],
            dtype=torch.float64,
        ),
        rms_weight_2=torch.tensor([0.9, 1.1, 0.8, 1.2], dtype=torch.float64),
        lm_head=torch.tensor(
            [
                [0.25, -0.10, 0.05],
                [-0.05, 0.30, 0.15],
                [0.10, 0.00, -0.20],
                [0.05, 0.20, 0.10],
            ],
            dtype=torch.float64,
        ),
    )


def rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    variance = hidden.pow(2).mean(dim=-1, keepdim=True)
    return hidden * torch.rsqrt(variance + eps) * weight


def toy_suffix_forward(parameters: ToySuffixParameters, hidden: torch.Tensor) -> torch.Tensor:
    normed = rms_norm(hidden, parameters.rms_weight_1)
    mlp = torch.nn.functional.silu(normed @ parameters.w_gate) * (normed @ parameters.w_up)
    residual = hidden + mlp @ parameters.w_down
    normed_2 = rms_norm(residual, parameters.rms_weight_2)
    return normed_2 @ parameters.lm_head


def validate_tensor_pair(primal: torch.Tensor, tangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if primal.shape != tangent.shape:
        raise ValueError("primal hidden and tangent must have identical shapes")
    if primal.numel() == 0:
        raise ValueError("primal hidden must be non-empty")
    primal64 = primal.detach().to(dtype=torch.float64, device="cpu").clone()
    tangent64 = tangent.detach().to(dtype=torch.float64, device="cpu").clone()
    if not torch.isfinite(primal64).all() or not torch.isfinite(tangent64).all():
        raise ValueError("primal hidden and tangent must be finite")
    if float(torch.linalg.vector_norm(tangent64).item()) <= FINITE_DIFF_TINY:
        raise ValueError("tangent norm must be positive")
    return primal64, tangent64


def finite_difference_epsilon(primal: torch.Tensor, tangent: torch.Tensor) -> float:
    primal64, tangent64 = validate_tensor_pair(primal, tangent)
    unit_roundoff = torch.finfo(torch.float64).eps / 2.0
    primal_norm = float(torch.linalg.vector_norm(primal64).item())
    tangent_norm = float(torch.linalg.vector_norm(tangent64).item())
    raw = unit_roundoff ** (1.0 / 3.0) * (1.0 + primal_norm) / max(tangent_norm, FINITE_DIFF_TINY)
    epsilon = min(max(raw, FINITE_DIFF_MIN_EPSILON), FINITE_DIFF_MAX_EPSILON)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("finite difference epsilon must be finite and positive")
    return epsilon


def _torch_func_jvp() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    try:
        from torch.func import jvp
    except Exception as exc:  # pragma: no cover - depends on torch build
        raise RuntimeError("torch.func.jvp is required for V13 Gate B and no fallback is allowed") from exc
    return jvp


def _flatten_metrics(lhs: torch.Tensor, rhs: torch.Tensor) -> tuple[float, float, float]:
    diff = lhs - rhs
    abs_error = float(diff.abs().max().item())
    lhs_norm = float(torch.linalg.vector_norm(lhs).item())
    rhs_norm = float(torch.linalg.vector_norm(rhs).item())
    rel_error = float(torch.linalg.vector_norm(diff).item()) / max(rhs_norm, FINITE_DIFF_TINY)
    cosine = float(torch.dot(lhs.reshape(-1), rhs.reshape(-1)).item()) / max(lhs_norm * rhs_norm, FINITE_DIFF_TINY)
    return abs_error, rel_error, cosine


def _approx_memory_bytes(*tensors: torch.Tensor) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def build_suffix_jvp_certificate(
    suffix_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    primal_hidden: torch.Tensor,
    tangent: torch.Tensor,
    source_hash: str,
    model_hash: str,
) -> tuple[torch.Tensor, torch.Tensor, SuffixJVPCertificate]:
    _require_sha256("source_hash", source_hash)
    _require_sha256("model_hash", model_hash)
    primal64, tangent64 = validate_tensor_pair(primal_hidden, tangent)
    start = time.perf_counter()
    jvp = _torch_func_jvp()
    logits, response = jvp(suffix_fn, (primal64,), (tangent64,))
    logits_repeat, response_repeat = jvp(suffix_fn, (primal64,), (tangent64,))
    jvp_calls = 2
    if logits.shape != response.shape:
        raise ValueError("JVP response shape must match logits shape")
    if not torch.isfinite(logits).all() or not torch.isfinite(response).all():
        raise ValueError("JVP logits and response must be finite")
    if tensor_sha256(logits) != tensor_sha256(logits_repeat) or tensor_sha256(response) != tensor_sha256(response_repeat):
        raise ValueError("suffix JVP is not deterministic")
    epsilon = finite_difference_epsilon(primal64, tangent64)
    plus = suffix_fn(primal64 + epsilon * tangent64)
    minus = suffix_fn(primal64 - epsilon * tangent64)
    forward_calls = 2
    finite_difference = (plus - minus) / (2.0 * epsilon)
    if finite_difference.shape != response.shape:
        raise ValueError("finite-difference response shape must match JVP response shape")
    if not torch.isfinite(finite_difference).all():
        raise ValueError("finite-difference response must be finite")
    abs_error, rel_error, cosine = _flatten_metrics(response, finite_difference)
    status = "pass"
    failure: str | None = None
    if abs_error > AUDIT_ABS_ERROR_THRESHOLD or rel_error > AUDIT_REL_ERROR_THRESHOLD or cosine < AUDIT_COSINE_MIN:
        status = "reject"
        failure = "finite_difference_audit_exceeds_threshold"
    wall = time.perf_counter() - start
    unsigned = SuffixJVPCertificate(
        certificate_version=CERTIFICATE_VERSION,
        claim_boundary=CLAIM_BOUNDARY,
        source_hash=source_hash,
        model_hash=model_hash,
        primal_hash=tensor_sha256(primal64),
        tangent_hash=tensor_sha256(tangent64),
        logits_hash=tensor_sha256(logits),
        response_hash=tensor_sha256(response),
        finite_difference_hash=tensor_sha256(finite_difference),
        finite_difference_epsilon=epsilon,
        abs_error=abs_error,
        relative_error=rel_error,
        cosine=cosine,
        audit_abs_error_threshold=AUDIT_ABS_ERROR_THRESHOLD,
        audit_rel_error_threshold=AUDIT_REL_ERROR_THRESHOLD,
        audit_cosine_min=AUDIT_COSINE_MIN,
        jvp_calls=jvp_calls,
        forward_calls=forward_calls,
        wall_seconds=wall,
        # Conservative sum of every explicitly materialized tensor in this
        # audit.  It is not presented as allocator peak memory.
        memory_bytes_approx=_approx_memory_bytes(
            primal64,
            tangent64,
            logits,
            response,
            logits_repeat,
            response_repeat,
            plus,
            minus,
            finite_difference,
        ),
        status=status,
        failure=failure,
        certificate_hash="",
    )
    certificate = dataclasses.replace(unsigned, certificate_hash=certificate_hash(unsigned))
    if certificate.status != "pass":
        raise ValueError(f"suffix JVP finite-difference audit failed: {certificate.failure}")
    validate_suffix_jvp_certificate(
        certificate,
        expected_source_hash=source_hash,
        expected_model_hash=model_hash,
        expected_primal_hash=tensor_sha256(primal64),
        expected_tangent_hash=tensor_sha256(tangent64),
        expected_logits_hash=tensor_sha256(logits),
        expected_response_hash=tensor_sha256(response),
        expected_finite_difference_hash=tensor_sha256(finite_difference),
    )
    return logits, response, certificate


def certificate_to_json(certificate: SuffixJVPCertificate) -> dict[str, Any]:
    return dataclasses.asdict(certificate)


def tensors_to_probability_rows(logits: torch.Tensor) -> tuple[tuple[float, ...], ...]:
    cpu = logits.detach().to(dtype=torch.float64, device="cpu")
    if cpu.ndim != 2:
        raise ValueError("expected rank-2 token-by-vocab logits")
    if not torch.isfinite(cpu).all():
        raise ValueError("logits must be finite")
    probabilities = torch.softmax(cpu, dim=-1)
    return tuple(tuple(float(value) for value in row) for row in probabilities)


def tensor_to_rows(tensor: torch.Tensor) -> tuple[tuple[float, ...], ...]:
    cpu = tensor.detach().to(dtype=torch.float64, device="cpu")
    if cpu.ndim != 2:
        raise ValueError("expected a rank-2 token-by-vocab tensor")
    if not torch.isfinite(cpu).all():
        raise ValueError("tensor rows must be finite")
    return tuple(tuple(float(value) for value in row) for row in cpu)


def manifest_hash_from_parts(parts: Mapping[str, object]) -> str:
    return canonical_hash(parts)
