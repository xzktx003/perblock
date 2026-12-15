#!/usr/bin/env python3
"""PCQR-V14 SGFS CPU Gate-A shared Gaussian Fisher sketch router.

SGFS is a frozen-response CPU statistical algebra certificate.  It estimates
the V13 token-mean CE-Gauss-Newton pair quadratic using shared Gaussian probes
without materializing candidate weights or checkpoints.  The claim is narrow:
this is not a Qwen result, not a held-out guarantee, and not a parameter-Hessian
claim.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import chi2  # type: ignore[import-untyped]

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    fold_response_hash,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)


SKETCH_VERSION = "pcqr_v14_shared_gaussian_fisher_sketch_gate_a_v1"
CLAIM_BOUNDARY = "frozen-response CPU statistical algebra only; not Qwen, not heldout, not parameter Hessian"
FOLD_INDICES = (0, 1, 2)
TOP_M = 2


@dataclasses.dataclass(frozen=True)
class FoldPairSketchScore:
    fold_index: int
    first_order_delta: float
    q_hat: float
    q_ci_lower: float
    q_ci_upper: float
    surrogate_hat: float
    surrogate_ci_lower: float
    surrogate_ci_upper: float
    exact_quadratic: float | None


@dataclasses.dataclass(frozen=True)
class SketchPairCertificate:
    pair_modules: tuple[str, str]
    route_certificate_hashes: tuple[str, str]
    projected_step_hashes: tuple[str, str]
    fold_scores: tuple[FoldPairSketchScore, ...]
    aggregate_surrogate_hat: float
    aggregate_surrogate_lcb: float
    aggregate_surrogate_ucb: float
    gn_eligible: bool
    reject_reason: str | None
    pair_hash: str


@dataclasses.dataclass(frozen=True)
class SharedGaussianFisherSketchCertificate:
    sketch_version: str
    claim_boundary: str
    module_order: tuple[str, ...]
    module_count: int
    pair_count: int
    construction_identity_hash: str
    fold_identity_hashes: tuple[str, str, str]
    route_identity_universe_hash: str
    fold_response_manifest_hash: str
    probe_seed: int
    probe_count: int
    alpha: float
    bonferroni_family: int
    probe_tensor_hash: str
    projection_manifest_hash: str
    pair_universe_hash: str
    pair_universe: tuple[SketchPairCertificate, ...]
    status: str
    failure: str | None
    selected_pair: SketchPairCertificate | None
    selected_pair_hash: str | None
    candidate_checkpoint_bytes: int
    materialization_calls: int
    certificate_hash: str


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{name} must be a lowercase SHA256 hex digest")


def _validate_module_order(module_order: Sequence[str]) -> tuple[str, ...]:
    frozen = tuple(module_order)
    if len(frozen) < TOP_M or len(set(frozen)) != len(frozen) or any(not name for name in frozen):
        raise ValueError("module_order must contain at least two unique modules")
    return frozen


def tensor_hash(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return canonical_hash(
        {
            "dtype": str(contiguous.dtype),
            "shape": tuple(int(v) for v in contiguous.shape),
            "bytes_sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        }
    )


def sketch_pair_hash(pair: SketchPairCertificate) -> str:
    payload = dataclasses.asdict(pair)
    payload.pop("pair_hash")
    return canonical_hash(payload)


def sketch_certificate_hash(certificate: SharedGaussianFisherSketchCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return canonical_hash(payload)


def probability_response_arrays(response: FoldLogitResponse) -> tuple[np.ndarray, np.ndarray]:
    probability = np.asarray(response.probability_rows, dtype=np.float64)
    rows = np.asarray(response.response_rows, dtype=np.float64)
    if probability.ndim != 2 or rows.ndim != 2 or probability.shape != rows.shape:
        raise ValueError("probability and response rows must be rank-2 with matching shape")
    if probability.shape[0] <= 0:
        raise ValueError("token count must be positive")
    if not np.all(np.isfinite(probability)) or not np.all(np.isfinite(rows)):
        raise ValueError("probability and response rows must be finite")
    if np.any(probability < 0.0) or not np.allclose(probability.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("each probability row must be non-negative and sum to one")
    return probability, rows


def ce_gn_pair_quadratic(probability_rows: Sequence[Sequence[float]], lhs_rows: Sequence[Sequence[float]], rhs_rows: Sequence[Sequence[float]]) -> float:
    probability = np.asarray(probability_rows, dtype=np.float64)
    lhs = np.asarray(lhs_rows, dtype=np.float64)
    rhs = np.asarray(rhs_rows, dtype=np.float64)
    pair = lhs + rhs
    weighted_sq = np.sum(probability * pair * pair, axis=1)
    weighted_mean = np.sum(probability * pair, axis=1)
    return float(0.5 * math.fsum((float(v) for v in weighted_sq - weighted_mean * weighted_mean)) / probability.shape[0])


def generate_probe_tensor(*, seed: int, fold_count: int, probe_count: int, token_count: int, vocab_size: int) -> np.ndarray:
    if probe_count <= 0:
        raise ValueError("probe_count must be positive")
    if seed < 0:
        raise ValueError("probe seed must be non-negative")
    rng = np.random.default_rng(seed)
    return rng.standard_normal((fold_count, probe_count, token_count, vocab_size), dtype=np.float64)


def fisher_cotangent_rows(probability_rows: np.ndarray, probe_rows: np.ndarray) -> np.ndarray:
    sqrt_p = np.sqrt(probability_rows)
    dot = np.sum(sqrt_p * probe_rows, axis=-1, keepdims=True)
    projected = probe_rows - sqrt_p * dot
    return sqrt_p * projected


def shared_module_scalars(probability_rows: np.ndarray, response_by_module: Mapping[str, np.ndarray], probes: np.ndarray) -> dict[str, tuple[float, ...]]:
    token_count = probability_rows.shape[0]
    cotangents = fisher_cotangent_rows(probability_rows, probes)
    out: dict[str, tuple[float, ...]] = {}
    for name, response in response_by_module.items():
        values = np.sum(cotangents * response[None, :, :], axis=(1, 2)) / math.sqrt(token_count)
        out[name] = tuple(float(v) for v in values)
    return out


def _chi_square_ci(q_hat: float, *, probe_count: int, alpha: float, bonferroni_family: int) -> tuple[float, float]:
    if q_hat < 0 or not math.isfinite(q_hat):
        raise ValueError("q_hat must be finite and non-negative")
    if bonferroni_family <= 0:
        raise ValueError("bonferroni_family must be positive")
    per_interval_alpha = alpha / bonferroni_family
    lower_quantile = float(chi2.ppf(per_interval_alpha / 2.0, probe_count))
    upper_quantile = float(chi2.ppf(1.0 - per_interval_alpha / 2.0, probe_count))
    if lower_quantile <= 0.0 or upper_quantile <= 0.0:
        raise ValueError("invalid chi-square quantiles")
    return probe_count * q_hat / upper_quantile, probe_count * q_hat / lower_quantile


def _normalize_fold_hashes(expected_fold_identity_hashes: Sequence[str]) -> tuple[str, str, str]:
    values = tuple(expected_fold_identity_hashes)
    if len(values) != 3:
        raise ValueError("expected_fold_identity_hashes must contain exactly three folds")
    for value in values:
        _require_sha256("fold identity hash", value)
    return values[0], values[1], values[2]


def _validate_inputs(
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, ModuleRouteIdentity], dict[str, tuple[FoldLogitResponse, ...]], tuple[str, str, str]]:
    frozen_order = _validate_module_order(module_order)
    _require_sha256("expected_route_identity_universe_hash", expected_route_identity_universe_hash)
    _require_sha256("expected_fold_response_manifest_hash", expected_fold_response_manifest_hash)
    _require_sha256("expected_construction_identity_hash", expected_construction_identity_hash)
    fold_hashes = _normalize_fold_hashes(expected_fold_identity_hashes)
    if len(routes) != len(frozen_order):
        raise ValueError("route universe must contain exactly one route per module")
    by_name = {route.module_name: route for route in routes}
    if set(by_name) != set(frozen_order) or len(by_name) != len(frozen_order):
        raise ValueError("routes must exactly cover module_order")
    actual_route_hash = route_identity_universe_hash(tuple(by_name[name] for name in frozen_order))
    if actual_route_hash != expected_route_identity_universe_hash:
        raise ValueError("route identity universe hash mismatch")
    if set(fold_responses) != set(frozen_order):
        raise ValueError("fold responses must exactly cover module_order")
    normalized: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for name in frozen_order:
        route = by_name[name]
        rows = tuple(fold_responses[name])
        if tuple(row.fold_index for row in rows) != FOLD_INDICES:
            raise ValueError("fold responses must use frozen folds 0,1,2")
        for row in rows:
            if row.certificate_hash != fold_response_hash(row):
                raise ValueError("fold response hash mismatch")
            if row.module_name != name:
                raise ValueError("fold response module mismatch")
            if row.construction_identity_hash != expected_construction_identity_hash:
                raise ValueError("construction identity mismatch")
            if row.fold_identity_hash != fold_hashes[row.fold_index]:
                raise ValueError("fold identity mismatch")
            if row.route_certificate_hash != route.route_certificate_hash or row.projected_step_hash != route.projected_step_hash:
                raise ValueError("route/step identity mismatch")
        normalized[name] = rows
    if fold_response_manifest_hash(normalized) != expected_fold_response_manifest_hash:
        raise ValueError("fold response manifest hash mismatch")
    return frozen_order, by_name, normalized, fold_hashes


def build_sgfs_selection(
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    probe_seed: int,
    probe_count: int,
    alpha: float,
    expected_probe_tensor_hash: str | None = None,
    include_exact_quadratic: bool = False,
) -> SharedGaussianFisherSketchCertificate:
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError("alpha must be finite and in (0,1)")
    frozen_order, by_name, normalized, fold_hashes = _validate_inputs(
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        expected_route_identity_universe_hash=expected_route_identity_universe_hash,
        expected_fold_response_manifest_hash=expected_fold_response_manifest_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
    )
    pair_count = math.comb(len(frozen_order), TOP_M)
    bonferroni_family = pair_count * len(FOLD_INDICES)
    first_probability, _ = probability_response_arrays(normalized[frozen_order[0]][0])
    token_count, vocab_size = first_probability.shape
    probes = generate_probe_tensor(seed=probe_seed, fold_count=3, probe_count=probe_count, token_count=token_count, vocab_size=vocab_size)
    probe_hash = tensor_hash(probes)
    if expected_probe_tensor_hash is not None and probe_hash != expected_probe_tensor_hash:
        raise ValueError("probe tensor hash mismatch")
    projections: dict[int, dict[str, tuple[float, ...]]] = {}
    pairs: list[SketchPairCertificate] = []
    for fold_index in FOLD_INDICES:
        probability_rows, _ = probability_response_arrays(normalized[frozen_order[0]][fold_index])
        response_by_module: dict[str, np.ndarray] = {}
        for name in frozen_order:
            module_probability, response = probability_response_arrays(normalized[name][fold_index])
            if not np.array_equal(probability_rows, module_probability):
                raise ValueError("all modules in a fold must share probability rows")
            response_by_module[name] = response
        projections[fold_index] = shared_module_scalars(probability_rows, response_by_module, probes[fold_index])
    for left_index, lhs in enumerate(frozen_order):
        for rhs in frozen_order[left_index + 1 :]:
            fold_scores: list[FoldPairSketchScore] = []
            gn_eligible = True
            reject_reason: str | None = None
            for fold_index in FOLD_INDICES:
                lhs_response = normalized[lhs][fold_index]
                rhs_response = normalized[rhs][fold_index]
                pair_samples = tuple(
                    0.5 * (left + right) * (left + right)
                    for left, right in zip(projections[fold_index][lhs], projections[fold_index][rhs], strict=True)
                )
                q_hat = math.fsum(pair_samples) / probe_count
                q_lower, q_upper = _chi_square_ci(
                    q_hat,
                    probe_count=probe_count,
                    alpha=alpha,
                    bonferroni_family=bonferroni_family,
                )
                first_order = lhs_response.first_order_delta + rhs_response.first_order_delta
                surrogate_hat = first_order + q_hat
                surrogate_lcb = first_order + q_lower
                surrogate_ucb = first_order + q_upper
                if surrogate_ucb > 0.0:
                    gn_eligible = False
                    reject_reason = "fold_surrogate_ucb_positive"
                exact = None
                if include_exact_quadratic:
                    exact = ce_gn_pair_quadratic(lhs_response.probability_rows, lhs_response.response_rows, rhs_response.response_rows)
                fold_scores.append(
                    FoldPairSketchScore(
                        fold_index=fold_index,
                        first_order_delta=first_order,
                        q_hat=q_hat,
                        q_ci_lower=q_lower,
                        q_ci_upper=q_upper,
                        surrogate_hat=surrogate_hat,
                        surrogate_ci_lower=surrogate_lcb,
                        surrogate_ci_upper=surrogate_ucb,
                        exact_quadratic=exact,
                    )
                )
            aggregate_hat = math.fsum(score.surrogate_hat for score in fold_scores) / len(fold_scores)
            aggregate_lcb = math.fsum(score.surrogate_ci_lower for score in fold_scores) / len(fold_scores)
            aggregate_ucb = math.fsum(score.surrogate_ci_upper for score in fold_scores) / len(fold_scores)
            unsigned = SketchPairCertificate(
                pair_modules=(lhs, rhs),
                route_certificate_hashes=(by_name[lhs].route_certificate_hash, by_name[rhs].route_certificate_hash),
                projected_step_hashes=(by_name[lhs].projected_step_hash, by_name[rhs].projected_step_hash),
                fold_scores=tuple(fold_scores),
                aggregate_surrogate_hat=aggregate_hat,
                aggregate_surrogate_lcb=aggregate_lcb,
                aggregate_surrogate_ucb=aggregate_ucb,
                gn_eligible=gn_eligible,
                reject_reason=reject_reason,
                pair_hash="",
            )
            pairs.append(dataclasses.replace(unsigned, pair_hash=sketch_pair_hash(unsigned)))
    if len(pairs) != pair_count:
        raise RuntimeError("pair enumeration does not match the candidate universe")
    candidates = [pair for pair in pairs if pair.gn_eligible]
    selected: SketchPairCertificate | None = None
    status = "reject"
    failure: str | None = "no_gn_eligible_pair"
    if candidates:
        winner = min(candidates, key=lambda pair: (pair.aggregate_surrogate_ucb, pair.aggregate_surrogate_hat, pair.pair_modules, pair.pair_hash))
        competitors = [pair for pair in pairs if pair.pair_hash != winner.pair_hash]
        separated = all(winner.aggregate_surrogate_ucb < competitor.aggregate_surrogate_lcb for competitor in competitors)
        if separated:
            selected = winner
            status = "selected"
            failure = None
        else:
            status = "inconclusive"
            failure = "winner_ci_overlaps_competitor"
    pair_universe_hash = canonical_hash(tuple(dataclasses.asdict(pair) for pair in pairs))
    projection_manifest_hash = canonical_hash(projections)
    unsigned_cert = SharedGaussianFisherSketchCertificate(
        sketch_version=SKETCH_VERSION,
        claim_boundary=CLAIM_BOUNDARY,
        module_order=frozen_order,
        module_count=len(frozen_order),
        pair_count=pair_count,
        construction_identity_hash=expected_construction_identity_hash,
        fold_identity_hashes=fold_hashes,
        route_identity_universe_hash=expected_route_identity_universe_hash,
        fold_response_manifest_hash=expected_fold_response_manifest_hash,
        probe_seed=probe_seed,
        probe_count=probe_count,
        alpha=alpha,
        bonferroni_family=bonferroni_family,
        probe_tensor_hash=probe_hash,
        projection_manifest_hash=projection_manifest_hash,
        pair_universe_hash=pair_universe_hash,
        pair_universe=tuple(pairs),
        status=status,
        failure=failure,
        selected_pair=selected,
        selected_pair_hash=None if selected is None else selected.pair_hash,
        candidate_checkpoint_bytes=0,
        materialization_calls=0,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned_cert, certificate_hash=sketch_certificate_hash(unsigned_cert))


def validate_sgfs_selection(
    certificate: SharedGaussianFisherSketchCertificate,
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    expected_probe_tensor_hash: str,
) -> None:
    if certificate.certificate_hash != sketch_certificate_hash(certificate):
        raise ValueError("SGFS certificate hash mismatch")
    if certificate.candidate_checkpoint_bytes != 0 or certificate.materialization_calls != 0:
        raise ValueError("SGFS certificate illegally records materialization/checkpoint")
    if certificate.claim_boundary != CLAIM_BOUNDARY or certificate.sketch_version != SKETCH_VERSION:
        raise ValueError("SGFS claim/version mismatch")
    for pair in certificate.pair_universe:
        if pair.pair_hash != sketch_pair_hash(pair):
            raise ValueError("SGFS pair hash mismatch")
    rebuilt = build_sgfs_selection(
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        expected_route_identity_universe_hash=expected_route_identity_universe_hash,
        expected_fold_response_manifest_hash=expected_fold_response_manifest_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
        probe_seed=certificate.probe_seed,
        probe_count=certificate.probe_count,
        alpha=certificate.alpha,
        expected_probe_tensor_hash=expected_probe_tensor_hash,
        include_exact_quadratic=any(score.exact_quadratic is not None for pair in certificate.pair_universe for score in pair.fold_scores),
    )
    if certificate != rebuilt:
        raise ValueError("SGFS certificate differs from rebuilt certificate")
