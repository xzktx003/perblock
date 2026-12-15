#!/usr/bin/env python3
"""PCQR-V15 Streaming Anytime Uniform Fisher-Gram Set Router.

This module is deliberately narrow: it certifies frozen response rows over a
pre-registered finite feasible-set family at pre-registered checkpoints.  It is
CPU-only statistical algebra over already-frozen folds, not a held-out guarantee
and not a parameter-Hessian claim.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FOLD_INDICES,
    FoldLogitResponse,
    ModuleRouteIdentity,
    ce_logit_hessian_bilinear,
    fold_response_hash,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)


ANYTIME_GRAM_VERSION = "pcqr_v15_anytime_uniform_fisher_gram_set_router_v1"
CLAIM_BOUNDARY = (
    "frozen-response CPU statistical algebra for preregistered feasible sets and checkpoints only; "
    "not heldout, not parameter Hessian"
)
FP64_BYTES = 8


@dataclasses.dataclass(frozen=True)
class FeasibleSet:
    set_id: str
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.set_id:
            raise ValueError("feasible set_id must be non-empty")
        if not self.weights:
            raise ValueError("feasible set weights must be non-empty")
        if any(not math.isfinite(value) for value in self.weights):
            raise ValueError("feasible set weights must be finite")


@dataclasses.dataclass(frozen=True)
class FoldSetScore:
    fold_index: int
    set_id: str
    first_order_delta: float
    q_hat: float
    q_ci_lower: float
    q_ci_upper: float
    surrogate_hat: float
    surrogate_lcb: float
    surrogate_ucb: float
    exact_quadratic: float | None


@dataclasses.dataclass(frozen=True)
class SetCertificate:
    set_id: str
    weights: tuple[float, ...]
    route_certificate_hashes: tuple[str, ...]
    projected_step_hashes: tuple[str, ...]
    fold_scores: tuple[FoldSetScore, ...]
    aggregate_surrogate_hat: float
    aggregate_surrogate_lcb: float
    aggregate_surrogate_ucb: float
    fold_complete_surrogate_ucb_le_zero: bool
    reject_reason: str | None
    set_hash: str


@dataclasses.dataclass(frozen=True)
class CheckpointCertificate:
    checkpoint_index: int
    probe_count: int
    alpha_spend: float
    dimension_bound: int
    eta: float
    status: str
    failure: str | None
    selected_set_id: str | None
    selected_set_hash: str | None
    set_certificates: tuple[SetCertificate, ...]
    gram_hash: str
    checkpoint_hash: str


@dataclasses.dataclass(frozen=True)
class AnytimeFisherGramCertificate:
    router_version: str
    claim_boundary: str
    module_order: tuple[str, ...]
    module_count: int
    feasible_family_hash: str
    feasible_set_count: int
    feasible_set_ids: tuple[str, ...]
    checkpoints: tuple[int, ...]
    delta: float
    construction_identity_hash: str
    fold_identity_hashes: tuple[str, str, str]
    route_identity_universe_hash: str
    fold_response_manifest_hash: str
    probe_seed: int
    probe_stream_hash: str
    consumed_probe_bytes_hash: str
    checkpoint_certificates: tuple[CheckpointCertificate, ...]
    stop_probe_count: int
    status: str
    failure: str | None
    selected_set_id: str | None
    selected_set_hash: str | None
    final_gram_hash: str
    gram_state_bytes: int
    peak_probe_bytes: int
    generated_probe_tensors: int
    generated_probe_scalar_values: int
    candidate_materialization_calls: int
    candidate_checkpoint_bytes: int
    certificate_hash: str


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a canonical SHA-256")


def _hash_float_matrix(name: str, matrix: np.ndarray) -> dict[str, object]:
    contiguous = np.ascontiguousarray(matrix, dtype=np.float64)
    return {
        "name": name,
        "dtype": str(contiguous.dtype),
        "shape": tuple(int(value) for value in contiguous.shape),
        "bytes_sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
    }


def gram_hash(grams: Mapping[int, np.ndarray]) -> str:
    return canonical_hash(tuple(_hash_float_matrix(f"fold-{fold}", grams[fold]) for fold in sorted(grams)))


def feasible_family_hash(feasible_sets: Sequence[FeasibleSet]) -> str:
    return canonical_hash(tuple(dataclasses.asdict(item) for item in feasible_sets))


def set_certificate_hash(certificate: SetCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("set_hash")
    return canonical_hash(payload)


def checkpoint_certificate_hash(certificate: CheckpointCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("checkpoint_hash")
    return canonical_hash(payload)


def anytime_certificate_hash(certificate: AnytimeFisherGramCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return canonical_hash(payload)


def probability_response_arrays(response: FoldLogitResponse) -> tuple[np.ndarray, np.ndarray]:
    probability = np.asarray(response.probability_rows, dtype=np.float64)
    rows = np.asarray(response.response_rows, dtype=np.float64)
    if probability.ndim != 2 or rows.ndim != 2 or probability.shape != rows.shape:
        raise ValueError("probability and response rows must be rank-2 with matching shape")
    if probability.shape[0] <= 0 or probability.shape[1] <= 0:
        raise ValueError("probability rows must be non-empty")
    if not np.all(np.isfinite(probability)) or not np.all(np.isfinite(rows)):
        raise ValueError("probability and response rows must be finite")
    if np.any(probability < 0.0) or not np.allclose(probability.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("each probability row must be non-negative and sum to one")
    return probability, rows


def fisher_cotangent_rows(probability_rows: np.ndarray, probe_rows: np.ndarray) -> np.ndarray:
    sqrt_p = np.sqrt(probability_rows)
    dot = np.sum(sqrt_p * probe_rows, axis=-1, keepdims=True)
    projected = probe_rows - sqrt_p * dot
    return sqrt_p * projected


def deterministic_gaussian_probe(*, seed: int, fold_index: int, probe_index: int, token_count: int, vocab_size: int) -> np.ndarray:
    if seed < 0:
        raise ValueError("probe_seed must be non-negative")
    if probe_index <= 0:
        raise ValueError("probe_index is one-based and must be positive")
    stream_seed = canonical_hash({"seed": seed, "fold_index": fold_index, "probe_index": probe_index})
    rng = np.random.default_rng(int(stream_seed[:16], 16))
    return rng.standard_normal((token_count, vocab_size), dtype=np.float64)


def probe_stream_hash(*, seed: int, fold_count: int, max_probe_count: int, token_count: int, vocab_size: int) -> str:
    if max_probe_count <= 0:
        raise ValueError("max_probe_count must be positive")
    return canonical_hash(
        {
            "algorithm": "sha256-seeded-per-fold-per-probe-numpy-default_rng-standard_normal-fp64",
            "seed": int(seed),
            "fold_count": int(fold_count),
            "max_probe_count": int(max_probe_count),
            "token_count": int(token_count),
            "vocab_size": int(vocab_size),
        }
    )


def module_projection_vector(
    probability_rows: np.ndarray,
    response_by_module: Mapping[str, np.ndarray],
    module_order: Sequence[str],
    probe_rows: np.ndarray,
) -> np.ndarray:
    cotangents = fisher_cotangent_rows(probability_rows, probe_rows)
    scale = math.sqrt(probability_rows.shape[0])
    return np.asarray(
        [float(np.sum(cotangents * response_by_module[name]) / scale) for name in module_order],
        dtype=np.float64,
    )


def _update_probe_bytes_hash(
    hasher: Any,
    *,
    fold_index: int,
    probe_index: int,
    probe: np.ndarray,
) -> None:
    contiguous = np.ascontiguousarray(probe, dtype=np.float64)
    header = json.dumps(
        {
            "fold_index": fold_index,
            "probe_index": probe_index,
            "dtype": str(contiguous.dtype),
            "shape": tuple(int(value) for value in contiguous.shape),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    hasher.update(len(header).to_bytes(8, "little"))
    hasher.update(header)
    hasher.update(contiguous.tobytes())


def stream_fisher_grams(
    *,
    module_order: Sequence[str],
    fold_probability_rows: Mapping[int, np.ndarray],
    fold_response_rows: Mapping[int, Mapping[str, np.ndarray]],
    seed: int,
    checkpoints: Sequence[int],
) -> dict[int, dict[int, np.ndarray]]:
    frozen_checkpoints = _validate_checkpoints(checkpoints)
    frozen_order = tuple(module_order)
    if set(fold_probability_rows) != set(FOLD_INDICES) or set(fold_response_rows) != set(FOLD_INDICES):
        raise ValueError("streaming inputs must exactly cover the frozen folds")
    fold_shapes = {tuple(fold_probability_rows[fold].shape) for fold in FOLD_INDICES}
    if len(fold_shapes) != 1:
        raise ValueError("all folds must have identical token and vocabulary shapes")
    token_count, vocab_size = fold_probability_rows[FOLD_INDICES[0]].shape
    grams = {fold: np.zeros((len(frozen_order), len(frozen_order)), dtype=np.float64) for fold in FOLD_INDICES}
    snapshots: dict[int, dict[int, np.ndarray]] = {}
    checkpoint_set = set(frozen_checkpoints)
    for probe_index in range(1, frozen_checkpoints[-1] + 1):
        for fold in FOLD_INDICES:
            probe = deterministic_gaussian_probe(
                seed=seed,
                fold_index=fold,
                probe_index=probe_index,
                token_count=token_count,
                vocab_size=vocab_size,
            )
            projection = module_projection_vector(
                fold_probability_rows[fold],
                fold_response_rows[fold],
                frozen_order,
                probe,
            )
            grams[fold] += np.outer(projection, projection)
        if probe_index in checkpoint_set:
            snapshots[probe_index] = {fold: grams[fold].copy() for fold in FOLD_INDICES}
    return snapshots


def exact_set_quadratic(
    probability_rows: Sequence[Sequence[float]],
    response_rows_by_module: Mapping[str, Sequence[Sequence[float]]],
    weights: Sequence[float],
    module_order: Sequence[str],
) -> float:
    combined: list[tuple[float, ...]] = []
    for token_index in range(len(probability_rows)):
        row = [
            math.fsum(
                float(weight) * float(response_rows_by_module[name][token_index][vocab_index])
                for weight, name in zip(weights, module_order, strict=True)
            )
            for vocab_index in range(len(probability_rows[token_index]))
        ]
        combined.append(tuple(row))
    return 0.5 * ce_logit_hessian_bilinear(probability_rows, tuple(combined), tuple(combined))


def _validate_module_order(module_order: Sequence[str]) -> tuple[str, ...]:
    frozen = tuple(str(name) for name in module_order)
    if len(frozen) < 1 or len(set(frozen)) != len(frozen) or any(not name for name in frozen):
        raise ValueError("module_order must contain unique non-empty modules")
    return frozen


def _validate_checkpoints(checkpoints: Sequence[int]) -> tuple[int, ...]:
    frozen = tuple(int(value) for value in checkpoints)
    if not frozen or any(value <= 0 for value in frozen) or tuple(sorted(frozen)) != frozen or len(set(frozen)) != len(frozen):
        raise ValueError("checkpoints must be a non-empty strictly increasing positive sequence")
    return frozen


def _validate_feasible_sets(feasible_sets: Sequence[FeasibleSet], module_count: int) -> tuple[FeasibleSet, ...]:
    frozen = tuple(feasible_sets)
    if len(frozen) < 1:
        raise ValueError("feasible_sets must be non-empty and preregistered")
    if len({item.set_id for item in frozen}) != len(frozen):
        raise ValueError("feasible set ids must be unique")
    normalized: list[FeasibleSet] = []
    for item in frozen:
        normalized_item = FeasibleSet(set_id=str(item.set_id), weights=tuple(float(value) for value in item.weights))
        if len(normalized_item.weights) != module_count:
            raise ValueError("each feasible set weight vector must match module_count")
        normalized.append(normalized_item)
    return tuple(normalized)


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
                raise ValueError("fold response certificate hash mismatch")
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


def _prepare_fold_arrays(
    module_order: Sequence[str],
    fold_responses: Mapping[str, tuple[FoldLogitResponse, ...]],
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, np.ndarray]]]:
    probabilities: dict[int, np.ndarray] = {}
    responses: dict[int, dict[str, np.ndarray]] = {}
    for fold in FOLD_INDICES:
        probability_rows, _ = probability_response_arrays(fold_responses[module_order[0]][fold])
        probabilities[fold] = probability_rows
        responses[fold] = {}
        for name in module_order:
            module_probability, response_rows = probability_response_arrays(fold_responses[name][fold])
            if not np.array_equal(probability_rows, module_probability):
                raise ValueError("all modules in a fold must share probability rows")
            responses[fold][name] = response_rows
    if len({tuple(probabilities[fold].shape) for fold in FOLD_INDICES}) != 1:
        raise ValueError("all folds must have identical token and vocabulary shapes")
    return probabilities, responses


def _eta(*, module_count: int, probe_count: int, checkpoint_index: int, fold_count: int, delta: float) -> tuple[float, float]:
    alpha_spend = delta / (checkpoint_index * (checkpoint_index + 1))
    t_value = math.sqrt(2.0 * math.log(2.0 * fold_count / alpha_spend))
    value = (math.sqrt(float(module_count)) + t_value) / math.sqrt(float(probe_count))
    return alpha_spend, value


def _set_certificates(
    *,
    feasible_sets: Sequence[FeasibleSet],
    module_order: Sequence[str],
    routes: Mapping[str, ModuleRouteIdentity],
    fold_responses: Mapping[str, tuple[FoldLogitResponse, ...]],
    grams: Mapping[int, np.ndarray],
    probe_count: int,
    eta: float,
    include_exact_quadratic: bool,
) -> tuple[SetCertificate, ...]:
    out: list[SetCertificate] = []
    for item in feasible_sets:
        weights = np.asarray(item.weights, dtype=np.float64)
        fold_scores: list[FoldSetScore] = []
        for fold in FOLD_INDICES:
            gram = grams[fold]
            q_hat = float(0.5 * weights @ gram @ weights / float(probe_count))
            q_lower = q_hat / ((1.0 + eta) * (1.0 + eta))
            q_upper = q_hat / ((1.0 - eta) * (1.0 - eta))
            first_order = math.fsum(
                weight * fold_responses[name][fold].first_order_delta
                for weight, name in zip(item.weights, module_order, strict=True)
            )
            exact = None
            if include_exact_quadratic:
                exact = exact_set_quadratic(
                    fold_responses[module_order[0]][fold].probability_rows,
                    {name: fold_responses[name][fold].response_rows for name in module_order},
                    item.weights,
                    module_order,
                )
            fold_scores.append(
                FoldSetScore(
                    fold_index=fold,
                    set_id=item.set_id,
                    first_order_delta=first_order,
                    q_hat=q_hat,
                    q_ci_lower=q_lower,
                    q_ci_upper=q_upper,
                    surrogate_hat=first_order + q_hat,
                    surrogate_lcb=first_order + q_lower,
                    surrogate_ucb=first_order + q_upper,
                    exact_quadratic=exact,
                )
            )
        aggregate_hat = math.fsum(score.surrogate_hat for score in fold_scores) / len(fold_scores)
        aggregate_lcb = math.fsum(score.surrogate_lcb for score in fold_scores) / len(fold_scores)
        aggregate_ucb = math.fsum(score.surrogate_ucb for score in fold_scores) / len(fold_scores)
        fold_complete = all(score.surrogate_ucb <= 0.0 for score in fold_scores)
        unsigned = SetCertificate(
            set_id=item.set_id,
            weights=item.weights,
            route_certificate_hashes=tuple(routes[name].route_certificate_hash for name in module_order),
            projected_step_hashes=tuple(routes[name].projected_step_hash for name in module_order),
            fold_scores=tuple(fold_scores),
            aggregate_surrogate_hat=aggregate_hat,
            aggregate_surrogate_lcb=aggregate_lcb,
            aggregate_surrogate_ucb=aggregate_ucb,
            fold_complete_surrogate_ucb_le_zero=fold_complete,
            reject_reason=None if fold_complete else "fold_surrogate_ucb_positive",
            set_hash="",
        )
        out.append(dataclasses.replace(unsigned, set_hash=set_certificate_hash(unsigned)))
    return tuple(out)


def _checkpoint_certificate(
    *,
    checkpoint_index: int,
    probe_count: int,
    module_count: int,
    delta: float,
    grams: Mapping[int, np.ndarray],
    feasible_sets: Sequence[FeasibleSet],
    module_order: Sequence[str],
    routes: Mapping[str, ModuleRouteIdentity],
    fold_responses: Mapping[str, tuple[FoldLogitResponse, ...]],
    include_exact_quadratic: bool,
) -> CheckpointCertificate:
    alpha_spend, eta = _eta(module_count=module_count, probe_count=probe_count, checkpoint_index=checkpoint_index, fold_count=len(FOLD_INDICES), delta=delta)
    if eta >= 1.0:
        unsigned = CheckpointCertificate(
            checkpoint_index=checkpoint_index,
            probe_count=probe_count,
            alpha_spend=alpha_spend,
            dimension_bound=module_count,
            eta=eta,
            status="inconclusive",
            failure="eta_ge_one",
            selected_set_id=None,
            selected_set_hash=None,
            set_certificates=(),
            gram_hash=gram_hash(grams),
            checkpoint_hash="",
        )
        return dataclasses.replace(unsigned, checkpoint_hash=checkpoint_certificate_hash(unsigned))
    sets = _set_certificates(
        feasible_sets=feasible_sets,
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        grams=grams,
        probe_count=probe_count,
        eta=eta,
        include_exact_quadratic=include_exact_quadratic,
    )
    eligible = [item for item in sets if item.fold_complete_surrogate_ucb_le_zero]
    status = "inconclusive"
    failure: str | None = "no_certified_safe_set"
    selected: SetCertificate | None = None
    if eligible:
        winner = min(eligible, key=lambda item: (item.aggregate_surrogate_ucb, item.aggregate_surrogate_hat, item.set_id, item.set_hash))
        competitors = [item for item in sets if item.set_hash != winner.set_hash]
        if all(winner.aggregate_surrogate_ucb < competitor.aggregate_surrogate_lcb for competitor in competitors):
            selected = winner
            status = "selected"
            failure = None
        else:
            status = "inconclusive"
            failure = "winner_ci_overlaps_competitor"
    elif all(
        any(score.surrogate_lcb > 0.0 for score in item.fold_scores)
        for item in sets
    ):
        # A set is certified unsafe if at least one fold has a strictly
        # positive lower bound. Reject only when every feasible set is
        # certified unsafe; a merely positive UCB is not evidence of harm.
        status = "reject"
        failure = "all_sets_certified_unsafe"
    unsigned = CheckpointCertificate(
        checkpoint_index=checkpoint_index,
        probe_count=probe_count,
        alpha_spend=alpha_spend,
        dimension_bound=module_count,
        eta=eta,
        status=status,
        failure=failure,
        selected_set_id=None if selected is None else selected.set_id,
        selected_set_hash=None if selected is None else selected.set_hash,
        set_certificates=sets,
        gram_hash=gram_hash(grams),
        checkpoint_hash="",
    )
    return dataclasses.replace(unsigned, checkpoint_hash=checkpoint_certificate_hash(unsigned))


def build_anytime_fisher_gram_selection(
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    feasible_sets: Sequence[FeasibleSet],
    checkpoints: Sequence[int],
    delta: float,
    probe_seed: int,
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    expected_feasible_family_hash: str | None = None,
    expected_probe_stream_hash: str | None = None,
    include_exact_quadratic: bool = False,
) -> AnytimeFisherGramCertificate:
    if not (0.0 < delta < 1.0) or not math.isfinite(delta):
        raise ValueError("delta must be finite and in (0,1)")
    if probe_seed < 0:
        raise ValueError("probe_seed must be non-negative")
    frozen_order, by_name, normalized, fold_hashes = _validate_inputs(
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        expected_route_identity_universe_hash=expected_route_identity_universe_hash,
        expected_fold_response_manifest_hash=expected_fold_response_manifest_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
    )
    frozen_sets = _validate_feasible_sets(feasible_sets, len(frozen_order))
    family_hash = feasible_family_hash(frozen_sets)
    if expected_feasible_family_hash is not None and family_hash != expected_feasible_family_hash:
        raise ValueError("feasible family hash mismatch")
    frozen_checkpoints = _validate_checkpoints(checkpoints)
    probabilities, responses = _prepare_fold_arrays(frozen_order, normalized)
    token_count, vocab_size = probabilities[FOLD_INDICES[0]].shape
    stream_hash = probe_stream_hash(
        seed=probe_seed,
        fold_count=len(FOLD_INDICES),
        max_probe_count=frozen_checkpoints[-1],
        token_count=token_count,
        vocab_size=vocab_size,
    )
    if expected_probe_stream_hash is not None and stream_hash != expected_probe_stream_hash:
        raise ValueError("probe stream hash mismatch")
    grams = {
        fold: np.zeros((len(frozen_order), len(frozen_order)), dtype=np.float64)
        for fold in FOLD_INDICES
    }
    checkpoint_positions = {
        probe_count: checkpoint_index
        for checkpoint_index, probe_count in enumerate(frozen_checkpoints, start=1)
    }
    consumed_probe_hasher = hashlib.sha256()
    checkpoint_certs: list[CheckpointCertificate] = []
    final_status = "inconclusive"
    final_failure: str | None = "max_checkpoint_inconclusive"
    selected_set_id: str | None = None
    selected_set_hash: str | None = None
    stop_probe_count = frozen_checkpoints[-1]
    for probe_index in range(1, frozen_checkpoints[-1] + 1):
        for fold in FOLD_INDICES:
            probe = deterministic_gaussian_probe(
                seed=probe_seed,
                fold_index=fold,
                probe_index=probe_index,
                token_count=token_count,
                vocab_size=vocab_size,
            )
            _update_probe_bytes_hash(
                consumed_probe_hasher,
                fold_index=fold,
                probe_index=probe_index,
                probe=probe,
            )
            projection = module_projection_vector(
                probabilities[fold],
                responses[fold],
                frozen_order,
                probe,
            )
            grams[fold] += np.outer(projection, projection)
        checkpoint_index = checkpoint_positions.get(probe_index)
        if checkpoint_index is None:
            continue
        cert = _checkpoint_certificate(
            checkpoint_index=checkpoint_index,
            probe_count=probe_index,
            module_count=len(frozen_order),
            delta=delta,
            grams=grams,
            feasible_sets=frozen_sets,
            module_order=frozen_order,
            routes=by_name,
            fold_responses=normalized,
            include_exact_quadratic=include_exact_quadratic,
        )
        checkpoint_certs.append(cert)
        stop_probe_count = probe_index
        if cert.status in {"selected", "reject"}:
            final_status = cert.status
            final_failure = cert.failure
            selected_set_id = cert.selected_set_id
            selected_set_hash = cert.selected_set_hash
            break
        if probe_index == frozen_checkpoints[-1]:
            final_status = "inconclusive"
            final_failure = "max_checkpoint_inconclusive"
    final_grams = grams
    unsigned = AnytimeFisherGramCertificate(
        router_version=ANYTIME_GRAM_VERSION,
        claim_boundary=CLAIM_BOUNDARY,
        module_order=frozen_order,
        module_count=len(frozen_order),
        feasible_family_hash=family_hash,
        feasible_set_count=len(frozen_sets),
        feasible_set_ids=tuple(item.set_id for item in frozen_sets),
        checkpoints=frozen_checkpoints,
        delta=float(delta),
        construction_identity_hash=expected_construction_identity_hash,
        fold_identity_hashes=fold_hashes,
        route_identity_universe_hash=expected_route_identity_universe_hash,
        fold_response_manifest_hash=expected_fold_response_manifest_hash,
        probe_seed=int(probe_seed),
        probe_stream_hash=stream_hash,
        consumed_probe_bytes_hash=consumed_probe_hasher.hexdigest(),
        checkpoint_certificates=tuple(checkpoint_certs),
        stop_probe_count=stop_probe_count,
        status=final_status,
        failure=final_failure,
        selected_set_id=selected_set_id,
        selected_set_hash=selected_set_hash,
        final_gram_hash=gram_hash(final_grams),
        gram_state_bytes=len(FOLD_INDICES) * len(frozen_order) * len(frozen_order) * FP64_BYTES,
        peak_probe_bytes=token_count * vocab_size * FP64_BYTES,
        generated_probe_tensors=stop_probe_count * len(FOLD_INDICES),
        generated_probe_scalar_values=stop_probe_count * len(FOLD_INDICES) * token_count * vocab_size,
        candidate_materialization_calls=0,
        candidate_checkpoint_bytes=0,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=anytime_certificate_hash(unsigned))


def validate_anytime_fisher_gram_selection(
    certificate: AnytimeFisherGramCertificate,
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    feasible_sets: Sequence[FeasibleSet],
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
) -> None:
    if certificate.certificate_hash != anytime_certificate_hash(certificate):
        raise ValueError("anytime Fisher-Gram certificate hash mismatch")
    if certificate.router_version != ANYTIME_GRAM_VERSION or certificate.claim_boundary != CLAIM_BOUNDARY:
        raise ValueError("anytime Fisher-Gram version/claim mismatch")
    if certificate.candidate_materialization_calls != 0 or certificate.candidate_checkpoint_bytes != 0:
        raise ValueError("candidate materialization/checkpoint is forbidden")
    for checkpoint in certificate.checkpoint_certificates:
        if checkpoint.checkpoint_hash != checkpoint_certificate_hash(checkpoint):
            raise ValueError("checkpoint hash mismatch")
        for set_cert in checkpoint.set_certificates:
            if set_cert.set_hash != set_certificate_hash(set_cert):
                raise ValueError("set certificate hash mismatch")
    rebuilt = build_anytime_fisher_gram_selection(
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        feasible_sets=feasible_sets,
        checkpoints=certificate.checkpoints,
        delta=certificate.delta,
        probe_seed=certificate.probe_seed,
        expected_route_identity_universe_hash=expected_route_identity_universe_hash,
        expected_fold_response_manifest_hash=expected_fold_response_manifest_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
        expected_feasible_family_hash=certificate.feasible_family_hash,
        expected_probe_stream_hash=certificate.probe_stream_hash,
        include_exact_quadratic=any(
            score.exact_quadratic is not None
            for checkpoint in certificate.checkpoint_certificates
            for set_cert in checkpoint.set_certificates
            for score in set_cert.fold_scores
        ),
    )
    if certificate != rebuilt:
        raise ValueError("anytime Fisher-Gram certificate differs from rebuilt certificate")
