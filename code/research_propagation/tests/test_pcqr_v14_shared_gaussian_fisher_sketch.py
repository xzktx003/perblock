from __future__ import annotations

import dataclasses
import hashlib

import pytest

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v14_shared_gaussian_fisher_sketch import (
    CLAIM_BOUNDARY,
    ce_gn_pair_quadratic,
    generate_probe_tensor,
    sketch_certificate_hash,
    sketch_pair_hash,
    tensor_hash,
    build_sgfs_selection,
    validate_sgfs_selection,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"v14-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v14-fold-{index}".encode()).hexdigest() for index in range(3))
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))
SEED = 1234
ALPHA = 0.10


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _routes() -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(module_name=name, route_certificate_hash=_sha(f"route-{name}"), projected_step_hash=_sha(f"step-{name}"))
        for name in MODULES
    )


def _probe_hash(r: int) -> str:
    return tensor_hash(generate_probe_tensor(seed=SEED, fold_count=3, probe_count=r, token_count=2, vocab_size=3))


def _zero_rows() -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(0.0 for _ in row) for row in PROB_ROWS)


def _response_rows() -> dict[str, tuple[tuple[float, ...], ...]]:
    return {
        "m0": ((1.0, 0.0, -1.0), (0.5, 0.0, -0.5)),
        "m1": ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 0.5, -0.5)),
        "m3": ((0.5, -0.5, 0.0), (0.25, -0.25, 0.0)),
        "m4": _zero_rows(),
        "m5": _zero_rows(),
        "m6": _zero_rows(),
    }


def _folds(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    responses: dict[str, tuple[tuple[float, ...], ...]] | None = None,
    terminals: dict[str, float] | None = None,
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    responses = {name: _zero_rows() for name in MODULES} if responses is None else responses
    terminals = {name: -1.0 for name in MODULES} if terminals is None else terminals
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows = []
        for fold in range(3):
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold],
                    probability_rows=PROB_ROWS,
                    response_rows=responses[route.module_name],
                    reconstruction_first_order_delta=0.0,
                    terminal_first_order_delta=terminals[route.module_name],
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _build(routes, folds, *, r: int = 128, alpha: float = ALPHA, include_exact: bool = False):
    return build_sgfs_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        probe_seed=SEED,
        probe_count=r,
        alpha=alpha,
        expected_probe_tensor_hash=_probe_hash(r),
        include_exact_quadratic=include_exact,
    )


def _validate(cert, routes, folds, *, r: int = 128) -> None:
    validate_sgfs_selection(
        cert,
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_probe_tensor_hash=_probe_hash(r),
    )


def test_exact_enumeration_shared_probes_and_covariance_fixture() -> None:
    routes = _routes()
    folds = _folds(routes, responses=_response_rows(), terminals={name: -3.0 for name in MODULES})
    cert = _build(routes, folds, r=4096, include_exact=True)

    assert cert.claim_boundary == CLAIM_BOUNDARY
    assert cert.module_count == 7
    assert cert.pair_count == 21
    assert cert.bonferroni_family == 63
    assert len(cert.pair_universe) == 21
    assert cert.materialization_calls == 0
    assert cert.candidate_checkpoint_bytes == 0
    pair = next(pair for pair in cert.pair_universe if pair.pair_modules == ("m0", "m2"))
    exact = ce_gn_pair_quadratic(PROB_ROWS, _response_rows()["m0"], _response_rows()["m2"])
    assert exact > 0.0
    assert pair.fold_scores[0].exact_quadratic == exact
    assert abs(pair.fold_scores[0].q_hat - exact) / max(exact, 1e-12) < 0.08
    assert pair.fold_scores[0].q_ci_lower <= exact <= pair.fold_scores[0].q_ci_upper
    nonzero = [
        score
        for candidate in cert.pair_universe
        for score in candidate.fold_scores
        if score.exact_quadratic is not None and score.exact_quadratic > 1e-12
    ]
    assert len(nonzero) > 0
    assert max(abs(score.q_hat - score.exact_quadratic) / score.exact_quadratic for score in nonzero) < 0.08
    assert all(score.q_ci_lower <= score.exact_quadratic <= score.q_ci_upper for score in nonzero)
    _validate(cert, routes, folds, r=4096)


def test_core_supports_candidate_universes_larger_than_seven() -> None:
    modules = tuple(f"x{index}" for index in range(9))
    routes = tuple(
        ModuleRouteIdentity(
            module_name=name,
            route_certificate_hash=_sha(f"large-route-{name}"),
            projected_step_hash=_sha(f"large-step-{name}"),
        )
        for name in modules
    )
    folds = {}
    zero = _zero_rows()
    for route in routes:
        folds[route.module_name] = tuple(
            build_fold_logit_response(
                module_name=route.module_name,
                fold_index=fold,
                route=route,
                construction_identity_hash=CONSTRUCTION_ID,
                fold_identity_hash=FOLD_IDS[fold],
                probability_rows=PROB_ROWS,
                response_rows=zero,
                reconstruction_first_order_delta=0.0,
                terminal_first_order_delta=-1.0,
            )
            for fold in range(3)
        )
    r = 64
    probe_hash = tensor_hash(generate_probe_tensor(seed=SEED, fold_count=3, probe_count=r, token_count=2, vocab_size=3))
    cert = build_sgfs_selection(
        module_order=modules,
        routes=routes,
        fold_responses=folds,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        probe_seed=SEED,
        probe_count=r,
        alpha=ALPHA,
        expected_probe_tensor_hash=probe_hash,
    )
    assert cert.module_count == 9
    assert cert.pair_count == 36
    assert cert.bonferroni_family == 108
    assert len(cert.pair_universe) == 36


def test_separated_selected_case() -> None:
    routes = _routes()
    terminals = {name: -1.0 for name in MODULES}
    terminals.update({"m0": -10.0, "m1": -10.0})
    folds = _folds(routes, terminals=terminals)
    cert = _build(routes, folds)

    assert cert.status == "selected"
    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules == ("m0", "m1")
    assert all(score.surrogate_ci_upper <= 0 for score in cert.selected_pair.fold_scores)


def test_overlapping_inconclusive_and_all_positive_reject() -> None:
    routes = _routes()
    equal_folds = _folds(routes, terminals={name: -1.0 for name in MODULES})
    inconclusive = _build(routes, equal_folds)
    assert inconclusive.status == "inconclusive"
    assert inconclusive.failure == "winner_ci_overlaps_competitor"
    assert inconclusive.selected_pair is None

    positive_folds = _folds(routes, terminals={name: 1.0 for name in MODULES})
    rejected = _build(routes, positive_folds)
    assert rejected.status == "reject"
    assert rejected.failure == "no_gn_eligible_pair"
    assert all(not pair.gn_eligible for pair in rejected.pair_universe)


def test_probe_hash_r_posthoc_ci_resign_attacks_fail() -> None:
    routes = _routes()
    terminals = {name: -1.0 for name in MODULES}
    terminals.update({"m0": -10.0, "m1": -10.0})
    folds = _folds(routes, terminals=terminals)
    cert = _build(routes, folds)

    with pytest.raises(ValueError, match="probe tensor hash"):
        _ = build_sgfs_selection(
            module_order=MODULES,
            routes=routes,
            fold_responses=folds,
            expected_route_identity_universe_hash=route_identity_universe_hash(routes),
            expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
            probe_seed=SEED,
            probe_count=128,
            alpha=ALPHA,
            expected_probe_tensor_hash="0" * 64,
        )

    changed_r = dataclasses.replace(cert, probe_count=64, certificate_hash="")
    changed_r = dataclasses.replace(changed_r, certificate_hash=sketch_certificate_hash(changed_r))
    with pytest.raises(ValueError, match="differs|probe"):
        _validate(changed_r, routes, folds)

    changed_ci_pair = cert.pair_universe[0]
    changed_score = dataclasses.replace(changed_ci_pair.fold_scores[0], q_ci_upper=1.0)
    changed_pair_unsigned = dataclasses.replace(changed_ci_pair, fold_scores=(changed_score, *changed_ci_pair.fold_scores[1:]), pair_hash="")
    changed_pair = dataclasses.replace(changed_pair_unsigned, pair_hash=sketch_pair_hash(changed_pair_unsigned))
    changed_pairs = (changed_pair, *cert.pair_universe[1:])
    tampered = dataclasses.replace(cert, pair_universe=changed_pairs, certificate_hash="")
    tampered = dataclasses.replace(tampered, certificate_hash=sketch_certificate_hash(tampered))
    with pytest.raises(ValueError, match="differs|hash"):
        _validate(tampered, routes, folds)

    scaled = dict(_response_rows())
    scaled["m0"] = tuple(tuple(2.0 * value for value in row) for row in scaled["m0"])
    scaled_folds = _folds(routes, responses=scaled, terminals=terminals)
    with pytest.raises(ValueError, match="manifest|differs"):
        validate_sgfs_selection(
            cert,
            module_order=MODULES,
            routes=routes,
            fold_responses=scaled_folds,
            expected_route_identity_universe_hash=route_identity_universe_hash(routes),
            expected_fold_response_manifest_hash=fold_response_manifest_hash(scaled_folds),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
            expected_probe_tensor_hash=_probe_hash(128),
        )
