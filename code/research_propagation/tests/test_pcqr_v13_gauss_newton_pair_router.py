from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

import research_propagation.pcqr_v13_gauss_newton_pair_router as gnpir
from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    PAIR_ROUTER_VERSION,
    TOP_M,
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    build_gauss_newton_pair_selection,
    build_pair_gate_manifest,
    ce_logit_hessian_bilinear,
    fold_response_manifest_hash,
    gauss_newton_pair_hash,
    gauss_newton_selection_hash,
    pair_gate_manifest_hash,
    route_identity_universe_hash,
    validate_gauss_newton_pair_selection,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"v13-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v13-fold-{index}".encode()).hexdigest() for index in range(3))
SOURCE_MANIFEST_HASH = hashlib.sha256(b"jfar-first-order-eligible").hexdigest()
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _routes() -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(
            module_name=name,
            route_certificate_hash=_sha(f"route-{name}"),
            projected_step_hash=_sha(f"step-{name}"),
        )
        for name in MODULES
    )


def _all_pairs() -> tuple[tuple[str, str], ...]:
    return tuple((lhs, rhs) for left, lhs in enumerate(MODULES) for rhs in MODULES[left + 1 :])


def _manifest(eligible_pairs: tuple[tuple[str, str], ...] | None = None):
    return build_pair_gate_manifest(
        module_order=MODULES,
        eligible_pairs=_all_pairs() if eligible_pairs is None else eligible_pairs,
        source_manifest_hash=SOURCE_MANIFEST_HASH,
    )


BASE_RESPONSES = {
    "m0": ((1.0, 0.0, -1.0), (0.5, 0.0, -0.5)),
    "m1": ((0.0, 1.0, -1.0), (0.0, 0.5, -0.5)),
    "m2": ((-1.0, 1.0, 0.0), (-0.5, 0.5, 0.0)),
    "m3": ((1.0, 1.0, -2.0), (0.5, 0.5, -1.0)),
    "m4": ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
    "m5": ((0.5, -1.0, 0.5), (0.25, -0.5, 0.25)),
    "m6": ((-0.5, -0.5, 1.0), (-0.25, -0.25, 0.5)),
}


def _fold_responses(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    first_order: dict[str, tuple[float, float]] | None = None,
    responses: dict[str, tuple[tuple[float, ...], ...]] | None = None,
    probability: tuple[tuple[float, ...], ...] = PROB_ROWS,
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    first_order = {} if first_order is None else first_order
    responses = BASE_RESPONSES if responses is None else responses
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows = []
        rec, term = first_order.get(route.module_name, (-0.2, -1.5))
        for fold in range(3):
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold],
                    probability_rows=probability,
                    response_rows=responses[route.module_name],
                    reconstruction_first_order_delta=rec,
                    terminal_first_order_delta=term,
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _build(
    routes: tuple[ModuleRouteIdentity, ...],
    responses: dict[str, tuple[FoldLogitResponse, ...]],
    *,
    manifest=None,
):
    gate = _manifest() if manifest is None else manifest
    return build_gauss_newton_pair_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=responses,
        pair_gate_manifest=gate,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(responses),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=gate.manifest_hash,
    )


def _validate(cert, routes, responses, *, manifest=None) -> None:
    gate = _manifest() if manifest is None else manifest
    validate_gauss_newton_pair_selection(
        cert,
        module_order=MODULES,
        routes=routes,
        fold_responses=responses,
        pair_gate_manifest=gate,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(responses),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=gate.manifest_hash,
    )


def test_gate_a_enumerates_twenty_one_pairs_and_no_work_bytes() -> None:
    routes = _routes()
    responses = _fold_responses(routes)
    cert = _build(routes, responses)

    assert cert.pair_router_version == PAIR_ROUTER_VERSION
    assert cert.top_m == TOP_M
    assert cert.router_claim_boundary == "frozen_logit_linearization_gauss_newton_not_parameter_hessian_not_heldout_guarantee"
    assert len(cert.pair_universe) == 21
    assert cert.status == "selected"
    assert cert.selected_pair is not None
    assert cert.candidate_checkpoint_bytes == 0
    assert cert.materialization_calls == 0
    assert all(pair.candidate_checkpoint_bytes == 0 and pair.materialization_calls == 0 for pair in cert.pair_universe)
    _validate(cert, routes, responses)


def test_self_cross_decomposition_equals_combined_quadratic() -> None:
    routes = _routes()
    responses = _fold_responses(routes)
    cert = _build(routes, responses)
    pair = next(item for item in cert.pair_universe if item.pair_modules == ("m0", "m1"))
    score = pair.fold_scores[0]
    lhs = responses["m0"][0]
    rhs = responses["m1"][0]
    expected_cross = ce_logit_hessian_bilinear(PROB_ROWS, lhs.response_rows, rhs.response_rows)
    token_cross = []
    for probability_row, lhs_row, rhs_row in zip(PROB_ROWS, lhs.response_rows, rhs.response_rows, strict=True):
        weighted = sum(prob * left * right for prob, left, right in zip(probability_row, lhs_row, rhs_row, strict=True))
        lhs_mean = sum(prob * left for prob, left in zip(probability_row, lhs_row, strict=True))
        rhs_mean = sum(prob * right for prob, right in zip(probability_row, rhs_row, strict=True))
        token_cross.append(weighted - lhs_mean * rhs_mean)
    combined = tuple(
        tuple(left + right for left, right in zip(lhs_row, rhs_row, strict=True))
        for lhs_row, rhs_row in zip(lhs.response_rows, rhs.response_rows, strict=True)
    )
    expected_combined = 0.5 * ce_logit_hessian_bilinear(PROB_ROWS, combined, combined)
    expected_combined_surrogate = score.first_order_delta + expected_combined

    assert score.cross_bilinear == expected_cross
    assert score.cross_bilinear == sum(token_cross) / len(token_cross)
    assert abs(score.combined_quadratic_surrogate - expected_combined_surrogate) <= score.decomposition_tolerance
    assert score.decomposition_abs_error <= score.decomposition_tolerance


def test_reconstruction_delta_is_audit_only_terminal_delta_drives_gn_score() -> None:
    routes = _routes()
    zeros = {name: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for name in MODULES}
    base = _build(routes, _fold_responses(routes, responses=zeros, first_order={name: (-1.0, -0.2) for name in MODULES}))
    changed_reconstruction = _build(
        routes,
        _fold_responses(routes, responses=zeros, first_order={name: (999.0, -0.2) for name in MODULES}),
    )
    changed_terminal = _build(
        routes,
        _fold_responses(routes, responses=zeros, first_order={name: (-1.0, -0.3) for name in MODULES}),
    )

    assert base.selected_pair is not None
    assert changed_reconstruction.selected_pair is not None
    assert changed_terminal.selected_pair is not None
    assert base.selected_pair.mean_gn_surrogate == changed_reconstruction.selected_pair.mean_gn_surrogate
    assert changed_terminal.selected_pair.mean_gn_surrogate < base.selected_pair.mean_gn_surrogate


def test_zero_interaction_degenerates_to_additive_first_order_gate() -> None:
    routes = _routes()
    zeros = {name: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for name in MODULES}
    first = {name: (1000.0, -0.1 * (7 - index)) for index, name in enumerate(MODULES)}
    cert = _build(routes, _fold_responses(routes, responses=zeros, first_order=first))

    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules == ("m0", "m1")
    assert all(score.cross_bilinear == 0.0 for score in cert.selected_pair.fold_scores)


def test_positive_cross_makes_original_top2_change_selection() -> None:
    routes = _routes()
    responses = {
        "m0": ((1.0, 0.0, -1.0), (1.0, 0.0, -1.0)),
        "m1": ((10.0, 0.0, -10.0), (10.0, 0.0, -10.0)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 1.0, -1.0)),
        "m3": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "m4": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "m5": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "m6": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    }
    first = {
        "m0": (0.0, -1.0),
        "m1": (0.0, -0.99),
        "m2": (0.0, -0.98),
        "m3": (0.0, 0.5),
        "m4": (0.0, 0.5),
        "m5": (0.0, 0.5),
        "m6": (0.0, 0.5),
    }
    cert = _build(routes, _fold_responses(routes, responses=responses, first_order=first))

    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules != ("m0", "m1")
    assert cert.selected_pair.pair_modules == ("m0", "m2")
    original_top2 = next(pair for pair in cert.pair_universe if pair.pair_modules == ("m0", "m1"))
    assert original_top2.fold_scores[0].cross_bilinear > 0


def test_negative_cross_expresses_complementarity() -> None:
    routes = _routes()
    responses = {
        "m0": ((1.0, 0.0, -1.0), (1.0, 0.0, -1.0)),
        "m1": ((-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 1.0, -1.0)),
        "m3": ((0.5, -0.5, 0.0), (0.5, -0.5, 0.0)),
        "m4": ((0.25, 0.25, -0.5), (0.25, 0.25, -0.5)),
        "m5": ((0.2, -0.4, 0.2), (0.2, -0.4, 0.2)),
        "m6": ((-0.2, -0.2, 0.4), (-0.2, -0.2, 0.4)),
    }
    first = {name: (0.0, -0.1) for name in MODULES}
    cert = _build(routes, _fold_responses(routes, responses=responses, first_order=first))

    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules == ("m0", "m1")
    assert cert.selected_pair.fold_scores[0].cross_bilinear < 0


def test_probability_shape_nan_hash_and_tamper_rejected() -> None:
    routes = _routes()
    responses = _fold_responses(routes)

    with pytest.raises(ValueError, match="sum"):
        _fold_responses(routes, probability=((0.2, 0.2, 0.2),))

    with pytest.raises(ValueError, match="shape"):
        build_fold_logit_response(
            module_name="m0",
            fold_index=0,
            route=routes[0],
            construction_identity_hash=CONSTRUCTION_ID,
            fold_identity_hash=FOLD_IDS[0],
            probability_rows=PROB_ROWS,
            response_rows=((0.0, 1.0), (0.0, 1.0)),
            reconstruction_first_order_delta=0.0,
            terminal_first_order_delta=0.0,
        )

    with pytest.raises(ValueError, match="finite"):
        _fold_responses(routes, responses={**BASE_RESPONSES, "m0": ((float("nan"), 0.0, 0.0), (0.0, 0.0, 0.0))})

    first = responses["m0"][0]
    with pytest.raises(ValueError, match="certificate hash"):
        dataclasses.replace(first, route_certificate_hash=_sha("stale"))

    cert = _build(routes, responses)
    tampered_pair = dataclasses.replace(cert.pair_universe[0], mean_gn_surrogate=123.0)
    tampered_universe = (tampered_pair, *cert.pair_universe[1:])
    forged = dataclasses.replace(cert, pair_universe=tampered_universe, certificate_hash="")
    forged = dataclasses.replace(forged, certificate_hash=gauss_newton_selection_hash(forged))
    with pytest.raises(ValueError, match="pair certificate hash"):
        _validate(forged, routes, responses)


def test_non_psd_abnormality_is_rejected_by_tamper(monkeypatch: pytest.MonkeyPatch) -> None:
    routes = _routes()
    monkeypatch.setattr(gnpir, "ce_logit_hessian_bilinear", lambda *_args, **_kwargs: -1.0)
    with pytest.raises(ValueError, match="PSD"):
        build_fold_logit_response(
            module_name="m0",
            fold_index=0,
            route=routes[0],
            construction_identity_hash=CONSTRUCTION_ID,
            fold_identity_hash=FOLD_IDS[0],
            probability_rows=PROB_ROWS,
            response_rows=BASE_RESPONSES["m0"],
            reconstruction_first_order_delta=0.0,
            terminal_first_order_delta=0.0,
        )


def test_allowlist_fail_closed_and_hash_binding() -> None:
    routes = _routes()
    responses = _fold_responses(routes)
    empty_manifest = _manifest(())
    cert = _build(routes, responses, manifest=empty_manifest)
    assert cert.status == "reject"
    assert cert.failure == "no_gn_eligible_pair"
    assert cert.selected_pair is None

    with pytest.raises(ValueError, match="externally frozen hash"):
        build_gauss_newton_pair_selection(
            module_order=MODULES,
            routes=routes,
            fold_responses=responses,
            pair_gate_manifest=empty_manifest,
            expected_route_identity_universe_hash=_sha("wrong-route-universe"),
            expected_fold_response_manifest_hash=fold_response_manifest_hash(responses),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
            expected_pair_gate_manifest_hash=empty_manifest.manifest_hash,
        )

    with pytest.raises(ValueError, match="response manifest"):
        build_gauss_newton_pair_selection(
            module_order=MODULES,
            routes=routes,
            fold_responses=responses,
            pair_gate_manifest=empty_manifest,
            expected_route_identity_universe_hash=route_identity_universe_hash(routes),
            expected_fold_response_manifest_hash=_sha("wrong-response-manifest"),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
            expected_pair_gate_manifest_hash=empty_manifest.manifest_hash,
        )

    forged_manifest = dataclasses.replace(empty_manifest, source_manifest_hash=_sha("other"), manifest_hash="")
    forged_manifest = dataclasses.replace(forged_manifest, manifest_hash=pair_gate_manifest_hash(forged_manifest))
    with pytest.raises(ValueError, match="manifest must match"):
        build_gauss_newton_pair_selection(
            module_order=MODULES,
            routes=routes,
            fold_responses=responses,
            pair_gate_manifest=forged_manifest,
            expected_route_identity_universe_hash=route_identity_universe_hash(routes),
            expected_fold_response_manifest_hash=fold_response_manifest_hash(responses),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
            expected_pair_gate_manifest_hash=empty_manifest.manifest_hash,
        )


def test_all_positive_gn_pairs_fail_closed_even_with_first_order_allowlist() -> None:
    routes = _routes()
    zeros = {name: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for name in MODULES}
    responses = _fold_responses(routes, responses=zeros, first_order={name: (0.0, 0.01) for name in MODULES})
    cert = _build(routes, responses)

    assert cert.status == "reject"
    assert cert.failure == "no_gn_eligible_pair"
    assert cert.selected_pair is None
    assert all(pair.first_order_eligible for pair in cert.pair_universe)
    assert all(not pair.gn_eligible and pair.reject_reason == "gn_pair_surrogate_positive" for pair in cert.pair_universe)


def test_non_symmetric_pairs_and_serialization_hash_fixpoint() -> None:
    routes = _routes()
    responses = _fold_responses(routes)
    cert = _build(routes, responses)
    names = [pair.pair_modules for pair in cert.pair_universe]
    assert len(names) == len(set(names)) == 21
    assert not any((rhs, lhs) in set(names) for lhs, rhs in names)
    assert all(pair.pair_hash == gauss_newton_pair_hash(pair) for pair in cert.pair_universe)
    assert cert.certificate_hash == gauss_newton_selection_hash(cert)
    encoded = json.dumps(dataclasses.asdict(cert), sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["certificate_hash"] == cert.certificate_hash
