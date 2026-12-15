from __future__ import annotations

import dataclasses
import hashlib

import pytest
import torch

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    build_gauss_newton_pair_selection,
    build_pair_gate_manifest,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v13_suffix_jvp import (
    CLAIM_BOUNDARY,
    build_suffix_jvp_certificate,
    certificate_hash,
    default_toy_suffix_parameters,
    finite_difference_epsilon,
    manifest_hash_from_parts,
    tensor_to_rows,
    tensor_sha256,
    tensors_to_probability_rows,
    toy_model_hash,
    toy_suffix_forward,
    validate_suffix_jvp_certificate,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"suffix-jvp-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"suffix-jvp-fold-{index}".encode()).hexdigest() for index in range(3))
SOURCE_HASH = hashlib.sha256(b"suffix-jvp-test-source").hexdigest()


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hidden() -> torch.Tensor:
    return torch.tensor([[0.2, -0.1, 0.3, 0.5], [-0.4, 0.1, 0.0, 0.2]], dtype=torch.float64)


def _tangent(scale: float = 1.0) -> torch.Tensor:
    return scale * torch.tensor([[0.05, -0.02, 0.01, 0.04], [-0.03, 0.02, 0.06, -0.01]], dtype=torch.float64)


def _routes() -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(module_name=name, route_certificate_hash=_sha(f"route-{name}"), projected_step_hash=_sha(f"step-{name}"))
        for name in MODULES
    )


def _all_pairs() -> tuple[tuple[str, str], ...]:
    return tuple((lhs, rhs) for left, lhs in enumerate(MODULES) for rhs in MODULES[left + 1 :])


def test_epsilon_formula_is_finite_positive_and_scaled() -> None:
    small = finite_difference_epsilon(_hidden(), _tangent(1.0))
    smaller_tangent = finite_difference_epsilon(_hidden(), _tangent(0.5))

    assert 1e-7 <= small <= 1e-2
    assert smaller_tangent >= small


def test_toy_suffix_jvp_matches_finite_difference_and_hashes() -> None:
    params = default_toy_suffix_parameters()
    fn = lambda hidden: toy_suffix_forward(params, hidden)
    logits, response, cert = build_suffix_jvp_certificate(
        fn,
        primal_hidden=_hidden(),
        tangent=_tangent(),
        source_hash=SOURCE_HASH,
        model_hash=toy_model_hash(params),
    )

    assert logits.shape == response.shape == (2, 3)
    assert cert.status == "pass"
    assert cert.claim_boundary == CLAIM_BOUNDARY
    assert cert.jvp_calls == 2
    assert cert.forward_calls == 2
    assert cert.abs_error <= cert.audit_abs_error_threshold
    assert cert.relative_error <= cert.audit_rel_error_threshold
    assert cert.cosine >= cert.audit_cosine_min
    assert cert.certificate_hash == certificate_hash(cert)
    finite_difference = (
        fn(_hidden() + cert.finite_difference_epsilon * _tangent())
        - fn(_hidden() - cert.finite_difference_epsilon * _tangent())
    ) / (2.0 * cert.finite_difference_epsilon)
    validate_suffix_jvp_certificate(
        cert,
        expected_source_hash=SOURCE_HASH,
        expected_model_hash=toy_model_hash(params),
        expected_primal_hash=tensor_sha256(_hidden()),
        expected_tangent_hash=tensor_sha256(_tangent()),
        expected_logits_hash=tensor_sha256(logits),
        expected_response_hash=tensor_sha256(response),
        expected_finite_difference_hash=tensor_sha256(finite_difference),
    )
    assert cert.memory_bytes_approx == 464


def test_certificate_validator_rejects_resigned_identity_threshold_and_count_tampering() -> None:
    params = default_toy_suffix_parameters()
    fn = lambda hidden: toy_suffix_forward(params, hidden)
    logits, response, cert = build_suffix_jvp_certificate(
        fn,
        primal_hidden=_hidden(),
        tangent=_tangent(),
        source_hash=SOURCE_HASH,
        model_hash=toy_model_hash(params),
    )
    finite_difference = (
        fn(_hidden() + cert.finite_difference_epsilon * _tangent())
        - fn(_hidden() - cert.finite_difference_epsilon * _tangent())
    ) / (2.0 * cert.finite_difference_epsilon)
    expected = {
        "expected_source_hash": SOURCE_HASH,
        "expected_model_hash": toy_model_hash(params),
        "expected_primal_hash": tensor_sha256(_hidden()),
        "expected_tangent_hash": tensor_sha256(_tangent()),
        "expected_logits_hash": tensor_sha256(logits),
        "expected_response_hash": tensor_sha256(response),
        "expected_finite_difference_hash": tensor_sha256(finite_difference),
    }

    altered_identity = dataclasses.replace(cert, source_hash=_sha("altered-source"), certificate_hash="")
    altered_identity = dataclasses.replace(altered_identity, certificate_hash=certificate_hash(altered_identity))
    with pytest.raises(ValueError, match="source hash mismatch"):
        validate_suffix_jvp_certificate(altered_identity, **expected)

    loosened = dataclasses.replace(cert, audit_abs_error_threshold=1.0, certificate_hash="")
    loosened = dataclasses.replace(loosened, certificate_hash=certificate_hash(loosened))
    with pytest.raises(ValueError, match="threshold mismatch"):
        validate_suffix_jvp_certificate(loosened, **expected)

    changed_count = dataclasses.replace(cert, jvp_calls=1, certificate_hash="")
    changed_count = dataclasses.replace(changed_count, certificate_hash=certificate_hash(changed_count))
    with pytest.raises(ValueError, match="call-count"):
        validate_suffix_jvp_certificate(changed_count, **expected)


def test_rejects_nan_shape_and_nondeterminism() -> None:
    params = default_toy_suffix_parameters()
    fn = lambda hidden: toy_suffix_forward(params, hidden)
    with pytest.raises(ValueError, match="identical shapes"):
        build_suffix_jvp_certificate(fn, primal_hidden=_hidden(), tangent=torch.ones(1, 4), source_hash=SOURCE_HASH, model_hash=toy_model_hash(params))
    bad_hidden = _hidden().clone()
    bad_hidden[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        build_suffix_jvp_certificate(fn, primal_hidden=bad_hidden, tangent=_tangent(), source_hash=SOURCE_HASH, model_hash=toy_model_hash(params))

    calls = {"count": 0}

    def nondeterministic(hidden: torch.Tensor) -> torch.Tensor:
        calls["count"] += 1
        return hidden[:, :3] + float(calls["count"])

    with pytest.raises(ValueError, match="not deterministic"):
        build_suffix_jvp_certificate(nondeterministic, primal_hidden=_hidden(), tangent=_tangent(), source_hash=SOURCE_HASH, model_hash=_sha("nondet"))


def test_rejects_malformed_hash_and_nonmatrix_row_conversion() -> None:
    params = default_toy_suffix_parameters()
    fn = lambda hidden: toy_suffix_forward(params, hidden)
    with pytest.raises(ValueError, match="source_hash"):
        build_suffix_jvp_certificate(
            fn,
            primal_hidden=_hidden(),
            tangent=_tangent(),
            source_hash="not-a-hash",
            model_hash=toy_model_hash(params),
        )
    with pytest.raises(ValueError, match="rank-2"):
        tensors_to_probability_rows(torch.ones(2, 2, 3))
    with pytest.raises(ValueError, match="finite"):
        tensor_to_rows(torch.tensor([[float("nan")]]))


def test_hook_style_scalar_injection_toy_path() -> None:
    params = default_toy_suffix_parameters()
    hidden = _hidden()
    delta_z = torch.tensor([[0.01, -0.03, 0.02, 0.00], [0.04, 0.00, -0.02, 0.01]], dtype=torch.float64)
    fn = lambda injected_hidden: toy_suffix_forward(params, injected_hidden)
    _logits, _response, cert = build_suffix_jvp_certificate(
        fn,
        primal_hidden=hidden,
        tangent=delta_z,
        source_hash=manifest_hash_from_parts({"hook": "residual_stream_scalar_injection"}),
        model_hash=toy_model_hash(params),
    )

    assert cert.status == "pass"
    assert cert.abs_error <= cert.audit_abs_error_threshold


def _folds_from_responses(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    probability_rows: tuple[tuple[float, ...], ...],
    response_rows_by_module: dict[str, tuple[tuple[float, ...], ...]],
    terminal_by_module: dict[str, float],
) -> dict[str, tuple[FoldLogitResponse, ...]]:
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
                    probability_rows=probability_rows,
                    response_rows=response_rows_by_module[route.module_name],
                    reconstruction_first_order_delta=999.0,
                    terminal_first_order_delta=terminal_by_module[route.module_name],
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def test_suffix_jvp_responses_change_v13_gn_cross_pair_score() -> None:
    params = default_toy_suffix_parameters()
    fn = lambda hidden: toy_suffix_forward(params, hidden)
    logits, response_a, _cert_a = build_suffix_jvp_certificate(
        fn,
        primal_hidden=_hidden(),
        tangent=_tangent(1.0),
        source_hash=SOURCE_HASH,
        model_hash=toy_model_hash(params),
    )
    _logits, response_b, _cert_b = build_suffix_jvp_certificate(
        fn,
        primal_hidden=_hidden(),
        tangent=-_tangent(1.0),
        source_hash=SOURCE_HASH,
        model_hash=toy_model_hash(params),
    )
    probability_rows = tensors_to_probability_rows(logits)
    zero_rows = tuple(tuple(0.0 for _ in row) for row in probability_rows)
    routes = _routes()
    manifest = build_pair_gate_manifest(module_order=MODULES, eligible_pairs=_all_pairs(), source_manifest_hash=_sha("first-order-gate"))
    terminal = {name: -0.02 for name in MODULES}
    terminal.update({"m0": -0.01, "m1": -0.01})
    responses_with_cross = {name: zero_rows for name in MODULES}
    responses_with_cross["m0"] = tensor_to_rows(response_a)
    responses_with_cross["m1"] = tensor_to_rows(response_b)
    folds_cross = _folds_from_responses(
        routes,
        probability_rows=probability_rows,
        response_rows_by_module=responses_with_cross,
        terminal_by_module=terminal,
    )
    cert_cross = build_gauss_newton_pair_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds_cross,
        pair_gate_manifest=manifest,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds_cross),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=manifest.manifest_hash,
    )

    responses_without_cross = {**responses_with_cross, "m1": zero_rows}
    folds_no_cross = _folds_from_responses(
        routes,
        probability_rows=probability_rows,
        response_rows_by_module=responses_without_cross,
        terminal_by_module=terminal,
    )
    cert_no_cross = build_gauss_newton_pair_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds_no_cross,
        pair_gate_manifest=manifest,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds_no_cross),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=manifest.manifest_hash,
    )
    pair_cross = next(pair for pair in cert_cross.pair_universe if pair.pair_modules == ("m0", "m1"))
    pair_no_cross = next(pair for pair in cert_no_cross.pair_universe if pair.pair_modules == ("m0", "m1"))

    assert pair_cross.mean_gn_surrogate != pair_no_cross.mean_gn_surrogate
    assert pair_cross.fold_scores[0].cross_bilinear < 0
