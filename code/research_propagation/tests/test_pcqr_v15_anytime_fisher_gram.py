from __future__ import annotations

import dataclasses
import hashlib
import math

import numpy as np
import pytest

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    ce_logit_hessian_bilinear,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v15_anytime_fisher_gram import (
    CLAIM_BOUNDARY,
    FeasibleSet,
    anytime_certificate_hash,
    build_anytime_fisher_gram_selection,
    checkpoint_certificate_hash,
    deterministic_gaussian_probe,
    exact_set_quadratic,
    feasible_family_hash,
    fisher_cotangent_rows,
    module_projection_vector,
    probe_stream_hash,
    set_certificate_hash,
    stream_fisher_grams,
    validate_anytime_fisher_gram_selection,
)


MODULES = ("m0", "m1", "m2", "m3")
CONSTRUCTION_ID = hashlib.sha256(b"v15-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v15-fold-{index}".encode()).hexdigest() for index in range(3))
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5), (0.25, 0.25, 0.50))
SEED = 202615
DELTA = 0.05


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _routes(modules: tuple[str, ...] = MODULES) -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(module_name=name, route_certificate_hash=_sha(f"route-{name}"), projected_step_hash=_sha(f"step-{name}"))
        for name in modules
    )


def _zero_rows() -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(0.0 for _ in row) for row in PROB_ROWS)


def _base_responses() -> dict[str, tuple[tuple[float, ...], ...]]:
    return {
        "m0": ((1.0, 0.0, -1.0), (0.6, 0.1, -0.7), (0.5, -0.2, -0.3)),
        "m1": ((-0.8, 0.1, 0.7), (-0.5, 0.0, 0.5), (-0.4, 0.2, 0.2)),
        "m2": ((0.0, 1.0, -1.0), (0.2, 0.3, -0.5), (0.4, 0.0, -0.4)),
        "m3": ((0.4, -0.3, -0.1), (0.1, -0.2, 0.1), (0.3, -0.1, -0.2)),
    }


def _folds(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    responses: dict[str, tuple[tuple[float, ...], ...]] | None = None,
    terminals: dict[str, float] | None = None,
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    responses = {route.module_name: _zero_rows() for route in routes} if responses is None else responses
    terminals = {route.module_name: -1.0 for route in routes} if terminals is None else terminals
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        out[route.module_name] = tuple(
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
            for fold in range(3)
        )
    return out


def _build(
    routes: tuple[ModuleRouteIdentity, ...],
    folds: dict[str, tuple[FoldLogitResponse, ...]],
    feasible_sets: tuple[FeasibleSet, ...],
    *,
    checkpoints: tuple[int, ...] = (8192,),
    include_exact: bool = False,
):
    return build_anytime_fisher_gram_selection(
        module_order=tuple(route.module_name for route in routes),
        routes=routes,
        fold_responses=folds,
        feasible_sets=feasible_sets,
        checkpoints=checkpoints,
        delta=DELTA,
        probe_seed=SEED,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_feasible_family_hash=feasible_family_hash(feasible_sets),
        expected_probe_stream_hash=probe_stream_hash(
            seed=SEED,
            fold_count=3,
            max_probe_count=checkpoints[-1],
            token_count=len(PROB_ROWS),
            vocab_size=len(PROB_ROWS[0]),
        ),
        include_exact_quadratic=include_exact,
    )


def _validate(cert, routes, folds, feasible_sets) -> None:
    validate_anytime_fisher_gram_selection(
        cert,
        module_order=tuple(route.module_name for route in routes),
        routes=routes,
        fold_responses=folds,
        feasible_sets=feasible_sets,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )


def test_streaming_gram_matches_batch_direct_projection() -> None:
    routes = _routes()
    folds = _folds(routes, responses=_base_responses())
    probabilities = {}
    responses = {}
    for fold in range(3):
        probabilities[fold] = np.asarray(PROB_ROWS, dtype=np.float64)
        responses[fold] = {name: np.asarray(folds[name][fold].response_rows, dtype=np.float64) for name in MODULES}
    snapshots = stream_fisher_grams(
        module_order=MODULES,
        fold_probability_rows=probabilities,
        fold_response_rows=responses,
        seed=SEED,
        checkpoints=(32,),
    )

    direct = {fold: np.zeros((len(MODULES), len(MODULES)), dtype=np.float64) for fold in range(3)}
    for probe_index in range(1, 33):
        for fold in range(3):
            probe = deterministic_gaussian_probe(
                seed=SEED,
                fold_index=fold,
                probe_index=probe_index,
                token_count=len(PROB_ROWS),
                vocab_size=len(PROB_ROWS[0]),
            )
            cot = fisher_cotangent_rows(probabilities[fold], probe)
            projection = np.asarray(
                [np.sum(cot * responses[fold][name]) / math.sqrt(len(PROB_ROWS)) for name in MODULES],
                dtype=np.float64,
            )
            direct[fold] += np.outer(projection, projection)
            np.testing.assert_allclose(
                projection,
                module_projection_vector(probabilities[fold], responses[fold], MODULES, probe),
                rtol=0.0,
                atol=0.0,
            )
    for fold in range(3):
        np.testing.assert_allclose(snapshots[32][fold], direct[fold], rtol=0.0, atol=0.0)


def test_uniform_interval_covers_all_k3_exact_sets_nonzero_fixture() -> None:
    routes = _routes()
    folds = _folds(routes, responses=_base_responses(), terminals={name: -100.0 for name in MODULES})
    feasible_sets = (
        FeasibleSet("a", (1.0, 0.0, 0.0, 0.0)),
        FeasibleSet("b", (0.0, 1.0, 1.0, 0.0)),
        FeasibleSet("c", (0.5, -0.25, 0.75, 1.0)),
    )
    cert = _build(routes, folds, feasible_sets, checkpoints=(32768,), include_exact=True)

    assert cert.claim_boundary == CLAIM_BOUNDARY
    checkpoint = cert.checkpoint_certificates[-1]
    assert checkpoint.eta < 0.04
    exact_values = []
    for set_cert in checkpoint.set_certificates:
        for score in set_cert.fold_scores:
            assert score.exact_quadratic is not None
            assert score.exact_quadratic > 0.0
            exact_values.append(score.exact_quadratic)
            assert score.q_ci_lower <= score.exact_quadratic <= score.q_ci_upper
    assert len(exact_values) == 9
    _validate(cert, routes, folds, feasible_sets)


def test_interaction_changes_k3_selection_vs_additive_self_energy_control() -> None:
    routes = _routes()
    base = _base_responses()
    opposite = tuple(tuple(-value for value in row) for row in base["m0"])
    responses = {"m0": base["m0"], "m1": opposite, "m2": _zero_rows(), "m3": _zero_rows()}
    terminals = {"m0": -0.70, "m1": 0.0, "m2": -0.20, "m3": 0.0}
    folds = _folds(routes, responses=responses, terminals=terminals)
    feasible_sets = (
        FeasibleSet("canceling_trio", (1.0, 1.0, 1.0, 0.0)),
        FeasibleSet("m0_m1_m3", (1.0, 1.0, 0.0, 1.0)),
        FeasibleSet("m0_m2_m3", (1.0, 0.0, 1.0, 1.0)),
        FeasibleSet("m1_m2_m3", (0.0, 1.0, 1.0, 1.0)),
    )
    cert = _build(routes, folds, feasible_sets, checkpoints=(32768,), include_exact=True)

    assert cert.status == "selected"
    assert cert.selected_set_id == "canceling_trio"
    self_energy = {
        name: 0.5 * ce_logit_hessian_bilinear(PROB_ROWS, responses[name], responses[name])
        for name in MODULES
    }
    additive_scores = {
        item.set_id: sum(
            weight * (terminals[name] + self_energy[name])
            for weight, name in zip(item.weights, MODULES, strict=True)
        )
        for item in feasible_sets
    }
    assert min(additive_scores, key=lambda key: additive_scores[key]) == "m0_m2_m3"


def test_separated_early_stop_vs_ambiguous_max_inconclusive() -> None:
    routes = _routes()
    feasible_sets = (
        FeasibleSet("best", (1.0, 0.0, 0.0, 0.0)),
        FeasibleSet("mid", (0.0, 1.0, 0.0, 0.0)),
        FeasibleSet("last", (0.0, 0.0, 1.0, 0.0)),
    )
    separated_folds = _folds(routes, terminals={"m0": -10.0, "m1": -1.0, "m2": -0.5, "m3": 0.0})
    separated = _build(routes, separated_folds, feasible_sets, checkpoints=(64, 128, 256))
    assert separated.status == "selected"
    assert separated.selected_set_id == "best"
    assert separated.stop_probe_count == 64
    assert len(separated.checkpoint_certificates) == 1
    assert separated.generated_probe_tensors == 64 * 3

    ambiguous_folds = _folds(routes, terminals={"m0": -1.0, "m1": -1.0, "m2": -1.0, "m3": 0.0})
    ambiguous = _build(routes, ambiguous_folds, feasible_sets, checkpoints=(64, 128, 256))
    assert ambiguous.status == "inconclusive"
    assert ambiguous.failure == "max_checkpoint_inconclusive"
    assert ambiguous.stop_probe_count == 256
    assert ambiguous.generated_probe_tensors == 256 * 3
    assert ambiguous.checkpoint_certificates[-1].failure == "winner_ci_overlaps_competitor"


def test_uncertified_early_safety_does_not_prematurely_reject() -> None:
    routes = _routes()
    folds = _folds(routes, responses=_base_responses(), terminals={name: -1.0 for name in MODULES})
    feasible_sets = (
        FeasibleSet("a", (1.0, 0.0, 0.0, 0.0)),
        FeasibleSet("b", (0.0, 1.0, 0.0, 0.0)),
    )
    cert = _build(routes, folds, feasible_sets, checkpoints=(16, 32768))
    assert cert.checkpoint_certificates[0].status == "inconclusive"
    assert cert.checkpoint_certificates[0].failure == "eta_ge_one"
    assert cert.stop_probe_count == 32768


def test_all_positive_reject() -> None:
    routes = _routes()
    feasible_sets = (
        FeasibleSet("a", (1.0, 0.0, 0.0, 0.0)),
        FeasibleSet("b", (0.0, 1.0, 0.0, 0.0)),
        FeasibleSet("c", (0.0, 0.0, 1.0, 0.0)),
    )
    folds = _folds(routes, terminals={name: 1.0 for name in MODULES})
    cert = _build(routes, folds, feasible_sets, checkpoints=(64,))
    assert cert.status == "reject"
    assert cert.failure == "all_sets_certified_unsafe"
    assert all(not set_cert.fold_complete_surrogate_ucb_le_zero for set_cert in cert.checkpoint_certificates[-1].set_certificates)


def _combination_family(modules: int, choose: int) -> tuple[FeasibleSet, ...]:
    import itertools

    out = []
    for combo in itertools.combinations(range(modules), choose):
        weights = [0.0] * modules
        for index in combo:
            weights[index] = 1.0
        out.append(FeasibleSet("+".join(str(index) for index in combo), tuple(weights)))
    return tuple(out)


def test_family_35_to_84_does_not_enter_confidence_formula() -> None:
    modules = tuple(f"x{index}" for index in range(9))
    routes = _routes(modules)
    folds = _folds(routes)
    family_35 = _combination_family(7, 3)
    family_84 = _combination_family(9, 3)

    cert_35 = build_anytime_fisher_gram_selection(
        module_order=modules[:7],
        routes=routes[:7],
        fold_responses={name: folds[name] for name in modules[:7]},
        feasible_sets=family_35,
        checkpoints=(1024,),
        delta=DELTA,
        probe_seed=SEED,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes[:7]),
        expected_fold_response_manifest_hash=fold_response_manifest_hash({name: folds[name] for name in modules[:7]}),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )
    cert_84 = build_anytime_fisher_gram_selection(
        module_order=modules,
        routes=routes,
        fold_responses=folds,
        feasible_sets=family_84,
        checkpoints=(1024,),
        delta=DELTA,
        probe_seed=SEED,
        expected_route_identity_universe_hash=route_identity_universe_hash(routes),
        expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )

    eta_35 = cert_35.checkpoint_certificates[0].eta
    eta_84 = cert_84.checkpoint_certificates[0].eta
    assert cert_35.feasible_set_count == 35
    assert cert_84.feasible_set_count == 84
    assert cert_35.checkpoint_certificates[0].alpha_spend == cert_84.checkpoint_certificates[0].alpha_spend
    assert eta_35 != eta_84
    assert eta_35 == pytest.approx((math.sqrt(7.0) + math.sqrt(2.0 * math.log(2.0 * 3.0 / DELTA * 2.0))) / math.sqrt(1024.0))
    assert eta_84 == pytest.approx((math.sqrt(9.0) + math.sqrt(2.0 * math.log(2.0 * 3.0 / DELTA * 2.0))) / math.sqrt(1024.0))


def test_memory_fields_prove_no_probe_bank_or_candidate_materialization() -> None:
    routes = _routes()
    folds = _folds(routes, terminals={name: -1.0 for name in MODULES})
    feasible_sets = (FeasibleSet("a", (1.0, 0.0, 0.0, 0.0)),)
    cert = _build(routes, folds, feasible_sets, checkpoints=(64,))

    assert cert.gram_state_bytes == 3 * len(MODULES) * len(MODULES) * 8
    assert cert.peak_probe_bytes == len(PROB_ROWS) * len(PROB_ROWS[0]) * 8
    assert cert.candidate_materialization_calls == 0
    assert cert.candidate_checkpoint_bytes == 0
    assert cert.generated_probe_tensors == cert.stop_probe_count * 3
    assert cert.generated_probe_scalar_values == cert.generated_probe_tensors * len(PROB_ROWS) * len(PROB_ROWS[0])
    assert cert.gram_state_bytes < 3 * 64 * len(PROB_ROWS) * len(PROB_ROWS[0]) * 8


def test_tamper_checkpoint_delta_stream_hash_and_rebuild_attacks_fail() -> None:
    routes = _routes()
    folds = _folds(routes, responses=_base_responses(), terminals={name: -100.0 for name in MODULES})
    feasible_sets = (
        FeasibleSet("a", (1.0, 0.0, 0.0, 0.0)),
        FeasibleSet("b", (0.0, 1.0, 0.0, 0.0)),
    )
    cert = _build(routes, folds, feasible_sets, checkpoints=(4096,))
    _validate(cert, routes, folds, feasible_sets)

    with pytest.raises(ValueError, match="probe stream hash"):
        build_anytime_fisher_gram_selection(
            module_order=MODULES,
            routes=routes,
            fold_responses=folds,
            feasible_sets=feasible_sets,
            checkpoints=(4096,),
            delta=DELTA,
            probe_seed=SEED,
            expected_route_identity_universe_hash=route_identity_universe_hash(routes),
            expected_fold_response_manifest_hash=fold_response_manifest_hash(folds),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
            expected_probe_stream_hash="0" * 64,
        )

    changed_checkpoint = dataclasses.replace(cert, checkpoints=(2048,), certificate_hash="")
    changed_checkpoint = dataclasses.replace(changed_checkpoint, certificate_hash=anytime_certificate_hash(changed_checkpoint))
    with pytest.raises(ValueError, match="differs|probe stream hash"):
        _validate(changed_checkpoint, routes, folds, feasible_sets)

    changed_delta = dataclasses.replace(cert, delta=0.10, certificate_hash="")
    changed_delta = dataclasses.replace(changed_delta, certificate_hash=anytime_certificate_hash(changed_delta))
    with pytest.raises(ValueError, match="differs"):
        _validate(changed_delta, routes, folds, feasible_sets)

    first_checkpoint = cert.checkpoint_certificates[0]
    first_set = first_checkpoint.set_certificates[0]
    changed_score = dataclasses.replace(first_set.fold_scores[0], q_ci_upper=999.0)
    unsigned_set = dataclasses.replace(first_set, fold_scores=(changed_score, *first_set.fold_scores[1:]), set_hash="")
    changed_set = dataclasses.replace(unsigned_set, set_hash=set_certificate_hash(unsigned_set))
    changed_checkpoint_obj = dataclasses.replace(
        first_checkpoint,
        set_certificates=(changed_set, *first_checkpoint.set_certificates[1:]),
        checkpoint_hash="",
    )
    changed_checkpoint_obj = dataclasses.replace(
        changed_checkpoint_obj,
        checkpoint_hash=checkpoint_certificate_hash(changed_checkpoint_obj),
    )
    tampered = dataclasses.replace(cert, checkpoint_certificates=(changed_checkpoint_obj,), certificate_hash="")
    tampered = dataclasses.replace(tampered, certificate_hash=anytime_certificate_hash(tampered))
    with pytest.raises(ValueError, match="differs"):
        _validate(tampered, routes, folds, feasible_sets)

    scaled = dict(_base_responses())
    scaled["m0"] = tuple(tuple(1.5 * value for value in row) for row in scaled["m0"])
    scaled_folds = _folds(routes, responses=scaled, terminals={name: -100.0 for name in MODULES})
    with pytest.raises(ValueError, match="differs|manifest"):
        validate_anytime_fisher_gram_selection(
            cert,
            module_order=MODULES,
            routes=routes,
            fold_responses=scaled_folds,
            feasible_sets=feasible_sets,
            expected_route_identity_universe_hash=route_identity_universe_hash(routes),
            expected_fold_response_manifest_hash=fold_response_manifest_hash(scaled_folds),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
        )


def test_exact_set_quadratic_helper_nonzero() -> None:
    rows = _base_responses()
    value = exact_set_quadratic(PROB_ROWS, rows, (1.0, -0.5, 0.25, 0.0), MODULES)
    assert value > 0.0


def test_mismatched_fold_token_shapes_fail_explicitly() -> None:
    routes = _routes()
    base = _base_responses()
    folds: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows = []
        for fold in range(3):
            probabilities = PROB_ROWS[:2] if fold == 1 else PROB_ROWS
            response_rows = base[route.module_name][:2] if fold == 1 else base[route.module_name]
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold],
                    probability_rows=probabilities,
                    response_rows=response_rows,
                    reconstruction_first_order_delta=0.0,
                    terminal_first_order_delta=-1.0,
                )
            )
        folds[route.module_name] = tuple(rows)
    feasible_sets = (FeasibleSet("a", (1.0, 0.0, 0.0, 0.0)),)
    with pytest.raises(ValueError, match="all folds must have identical token and vocabulary shapes"):
        _build(routes, folds, feasible_sets, checkpoints=(64,))
