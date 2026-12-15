import itertools

import pytest

from research_propagation.root_lattice_code_transport import (
    TransportCandidate,
    conditional_marginal,
    fold_objectives,
    greedy_transport_selection,
    objective_value,
    reliability_weight,
    validate_transport_candidate,
    validate_transport_candidates,
    verify_bf16_actual_delta_exact_zero,
)


def cand(
    id_,
    *,
    row=0,
    group=0,
    cols=(0, 1),
    directions=(1, -1),
    conflict_keys=(),
    linear=(-1.0,),
    features=((0.0,),),
):
    return TransportCandidate(
        id=id_,
        coord_a=("m", row, group, cols[0]),
        coord_b=("m", row, group, cols[1]),
        direction_a=directions[0],
        direction_b=directions[1],
        conflict_keys=tuple(conflict_keys),
        fold_linear=tuple(linear),
        fold_lowrank_features=tuple(tuple(row) for row in features),
    )


def test_transport_candidate_round_trips_json_serializable_dict():
    candidate = cand(
        "a",
        row=2,
        group=3,
        cols=(4, 5),
        conflict_keys=("coord:m:2:3:4",),
        linear=(-1.0, 2.0),
        features=((0.5, -0.25), (1.0, 2.0)),
    )
    payload = candidate.to_dict()
    assert payload == {
        "id": "a",
        "coord_a": ["m", 2, 3, 4],
        "coord_b": ["m", 2, 3, 5],
        "direction_a": 1,
        "direction_b": -1,
        "conflict_keys": ["coord:m:2:3:4"],
        "fold_linear": [-1.0, 2.0],
        "fold_lowrank_features": [[0.5, -0.25], [1.0, 2.0]],
    }
    assert TransportCandidate.from_dict(payload) == candidate


def test_fold_objective_and_conditional_marginal_match_manual_algebra():
    a = cand("a", linear=(-3.0, -1.0), features=((1.0, 2.0), (0.5, 0.0)))
    b = cand("b", cols=(2, 3), linear=(-2.0, 4.0), features=((3.0, -1.0), (1.5, 2.0)))
    # R=2. Fold 0: -5 + ||(4, 1)||^2/4 = -.75.
    # Fold 1: 3 + ||(2, 2)||^2/4 = 5.
    assert fold_objectives([a, b]) == pytest.approx([-0.75, 5.0])
    assert objective_value([a, b]) == pytest.approx(5.0)
    # Fold 0 marginal for b after a:
    # linear -2 + 2 * dot((1,2),(3,-1)) + ||(3,-1)||^2 = -2 + 2 + 10.
    # Fold 1: 4 + 2 * dot((.5,0),(1.5,2)) + ||(1.5,2)||^2 = 11.75.
    assert conditional_marginal([a], b, mode="interaction") == pytest.approx([1.0, 5.9375])
    assert conditional_marginal([a], b, mode="diagonal") == pytest.approx([0.5, 5.5625])
    assert conditional_marginal([a], b, mode="linear") == pytest.approx([-2.0, 4.0])


def test_shrinkage_objective_matches_preregistered_hand_calculation():
    a = cand("a", linear=(1.0,), features=((1.0, 2.0),))
    b = cand("b", cols=(2, 3), linear=(2.0,), features=((3.0, 4.0),))
    c = cand("c", cols=(4, 5), linear=(3.0,), features=((-1.0, 1.0),))
    # R=2, sum g = 6, diagonal = (5 + 25 + 2) / (2R) = 8.
    # Pair dots are 11, 1, 1, so alpha/R * offdiag = 0.5/2 * 13 = 3.25.
    assert fold_objectives([a, b, c], alpha=0.5) == pytest.approx([17.25])
    assert objective_value([a, b, c], alpha=0.5) == pytest.approx(17.25)
    # Adding c after {a,b}: g_c + ||c||^2/(2R) + alpha/R * (<a,c> + <b,c>).
    assert conditional_marginal([a, b], c, mode="shrinkage", alpha=0.5) == pytest.approx([3.0 + 0.5 + 0.5])


def test_shrinkage_endpoints_equal_diagonal_and_interaction_objectives_and_greedy():
    pool = [
        cand("bridge", cols=(0, 1), linear=(-1.0,), features=((10.0,),)),
        cand("cancel", cols=(2, 3), linear=(-1.0,), features=((-10.0,),)),
        cand("small", cols=(4, 5), linear=(-50.0,), features=((2.0,),)),
    ]
    assert fold_objectives(pool, alpha=0.0) == pytest.approx([50.0])
    assert fold_objectives(pool, alpha=1.0) == pytest.approx([-50.0])
    assert conditional_marginal([pool[0]], pool[1], mode="shrinkage", alpha=0.0) == pytest.approx(
        conditional_marginal([pool[0]], pool[1], mode="diagonal")
    )
    assert conditional_marginal([pool[0]], pool[1], mode="shrinkage", alpha=1.0) == pytest.approx(
        conditional_marginal([pool[0]], pool[1], mode="interaction")
    )
    diagonal = greedy_transport_selection(pool, budget=2, mode="diagonal")
    alpha_zero = greedy_transport_selection(pool, budget=2, mode="shrinkage", alpha=0.0)
    interaction = greedy_transport_selection(pool, budget=2, mode="interaction")
    alpha_one = greedy_transport_selection(pool, budget=2, mode="shrinkage", alpha=1.0)
    assert alpha_zero["selected_ids"] == diagonal["selected_ids"]
    assert alpha_zero["fold_objectives"] == pytest.approx(diagonal["fold_objectives"])
    assert alpha_one["selected_ids"] == interaction["selected_ids"]
    assert alpha_one["fold_objectives"] == pytest.approx(interaction["fold_objectives"])


def test_shrinkage_alpha_bounds_and_linear_interpolation_between_endpoints():
    a = cand("a", linear=(0.0,), features=((2.0,),))
    b = cand("b", cols=(2, 3), linear=(0.0,), features=((-3.0,),))
    q0 = fold_objectives([a, b], alpha=0.0)[0]
    q1 = fold_objectives([a, b], alpha=1.0)[0]
    q_mid = fold_objectives([a, b], alpha=0.25)[0]
    assert q_mid == pytest.approx(q0 + 0.25 * (q1 - q0))
    assert min(q0, q1) <= q_mid <= max(q0, q1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fold_objectives([a], alpha=-0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        objective_value([a], alpha=1.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        conditional_marginal([], a, mode="shrinkage", alpha=float("nan"))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        greedy_transport_selection([a], budget=1, mode="shrinkage", alpha=2.0)


def test_interaction_greedy_step_matches_exhaustive_single_step_minimax():
    selected = [cand("aa_base", cols=(8, 9), linear=(-4.0, -4.0), features=((2.0,), (-1.0,)))]
    pool = [
        cand("a", cols=(0, 1), linear=(-2.0, -2.0), features=((-3.0,), (4.0,))),
        cand("b", cols=(2, 3), linear=(-1.0, -3.0), features=((1.0,), (0.5,))),
        cand("c", cols=(4, 5), linear=(-5.0, 1.0), features=((0.0,), (0.0,))),
    ]
    exhaustive = min((max(fold_objectives([*selected, item])), item.id) for item in pool)
    result = greedy_transport_selection([*selected, *pool], budget=2, mode="interaction")
    assert result["selected_ids"][0] == "aa_base"
    assert result["selected_ids"][1] == exhaustive[1]
    assert result["steps"][1]["robust_objective"] == pytest.approx(exhaustive[0])


def test_interaction_and_diagonal_can_choose_different_combination_with_cross_terms():
    bridge = cand("bridge", cols=(0, 1), linear=(-1.0,), features=((10.0,),))
    cancels_bridge = cand("cancel", cols=(2, 3), linear=(-1.0,), features=((-10.0,),))
    diagonal_favorite = cand("small", cols=(4, 5), linear=(-50.0,), features=((2.0,),))
    pool = [bridge, cancels_bridge, diagonal_favorite]
    interaction = greedy_transport_selection(pool, budget=2, mode="interaction")
    diagonal = greedy_transport_selection(pool, budget=2, mode="diagonal")
    assert interaction["selected_ids"] == ["small", "cancel"]
    assert diagonal["selected_ids"] == ["small", "bridge"]
    assert interaction["fold_objectives"][0] < diagonal["fold_objectives"][0]


def test_greedy_is_deterministic_and_reports_full_objectives_for_linear_mode():
    pool = [
        cand("b", cols=(2, 3), linear=(-1.0, -1.0), features=((3.0,), (0.0,))),
        cand("a", cols=(4, 5), linear=(-1.0, -1.0), features=((0.0,), (3.0,))),
    ]
    first = greedy_transport_selection(pool, budget=1, mode="linear")
    second = greedy_transport_selection(list(reversed(pool)), budget=1, mode="linear")
    assert first["selected_ids"] == second["selected_ids"] == ["a"]
    assert first["steps"][0]["predicted_marginal"] == [-1.0, -1.0]
    assert first["steps"][0]["fold_objectives"] == pytest.approx([-1.0, 3.5])


def test_shrinkage_greedy_is_deterministic_under_alpha_and_reports_alpha():
    pool = [
        cand("b", cols=(2, 3), linear=(-2.0, -1.0), features=((2.0,), (-1.0,))),
        cand("a", cols=(4, 5), linear=(-2.0, -1.0), features=((-2.0,), (1.0,))),
        cand("c", cols=(6, 7), linear=(-1.0, -3.0), features=((0.0,), (2.0,))),
    ]
    first = greedy_transport_selection(pool, budget=2, mode="shrinkage", alpha=0.25)
    second = greedy_transport_selection(list(reversed(pool)), budget=2, mode="shrinkage", alpha=0.25)
    assert first["selected_ids"] == second["selected_ids"]
    assert first["fold_objectives"] == pytest.approx(second["fold_objectives"])
    assert [step["id"] for step in first["steps"]] == [step["id"] for step in second["steps"]]
    for left, right in zip(first["steps"], second["steps"]):
        assert left["predicted_marginal"] == pytest.approx(right["predicted_marginal"])
        assert left["fold_objectives"] == pytest.approx(right["fold_objectives"])
        assert left["robust_objective"] == pytest.approx(right["robust_objective"])
    assert first["alpha"] == pytest.approx(0.25)


def test_reliability_policy_disagreement_falls_back_to_diagonal_marginal():
    selected = [cand("base", linear=(0.0, 0.0), features=((1.0,), (1.0,)))]
    candidate = cand("candidate", cols=(2, 3), linear=(0.0, 0.0), features=((1.0,), (-1.0,)))
    assert reliability_weight([1.0, -1.0]) == pytest.approx(0.0)
    assert conditional_marginal(selected, candidate, mode="reliability") == pytest.approx(
        conditional_marginal(selected, candidate, mode="diagonal")
    )


def test_reliability_policy_identical_folds_matches_full_interaction_marginal():
    selected = [cand("base", linear=(0.0, 0.0), features=((2.0,), (2.0,)))]
    candidate = cand("candidate", cols=(2, 3), linear=(1.0, 1.0), features=((3.0,), (3.0,)))
    assert reliability_weight([6.0, 6.0]) == pytest.approx(1.0)
    assert conditional_marginal(selected, candidate, mode="reliability") == pytest.approx(
        conditional_marginal(selected, candidate, mode="interaction")
    )


def test_reliability_policy_intermediate_weight_and_step_record_are_hand_computable():
    base = cand("aa_base", linear=(-10.0, -10.0), features=((3.0,), (1.0,)))
    candidate = cand("candidate", cols=(2, 3), linear=(0.0, 0.0), features=((1.0,), (1.0,)))
    # c=(3,1), mu=2, SE proxy=1, w=4/(4+1)=0.8.
    assert reliability_weight([3.0, 1.0]) == pytest.approx(0.8)
    assert conditional_marginal([base], candidate, mode="reliability") == pytest.approx([2.9, 1.3])
    result = greedy_transport_selection([base, candidate], budget=2, mode="reliability")
    assert result["selected_ids"] == ["aa_base", "candidate"]
    assert result["steps"][1]["cross_terms"] == pytest.approx([3.0, 1.0])
    assert result["steps"][1]["reliability_weight"] == pytest.approx(0.8)
    assert result["steps"][1]["predicted_marginal"] == pytest.approx([2.9, 1.3])


def test_reliability_greedy_is_deterministic_with_conflicts_and_two_folds():
    pool = [
        cand("b", cols=(2, 3), linear=(-2.0, -1.0), features=((2.0,), (-1.0,))),
        cand("a", cols=(4, 5), linear=(-2.0, -1.0), features=((-2.0,), (1.0,))),
        cand("c", cols=(6, 7), linear=(-1.0, -3.0), features=((0.0,), (2.0,))),
    ]
    first = greedy_transport_selection(pool, budget=2, mode="reliability")
    second = greedy_transport_selection(list(reversed(pool)), budget=2, mode="reliability")
    assert first["selected_ids"] == second["selected_ids"]
    for left, right in zip(first["steps"], second["steps"]):
        assert left["cross_terms"] == pytest.approx(right["cross_terms"])
        assert left["reliability_weight"] == pytest.approx(right["reliability_weight"])
        assert left["predicted_marginal"] == pytest.approx(right["predicted_marginal"])
    one_fold = [cand("one", linear=(-1.0,), features=((0.0,),))]
    with pytest.raises(ValueError, match="two folds"):
        greedy_transport_selection(one_fold, budget=1, mode="reliability")


def test_conflicts_and_budget_limit_selection():
    pool = [
        cand("a", cols=(0, 1), conflict_keys=("shared",), linear=(-5.0,), features=((0.0,),)),
        cand("b", cols=(2, 3), conflict_keys=("shared",), linear=(-4.0,), features=((0.0,),)),
        cand("c", row=1, cols=(0, 1), linear=(-3.0,), features=((0.0,),)),
    ]
    by_key = greedy_transport_selection(pool, budget=3, mode="interaction")
    assert by_key["selected_ids"] == ["a", "c"]
    assert by_key["exhausted_budget"] is False

    same_row = [
        cand("a", cols=(0, 1), linear=(-5.0,), features=((0.0,),)),
        cand("b", cols=(2, 3), linear=(-4.0,), features=((0.0,),)),
        cand("c", row=1, cols=(0, 1), linear=(-3.0,), features=((0.0,),)),
    ]
    row_conflict = greedy_transport_selection(same_row, budget=3, mode="interaction", row_conflict=True)
    assert row_conflict["selected_ids"] == ["a", "c"]

    coordinate_conflict = [
        cand("a", cols=(0, 1), linear=(-5.0,), features=((0.0,),)),
        cand("b", cols=(1, 2), linear=(-4.0,), features=((0.0,),)),
    ]
    result = greedy_transport_selection(coordinate_conflict, budget=2, mode="interaction")
    assert result["selected_ids"] == ["a"]


def test_validation_rejects_invariant_failures():
    with pytest.raises(ValueError, match="unit ±1"):
        validate_transport_candidate(cand("bad", directions=(2, -1)))
    with pytest.raises(ValueError, match="integer code sum"):
        validate_transport_candidate(cand("bad", directions=(1, 1)))
    with pytest.raises(ValueError, match="same row"):
        validate_transport_candidate(
            TransportCandidate("bad", ("m", 0, 0, 1), ("m", 1, 0, 2), 1, -1, (), (-1.0,), ((0.0,),))
        )
    with pytest.raises(ValueError, match="same group"):
        validate_transport_candidate(
            TransportCandidate("bad", ("m", 0, 0, 1), ("m", 0, 1, 2), 1, -1, (), (-1.0,), ((0.0,),))
        )
    with pytest.raises(ValueError, match="distinct"):
        validate_transport_candidate(
            TransportCandidate("bad", ("m", 0, 0, 1), ("m", 0, 0, 1), 1, -1, (), (-1.0,), ((0.0,),))
        )
    with pytest.raises(ValueError, match="finite"):
        validate_transport_candidate(cand("bad", linear=(float("nan"),)))
    with pytest.raises(ValueError, match="box legality"):
        validate_transport_candidate(
            cand("bad", directions=(-1, 1)),
            code_values={("m", 0, 0, 0): 0, ("m", 0, 0, 1): 4},
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_transport_candidates([cand("dup"), cand("dup", cols=(2, 3))])
    with pytest.raises(ValueError, match="fold count"):
        validate_transport_candidates([cand("a"), cand("b", cols=(2, 3), linear=(-1.0, -2.0), features=((0.0,), (0.0,)))])


def test_bf16_actual_delta_exact_zero_interface_for_builtin_cpu_values():
    assert verify_bf16_actual_delta_exact_zero([1.0, 1.0001], [1.0, 1.0002])["exact_zero"] is True
    assert verify_bf16_actual_delta_exact_zero([1.0], [1.01])["exact_zero"] is False


def test_budget_two_interaction_matches_exhaustive_feasible_minimax_for_tiny_pool():
    pool = [
        cand("a", cols=(0, 1), linear=(-20.0,), features=((3.0,),)),
        cand("b", cols=(2, 3), linear=(-3.0,), features=((-3.0,),)),
        cand("c", cols=(4, 5), linear=(-5.0,), features=((0.0,),)),
    ]
    result = greedy_transport_selection(pool, budget=2, mode="interaction")
    exhaustive_pairs = {
        tuple(item.id for item in pair): objective_value(list(pair))
        for pair in itertools.combinations(sorted(pool, key=lambda item: item.id), 2)
    }
    assert tuple(result["selected_ids"]) == min(exhaustive_pairs, key=lambda ids: (exhaustive_pairs[ids], ids))
    assert result["robust_objective"] == pytest.approx(min(exhaustive_pairs.values()))
