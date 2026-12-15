from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.foldwise_activation_position_overlap import FAPOSelectionResult, FAPOSwapRecord
from research_propagation.gate_fapo_construction_selection import gate_fapo_construction_selection, roots_canonical_sha256, roots_sha256


def root(name: str, *, q: tuple[float, float] = (-1.0, -1.0)) -> CurvatureRootPair:
    index = ord(name[-1]) - ord("a") if name[-1].isalpha() else 0
    return CurvatureRootPair(
        id=f"id-{name}",
        module="m",
        row=index,
        group=0,
        receiver_col=2 * index,
        supplier_col=2 * index + 1,
        delta=1.0,
        fold_linear=(-0.5, -0.5),
        fold_quadratic_energy=(0.0, 0.0),
        fold_penalty=(0.0, 0.0),
        fold_majorized=q,
        robust_cost=max(q),
        mean_cost=sum(q) / 2.0,
        stable_pair_id=f"stable-{name}",
    )


def signature_receipt(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "execution_mode": "serial_twofold",
        "forward_passes": 2,
        "backward_passes": 2,
        "batch2_used": False,
    }
    base.update(overrides)
    return base


def selection_result(*, changed: bool, swaps: bool = True, extra_receipt: dict[str, Any] | None = None) -> tuple[FAPOSelectionResult, tuple[CurvatureRootPair, ...]]:
    a = root("a", q=(-2.0, -2.0))
    b = root("b", q=(-1.5, -1.5))
    c = root("c", q=(-1.0, -1.0))
    pool = (a, b, c)
    s0 = (a, b)
    selected = (a, c) if changed else s0
    swap_records: tuple[FAPOSwapRecord, ...]
    if changed and swaps:
        swap_records = (
            FAPOSwapRecord(
                step=1,
                out_id=b.id,
                in_id=c.id,
                out_stable_pair_id=b.stable_pair_id,
                in_stable_pair_id=c.stable_pair_id,
                q_before=(-3.5, -3.5),
                q_after=(-3.0, -3.0),
                overlap_before=(0.5, 0.5),
                overlap_after=(0.0, 0.0),
                objective_before=(500000000000, 1000000000000, ("stable-a", "stable-b")),
                objective_after=(0, 0, ("stable-a", "stable-c")),
            ),
        )
    else:
        swap_records = ()
    receipt = {
        "protocol": "foldwise_activation_position_overlap_v1",
        "budget": len(s0),
        "s0_count": len(s0),
        "selected_count": len(selected),
        "s0_ids": [item.id for item in s0],
        "selected_ids": [item.id for item in selected],
        "s0_stable_pair_ids": [item.stable_pair_id for item in s0],
        "selected_stable_pair_ids": [item.stable_pair_id for item in selected],
        "s0_q": [-3.5, -3.5],
        "selected_q": [-3.0, -3.0] if changed else [-3.5, -3.5],
        "s0_overlap": [0.5, 0.5],
        "selected_overlap": [0.0, 0.0] if changed else [0.5, 0.5],
        "swap_count": len(swap_records),
        "swaps": [swap.to_dict() for swap in swap_records],
        "pool_roots_canonical_sha256": roots_canonical_sha256(pool),
        "s0_roots_canonical_sha256": roots_canonical_sha256(s0),
    }
    if extra_receipt:
        receipt.update(extra_receipt)
    return (
        FAPOSelectionResult(
            selected=selected,
            s0=s0,
            swaps=swap_records,
            common_scale=1.0,
            s0_q=(-3.5, -3.5),
            selected_q=(-3.0, -3.0) if changed else (-3.5, -3.5),
            s0_overlap=(0.5, 0.5),
            selected_overlap=(0.0, 0.0) if changed else (0.5, 0.5),
            receipt=receipt,
        ),
        pool,
    )


def replay(nll: tuple[float, float], calls: list[tuple[str, ...]]):
    def inner(selected):
        calls.append(tuple(item.stable_pair_id for item in selected))
        return {
            "per_fold_nll": list(nll),
            "selected_stable_pair_ids": [item.stable_pair_id for item in selected],
            "selected_roots_sha256": roots_sha256(selected),
            "restore_receipt": {"verified_equal": True, "qweight_tensors_restored": 1},
        }

    return inner


def test_accepts_changed_selection_when_both_folds_within_tolerance() -> None:
    selection, pool = selection_result(changed=True)
    calls: list[tuple[str, ...]] = []
    result = gate_fapo_construction_selection(
        selection=selection,
        pool_roots=pool,
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((1.0001, 1.5), calls),
    )
    assert calls == [("stable-a", "stable-c")]
    assert result.official_selected == selection.selected
    assert result.receipt["replay_forward_passes"] == 1
    assert result.receipt["fapo_replay_accepted"] is True
    assert result.receipt["fallback_triggered"] is False
    assert result.receipt["official_source"] == "fapo_replay_accepted"
    assert result.artifact_payload["heldout"] is False
    assert result.artifact_payload["candidate_checkpoints"] == 0
    assert result.receipt["peak_memory_placeholder"] is None


def test_rejects_changed_selection_when_one_fold_regresses_past_tolerance() -> None:
    selection, pool = selection_result(changed=True)
    calls: list[tuple[str, ...]] = []
    result = gate_fapo_construction_selection(
        selection=selection,
        pool_roots=pool,
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((1.0001001, 1.9), calls),
    )
    assert calls == [("stable-a", "stable-c")]
    assert result.official_selected == selection.s0
    assert result.receipt["fapo_replay_accepted"] is False
    assert result.receipt["fallback_triggered"] is True
    assert result.receipt["fallback_reason"] == "sstar_construction_nll_regressed"
    assert result.receipt["official_source"] == "s0_fallback"


def test_nochange_zero_swap_replays_zero_and_is_not_fapo_success() -> None:
    selection, pool = selection_result(changed=False, swaps=False)
    calls: list[tuple[str, ...]] = []
    result = gate_fapo_construction_selection(
        selection=selection,
        pool_roots=pool,
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((0.0, 0.0), calls),
    )
    assert calls == []
    assert result.official_selected == selection.s0
    assert result.receipt["replay_forward_passes"] == 0
    assert result.receipt["fapo_replay_accepted"] is False
    assert result.receipt["fallback_triggered"] is False
    assert result.receipt["official_source"] == "s0_nochange"


def test_epsilon_boundary_is_inclusive() -> None:
    selection, pool = selection_result(changed=True)
    calls: list[tuple[str, ...]] = []
    result = gate_fapo_construction_selection(
        selection=selection,
        pool_roots=pool,
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((1.0001, 2.0001), calls),
    )
    assert result.receipt["fapo_replay_accepted"] is True


def test_restore_fail_and_replay_exception_are_hardfail_not_fallback() -> None:
    selection, pool = selection_result(changed=True)

    def bad_restore(_selected):
        return {
            "per_fold_nll": [0.0, 0.0],
            "selected_stable_pair_ids": [item.stable_pair_id for item in selection.selected],
            "selected_roots_sha256": roots_sha256(selection.selected),
            "restore_receipt": {"verified_equal": False},
        }

    with pytest.raises(RuntimeError, match="restore"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=bad_restore,
        )

    def boom(_selected):
        raise ValueError("replay exploded")

    with pytest.raises(RuntimeError, match="replay failed"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=boom,
        )


def test_replay_doublecall_guard_changed_calls_exactly_once() -> None:
    selection, pool = selection_result(changed=True)
    calls: list[tuple[str, ...]] = []
    gate_fapo_construction_selection(
        selection=selection,
        pool_roots=pool,
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((0.9, 1.9), calls),
    )
    assert len(calls) == 1


def test_bad_signature_receipt_hard_fails() -> None:
    selection, pool = selection_result(changed=True)
    with pytest.raises(ValueError, match="serial_twofold"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(execution_mode="batch2_algebra"),
            replay_selected_once=replay((0.9, 1.9), []),
        )
    with pytest.raises(ValueError, match="batch2_used=false"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(batch2_used=True),
            replay_selected_once=replay((0.9, 1.9), []),
        )


def test_bad_selection_receipts_and_hashes_hard_fail() -> None:
    selection, pool = selection_result(changed=True)
    bad = replace(selection, receipt={**selection.receipt, "selected_ids": ["tampered"]})
    with pytest.raises(ValueError, match="selected_ids"):
        gate_fapo_construction_selection(
            selection=bad,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    selection_with_hash, pool = selection_result(changed=True, extra_receipt={"pool_roots_canonical_sha256": "bad"})
    with pytest.raises(ValueError, match="pool_roots_canonical_sha256"):
        gate_fapo_construction_selection(
            selection=selection_with_hash,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    selection_with_s0_hash, pool = selection_result(changed=True)
    good_hash = roots_canonical_sha256(selection_with_s0_hash.s0)
    bad_hash_selection = replace(selection_with_s0_hash, receipt={**selection_with_s0_hash.receipt, "s0_roots_canonical_sha256": good_hash + "x"})
    with pytest.raises(ValueError, match="s0_roots_canonical_sha256"):
        gate_fapo_construction_selection(
            selection=bad_hash_selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )


def test_missing_expected_canonical_hashes_hard_fail_unless_frozen_receipt_supplies_them() -> None:
    selection, pool = selection_result(changed=True)
    stripped = dict(selection.receipt)
    stripped.pop("pool_roots_canonical_sha256")
    stripped.pop("s0_roots_canonical_sha256")
    missing = replace(selection, receipt=stripped)
    with pytest.raises(ValueError, match="missing required pool_roots_canonical_sha256"):
        gate_fapo_construction_selection(
            selection=missing,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    result = gate_fapo_construction_selection(
        selection=missing,
        pool_roots=pool,
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((0.9, 1.9), []),
        frozen_pool_receipt={
            "pool_roots_canonical_sha256": roots_canonical_sha256(pool),
            "s0_roots_canonical_sha256": roots_canonical_sha256(selection.s0),
        },
    )
    assert result.receipt["fapo_replay_accepted"] is True


def test_selection_and_frozen_pool_hash_conflicts_hard_fail() -> None:
    selection, pool = selection_result(changed=True)
    with pytest.raises(ValueError, match="conflicting pool_roots_canonical_sha256"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
            frozen_pool_receipt={
                "pool_roots_canonical_sha256": "bad",
                "s0_roots_canonical_sha256": roots_canonical_sha256(selection.s0),
            },
        )
    with pytest.raises(ValueError, match="conflicting s0_roots_canonical_sha256"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
            frozen_pool_receipt={
                "pool_roots_canonical_sha256": roots_canonical_sha256(pool),
                "s0_roots_canonical_sha256": "bad",
            },
        )


def test_wrong_budget_counts_duplicate_ids_and_unequal_lengths_hard_fail() -> None:
    selection, pool = selection_result(changed=True)
    for key in ("budget", "s0_count", "selected_count"):
        bad = replace(selection, receipt={**selection.receipt, key: 999})
        with pytest.raises(ValueError, match="budget/s0_count/selected_count"):
            gate_fapo_construction_selection(
                selection=bad,
                pool_roots=pool,
                s0_construction_nll=(1.0, 2.0),
                signature_receipt=signature_receipt(),
                replay_selected_once=replay((0.9, 1.9), []),
        )

    for bad_value in (True, "2", 2.5):
        bad = replace(selection, receipt={**selection.receipt, "budget": bad_value})
        with pytest.raises(ValueError, match="budget must be an integer"):
            gate_fapo_construction_selection(
                selection=bad,
                pool_roots=pool,
                s0_construction_nll=(1.0, 2.0),
                signature_receipt=signature_receipt(),
                replay_selected_once=replay((0.9, 1.9), []),
            )

    duplicate = replace(selection, selected=(selection.selected[0], selection.selected[0]))
    duplicate_receipt = {
        **selection.receipt,
        "selected_ids": [duplicate.selected[0].id, duplicate.selected[1].id],
        "selected_stable_pair_ids": [duplicate.selected[0].stable_pair_id, duplicate.selected[1].stable_pair_id],
    }
    with pytest.raises(ValueError, match="duplicate S\\* stable_pair_id"):
        gate_fapo_construction_selection(
            selection=replace(duplicate, receipt=duplicate_receipt),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    unequal = replace(selection, selected=selection.selected[:1])
    unequal_receipt = {
        **selection.receipt,
        "selected_count": 1,
        "selected_ids": [unequal.selected[0].id],
        "selected_stable_pair_ids": [unequal.selected[0].stable_pair_id],
    }
    with pytest.raises(ValueError, match="equal positive lengths"):
        gate_fapo_construction_selection(
            selection=replace(unequal, receipt=unequal_receipt),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )


def test_changed_without_swap_and_nochange_with_swap_hard_fail() -> None:
    selection, pool = selection_result(changed=True, swaps=False)
    with pytest.raises(ValueError, match="at least one swap"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    nochange, pool = selection_result(changed=False, swaps=False)
    fake_swap = FAPOSwapRecord(
        step=1,
        out_id=nochange.s0[0].id,
        in_id=root("c").id,
        out_stable_pair_id=nochange.s0[0].stable_pair_id,
        in_stable_pair_id=root("c").stable_pair_id,
        q_before=(-3.5, -3.5),
        q_after=(-3.0, -3.0),
        overlap_before=(0.5, 0.5),
        overlap_after=(0.0, 0.0),
        objective_before=(1, 1, ("stable-a", "stable-b")),
        objective_after=(0, 0, ("stable-b", "stable-c")),
    )
    bad = replace(nochange, swaps=(fake_swap,), receipt={**nochange.receipt, "swap_count": 1, "swaps": [fake_swap.to_dict()]})
    with pytest.raises(ValueError, match="zero swaps"):
        gate_fapo_construction_selection(
            selection=bad,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )


def test_bad_swap_chain_step_membership_and_final_set_hard_fail() -> None:
    selection, pool = selection_result(changed=True)
    bad_step = replace(selection.swaps[0], step=2)
    with pytest.raises(ValueError, match="consecutive"):
        gate_fapo_construction_selection(
            selection=replace(selection, swaps=(bad_step,), receipt={**selection.receipt, "swaps": [bad_step.to_dict()]}),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    bad_out = replace(selection.swaps[0], out_stable_pair_id="stable-z")
    with pytest.raises(ValueError, match="out id"):
        gate_fapo_construction_selection(
            selection=replace(selection, swaps=(bad_out,), receipt={**selection.receipt, "swaps": [bad_out.to_dict()]}),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    bad_final = replace(selection.swaps[0], in_stable_pair_id="stable-b")
    with pytest.raises(ValueError, match="already in current"):
        gate_fapo_construction_selection(
            selection=replace(selection, swaps=(bad_final,), receipt={**selection.receipt, "swaps": [bad_final.to_dict()]}),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    wrong_final = replace(
        selection.swaps[0],
        out_id=selection.s0[0].id,
        out_stable_pair_id=selection.s0[0].stable_pair_id,
    )
    with pytest.raises(ValueError, match="final set"):
        gate_fapo_construction_selection(
            selection=replace(selection, swaps=(wrong_final,), receipt={**selection.receipt, "swaps": [wrong_final.to_dict()]}),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    wrong_out_id = replace(selection.swaps[0], out_id="fake-id")
    with pytest.raises(ValueError, match="out_id"):
        gate_fapo_construction_selection(
            selection=replace(selection, swaps=(wrong_out_id,), receipt={**selection.receipt, "swaps": [wrong_out_id.to_dict()]}),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )

    wrong_in_id = replace(selection.swaps[0], in_id="fake-id")
    with pytest.raises(ValueError, match="in_id"):
        gate_fapo_construction_selection(
            selection=replace(selection, swaps=(wrong_in_id,), receipt={**selection.receipt, "swaps": [wrong_in_id.to_dict()]}),
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )


def test_replay_binding_ids_hash_and_order_are_required() -> None:
    selection, pool = selection_result(changed=True)

    def missing_binding(_selected):
        return {"per_fold_nll": [0.9, 1.9], "restore_receipt": {"verified_equal": True}}

    with pytest.raises(ValueError, match="selected_stable_pair_ids"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=missing_binding,
        )

    def wrong_hash(selected):
        return {
            "per_fold_nll": [0.9, 1.9],
            "selected_stable_pair_ids": [item.stable_pair_id for item in selected],
            "selected_roots_sha256": "bad",
            "restore_receipt": {"verified_equal": True},
        }

    with pytest.raises(ValueError, match="selected_roots_sha256"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=wrong_hash,
        )

    def wrong_order(selected):
        return {
            "per_fold_nll": [0.9, 1.9],
            "selected_stable_pair_ids": [item.stable_pair_id for item in reversed(selected)],
            "selected_roots_sha256": roots_sha256(selected),
            "restore_receipt": {"verified_equal": True},
        }

    with pytest.raises(ValueError, match="selected_stable_pair_ids"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=wrong_order,
        )


def test_order_independent_canonical_pool_hash_accepts_pool_permutation() -> None:
    selection, pool = selection_result(changed=True)
    calls: list[tuple[str, ...]] = []
    result = gate_fapo_construction_selection(
        selection=selection,
        pool_roots=tuple(reversed(pool)),
        s0_construction_nll=(1.0, 2.0),
        signature_receipt=signature_receipt(),
        replay_selected_once=replay((0.9, 1.9), calls),
    )
    assert result.receipt["pool_roots_canonical_sha256"] == roots_canonical_sha256(pool)


def test_bad_nll_shapes_and_nonfinite_values_hard_fail() -> None:
    selection, pool = selection_result(changed=True)
    with pytest.raises(ValueError, match="exactly two folds"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0,),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((0.9, 1.9), []),
        )
    with pytest.raises(ValueError, match="finite"):
        gate_fapo_construction_selection(
            selection=selection,
            pool_roots=pool,
            s0_construction_nll=(1.0, 2.0),
            signature_receipt=signature_receipt(),
            replay_selected_once=replay((float("nan"), 1.9), []),
        )
