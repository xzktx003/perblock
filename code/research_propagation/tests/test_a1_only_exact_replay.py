from __future__ import annotations

from typing import Any

import pytest
import torch

from research_propagation import collect_ciro_exact_heap_certificate_cascade as v7_core
from research_propagation.a1_only_exact_replay import A1OnlyExactReplayTopB, PROTOCOL
from research_propagation.collect_ciro_grid_young_rmq import (
    GROUP_SIZE,
    batched_grid_young_w3_g128_row_chunk_oracle_rmq,
)
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


BETAS = (0.02, 0.02)


def _payload(scores: list[float]) -> dict[str, torch.Tensor]:
    rows = len(scores)
    codes = torch.zeros((rows, GROUP_SIZE), dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    scales = torch.ones((rows, 1), dtype=torch.float16)
    zeros = torch.zeros((rows, 1), dtype=torch.long)
    fold_terms = torch.zeros((2, rows, GROUP_SIZE), dtype=torch.float32)
    for row, score in enumerate(scores):
        fold_terms[:, row, 0] = score
    fold_energies = torch.zeros((2, rows, GROUP_SIZE), dtype=torch.float32)
    return {
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "fold_terms": fold_terms,
        "fold_energies": fold_energies,
    }


def _slice_payload(payload: dict[str, torch.Tensor], start: int, stop: int) -> dict[str, torch.Tensor]:
    return {
        "codes": payload["codes"][start:stop],
        "scales": payload["scales"][start:stop],
        "zeros": payload["zeros"][start:stop],
        "fold_terms": payload["fold_terms"][:, start:stop, :],
        "fold_energies": payload["fold_energies"][:, start:stop, :],
    }


def _chunk(
    payload: dict[str, torch.Tensor], *, row_start: int, physical_module_id: int = 0, module_name: str = "m"
) -> dict[str, Any]:
    return {
        "module_name": module_name,
        "physical_module_id": physical_module_id,
        "row_start": row_start,
        **payload,
        "betas": BETAS,
        "strict_safe": True,
    }


def _a1_result(scores: list[float], *, budget: int = 2) -> dict[str, Any]:
    payload = _payload(scores)
    state = A1OnlyExactReplayTopB(budget=budget)
    state.add_chunk(**_chunk(_slice_payload(payload, 0, 3), row_start=0))
    state.add_chunk(**_chunk(_slice_payload(payload, 3, len(scores)), row_start=3))
    return state.finalize()


def _full_v4_result(scores: list[float], *, budget: int = 2) -> dict[str, Any]:
    payload = _payload(scores)
    exact = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
        module_name="m",
        row_start=0,
        **payload,
        betas=BETAS,
        strict_safe=True,
    )
    selector = StreamingCurvatureTopB(budget=budget)
    selector.add_chunk(module="m", row_start=0, row_stop=len(scores), roots=exact["row_roots"])
    return selector.finalize()


def test_cpu_selected_ids_and_thresholds_match_full_v4_with_a1_prune_and_exact_survivor() -> None:
    scores = [-10.0, -9.0, -8.0, -100.0, -1.0]
    full = _full_v4_result(scores, budget=2)
    a1 = _a1_result(scores, budget=2)

    assert a1["protocol"] == PROTOCOL
    assert a1["selected_ids"] == full["selected_ids"]
    assert a1["receipt"]["threshold_B"] == full["receipt"]["threshold_B"]
    assert a1["receipt"]["threshold_B_plus_1"] == full["receipt"]["threshold_B_plus_1"]
    assert a1["receipt"]["exact_top_b_claimed"] is True
    assert a1["certificate"]["exact_unpruned_rows_replayed_by_v4"] is True


def test_a3_helper_can_be_forbidden_because_a1_survivors_go_directly_to_exact_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_a3(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("A1-only replay must not compute A3/tight bounds")

    monkeypatch.setattr(v7_core, "_tight_a3_bounds_tensorized", forbidden_a3)
    a1 = _a1_result([-10.0, -9.0, -8.0, -100.0, -1.0], budget=2)

    assert a1["receipt"]["a3_used"] is False
    assert a1["receipt"]["tight_evaluated_rows"] == 0
    assert a1["receipt"]["a3_tight_rows"] == 0
    assert a1["receipt"]["a1_survivor_exact_rows"] == 1


def test_a1_pruning_counts_receipt_and_certificate_do_not_claim_a3() -> None:
    result = _a1_result([-10.0, -9.0, -8.0, -1.0, -0.5], budget=2)
    receipt = result["receipt"]
    certificate = result["certificate"]

    assert receipt["rows_total"] == 5
    assert receipt["warmstart_exact_rows"] == 3
    assert receipt["cheap_evaluated_rows"] == 2
    assert receipt["cheap_pruned_rows"] == 2
    assert receipt["rows_pruned"] == 2
    assert receipt["rows_exact"] == 3
    assert receipt["cheap_survivor_rows"] == 0
    assert receipt["tight_evaluated_rows"] == 0
    assert receipt["tight_endpoint_reductions"] == 0
    assert receipt["tight_bound"] == "not_used_a1_only"
    assert receipt["a3_used"] is False
    assert receipt["a3_endpoint_reductions"] == 0
    assert certificate["proof_version"] == "a1_only_exact_replay_v1"
    assert certificate["tight_bound"] == "not_used_a1_only"
    assert certificate["a3_used"] is False
    assert certificate["a3_endpoint_reductions"] == 0
    assert receipt["min_guard_adjusted_pruned_margin"] > 0.0


def test_reuses_parent_strict_safe_duplicate_interval_underfill_and_sealed_invariants() -> None:
    payload = _payload([-10.0, -9.0, -8.0])

    state = A1OnlyExactReplayTopB(budget=2)
    with pytest.raises(ValueError, match="strict_safe=True"):
        state.add_chunk(**{**_chunk(_slice_payload(payload, 0, 1), row_start=0), "strict_safe": False})

    state.add_chunk(**_chunk(_slice_payload(payload, 0, 2), row_start=0))
    with pytest.raises(ValueError, match="overlapping row chunk"):
        state.add_chunk(**_chunk(_slice_payload(payload, 1, 3), row_start=1))
    with pytest.raises(ValueError, match="not enough exact roots"):
        state.finalize()

    sealed = A1OnlyExactReplayTopB(budget=2)
    sealed.add_chunk(**_chunk(_slice_payload(payload, 0, 3), row_start=0))
    first = sealed.finalize()
    second = sealed.finalize()
    assert second is first
    with pytest.raises(ValueError, match="cannot add chunks after finalize"):
        sealed.add_chunk(**_chunk(_slice_payload(payload, 0, 1), row_start=3))


def test_reuses_parent_physical_logical_module_conflict_checks() -> None:
    payload = _payload([-10.0, -9.0, -8.0])
    state = A1OnlyExactReplayTopB(budget=2)
    state.add_chunk(**_chunk(_slice_payload(payload, 0, 1), row_start=0, physical_module_id=0, module_name="m0"))
    with pytest.raises(ValueError, match="physical module id"):
        state.add_chunk(**_chunk(_slice_payload(payload, 1, 2), row_start=1, physical_module_id=0, module_name="m1"))

    state = A1OnlyExactReplayTopB(budget=2)
    state.add_chunk(**_chunk(_slice_payload(payload, 0, 1), row_start=0, physical_module_id=0, module_name="m"))
    with pytest.raises(ValueError, match="logical module"):
        state.add_chunk(**_chunk(_slice_payload(payload, 1, 2), row_start=1, physical_module_id=1, module_name="m"))
