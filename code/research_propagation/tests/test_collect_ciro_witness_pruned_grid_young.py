from __future__ import annotations

import math
import random
import inspect

import pytest
import torch

from research_propagation.collect_ciro_grid_young_rmq import GROUP_SIZE, batched_grid_young_w3_g128_row_chunk_oracle_rmq
import research_propagation.collect_ciro_witness_pruned_grid_young as v5
from research_propagation.collect_ciro_witness_pruned_grid_young import (
    PRUNE_GUARD_ATOL,
    WitnessPrunedGridYoungTopB,
    _chunk_bounds_tensorized,
    _row_bound,
    _top2_suppliers_for_objective,
    witness_pruned_grid_young_from_chunks,
)
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


def _single_pair_inputs(scores: list[float], *, scale: float = 1.0) -> dict:
    rows = len(scores)
    codes = torch.zeros((rows, GROUP_SIZE), dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    scales = torch.full((rows, 1), scale, dtype=torch.float16)
    zeros = torch.zeros((rows, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, rows, GROUP_SIZE)
    for row, score in enumerate(scores):
        fold_terms[:, row, 0] = score
    fold_energies = torch.zeros(2, rows, GROUP_SIZE)
    return {
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "fold_terms": fold_terms,
        "fold_energies": fold_energies,
        "betas": (0.0, 0.0),
    }


def _random_two_group_payload(seed: int, *, rows: int = 4) -> dict:
    generator = torch.Generator().manual_seed(seed)
    groups = 2
    codes = torch.randint(0, 8, (rows, groups * GROUP_SIZE), generator=generator, dtype=torch.long)
    for row in range(rows):
        for group in range(groups):
            start = group * GROUP_SIZE
            codes[row, start] = 3
            codes[row, start + 1] = 4
    scale_value = -1.0 if seed == 990978 else (-1.0 if seed % 2 else 1.0)
    scales = torch.full((rows, groups), scale_value, dtype=torch.float16)
    zeros = torch.zeros((rows, groups), dtype=torch.long)
    fold_terms = torch.randn((2, rows, groups * GROUP_SIZE), generator=generator, dtype=torch.float64) * 0.25
    fold_energies = torch.rand((2, rows, groups * GROUP_SIZE), generator=generator, dtype=torch.float64) * 0.1
    # Make one legal pair per row strongly safe so full V4 has B+1 roots.
    for row in range(rows):
        for group in range(groups):
            start = group * GROUP_SIZE
            fold_terms[:, row, start] -= 8.0 + row
            fold_terms[:, row, start + 1] += 0.25 * group
            fold_energies[:, row, start : start + 2] = 0.0
    return {
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "fold_terms": fold_terms,
        "fold_energies": fold_energies,
        "betas": (0.01 * (seed % 3), 0.02 * ((seed + 1) % 3)),
    }


def _chunk(module: str, row_start: int, payload: dict, *, physical_id: int = 1) -> dict:
    return {
        "module_name": module,
        "physical_module_id": physical_id,
        "row_start": row_start,
        "codes": payload["codes"],
        "scales": payload["scales"],
        "zeros": payload["zeros"],
        "fold_terms": payload["fold_terms"],
        "fold_energies": payload["fold_energies"],
        "betas": payload["betas"],
    }


def _slice_payload(payload: dict, start: int, stop: int) -> dict:
    return {
        "codes": payload["codes"][start:stop],
        "scales": payload["scales"][start:stop],
        "zeros": payload["zeros"][start:stop],
        "fold_terms": payload["fold_terms"][:, start:stop, :],
        "fold_energies": payload["fold_energies"][:, start:stop, :],
        "betas": payload["betas"],
    }


def _full_v4(chunks: list[dict], *, budget: int):
    selector = StreamingCurvatureTopB(budget=budget)
    for chunk in chunks:
        result = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
            module_name=chunk["module_name"],
            row_start=chunk["row_start"],
            codes=chunk["codes"],
            scales=chunk["scales"],
            zeros=chunk["zeros"],
            fold_terms=chunk["fold_terms"],
            fold_energies=chunk["fold_energies"],
            betas=chunk["betas"],
            strict_safe=True,
        )
        selector.add_chunk(
            module=chunk["module_name"],
            row_start=chunk["row_start"],
            row_stop=chunk["row_start"] + int(chunk["codes"].shape[0]),
            roots=result["row_roots"],
        )
    return selector.finalize()


def test_multichunk_exact_ids_match_full_v4_and_prune() -> None:
    first = _single_pair_inputs([-10.0, -9.0, -8.0])
    second = _single_pair_inputs([-1.0, -0.5])
    chunks = [_chunk("m", 0, first), _chunk("m", 3, second)]
    actual = witness_pruned_grid_young_from_chunks(chunks, budget=2)
    expected = _full_v4(chunks, budget=2)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"]
    assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"]
    assert actual["receipt"]["rows_pruned"] > 0
    assert actual["receipt"]["rows_exact"] == 3
    assert actual["receipt"]["witness_heap_peak"] <= 3
    assert actual["receipt"]["exact_heap_peak"] <= 3
    assert actual["receipt"]["max_persistent_root_records"] <= 6
    assert actual["receipt"]["materialized_pairs"] == 0
    assert actual["receipt"]["materialized_pair_tensors"] == 0
    assert actual["receipt"]["min_pruned_margin"] > 0.0
    assert actual["receipt"]["min_guard_adjusted_pruned_margin"] > 0.0
    assert actual["receipt"]["prune_guard_atol"] == PRUNE_GUARD_ATOL
    assert actual["receipt"]["lower_bound_scalarization"] == "A3_q0_q1_mean"
    assert "all_unselected_ge_threshold_B_plus_1" not in actual["certificate"]


def test_tie_equal_lower_bound_does_not_prune_and_current_witness_makes_b_plus_one() -> None:
    payload = _single_pair_inputs([-1.0, -1.0])
    result = witness_pruned_grid_young_from_chunks([_chunk("m", 0, payload)], budget=1)
    assert result["receipt"]["witness_heap_peak"] == 2
    assert result["receipt"]["rows_pruned"] == 0
    assert result["receipt"]["rows_exact"] == 2
    assert result["receipt"]["threshold_B_plus_1"][0] == pytest.approx(-1.0)


def test_evicted_witness_lower_bound_above_tau_is_pruned() -> None:
    payload = _single_pair_inputs([-10.0, -9.0, -1.0])
    result = witness_pruned_grid_young_from_chunks([_chunk("m", 0, payload)], budget=1)
    assert result["receipt"]["rows_pruned"] == 1
    assert result["receipt"]["rows_exact"] == 2
    assert result["selected_ids"] == ["m|r00000|g0000|recv000000|send000001"]


def test_small_positive_margin_inside_guard_is_exact_replayed() -> None:
    payload = _single_pair_inputs([-1.0, -1.0 + PRUNE_GUARD_ATOL / 4.0, -1.0 + PRUNE_GUARD_ATOL / 2.0])
    result = witness_pruned_grid_young_from_chunks([_chunk("m", 0, payload)], budget=1)
    assert result["receipt"]["rows_pruned"] == 0
    assert result["receipt"]["rows_exact"] == 3
    assert result["receipt"]["min_guard_adjusted_pruned_margin"] is None


def test_underfill_matches_no_certificate_when_full_v4_has_less_than_b_plus_one() -> None:
    payload = _single_pair_inputs([-2.0])
    state = WitnessPrunedGridYoungTopB(budget=1)
    state.add_chunk(**_chunk("m", 0, payload))
    with pytest.raises(ValueError, match=r"B\+1 certificate"):
        state.finalize()


def test_signed_scale_bf16_delta_and_random_multichunk_equality() -> None:
    rng = random.Random(17)
    payload = _single_pair_inputs([rng.uniform(-5.0, -0.1) for _ in range(5)], scale=-1.0)
    chunks = [_chunk("neg", 0, _slice_payload(payload, 0, 2))]
    chunks.append(_chunk("neg", 2, _slice_payload(payload, 2, 5)))
    actual = witness_pruned_grid_young_from_chunks(chunks, budget=2)
    expected = _full_v4(chunks, budget=2)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"]


def test_invalid_inputs_fail_before_state_mutation_and_alias_rejected() -> None:
    good = _single_pair_inputs([-2.0, -3.0])
    state = WitnessPrunedGridYoungTopB(budget=1)
    bad = _single_pair_inputs([-2.0])
    bad["fold_terms"] = torch.full_like(bad["fold_terms"], math.nan)
    with pytest.raises(ValueError, match="fold_terms"):
        state.add_chunk(**_chunk("m", 0, bad))
    assert state.rows_total == 0
    assert state.total_chunks == 0
    with pytest.raises(ValueError, match="row_start"):
        state.add_chunk(**_chunk("m", -1, good))
    assert state.rows_total == 0

    state.add_chunk(**_chunk("m", 0, good, physical_id=7))
    before = state.total_chunks
    with pytest.raises(ValueError, match="physical module id"):
        state.add_chunk(**_chunk("alias", 2, _single_pair_inputs([-4.0, -5.0]), physical_id=7))
    with pytest.raises(ValueError, match="logical module"):
        state.add_chunk(**_chunk("m", 2, _single_pair_inputs([-4.0, -5.0]), physical_id=8))
    assert state.total_chunks == before


def test_full_v4_underfill_and_v5_underfill_are_both_explicit() -> None:
    payload = _single_pair_inputs([-2.0])
    chunks = [_chunk("m", 0, payload)]
    with pytest.raises(ValueError):
        witness_pruned_grid_young_from_chunks(chunks, budget=2)
    with pytest.raises(ValueError):
        _full_v4(chunks, budget=2)


def test_no_legal_partition_rows_are_counted_not_pruned_or_exact() -> None:
    legal = _single_pair_inputs([-4.0, -3.0])
    no_legal = _single_pair_inputs([0.0])
    no_legal["codes"].zero_()
    payload = {
        "codes": torch.cat([no_legal["codes"], legal["codes"]], dim=0),
        "scales": torch.cat([no_legal["scales"], legal["scales"]], dim=0),
        "zeros": torch.cat([no_legal["zeros"], legal["zeros"]], dim=0),
        "fold_terms": torch.cat([no_legal["fold_terms"], legal["fold_terms"]], dim=1),
        "fold_energies": torch.cat([no_legal["fold_energies"], legal["fold_energies"]], dim=1),
        "betas": legal["betas"],
    }
    result = witness_pruned_grid_young_from_chunks([_chunk("m", 0, payload)], budget=1)
    assert result["receipt"]["rows_no_legal_pair"] == 1
    assert result["receipt"]["rows_exact"] == 2
    assert result["receipt"]["rows_pruned"] == 0


def test_seed990978_numerical_guard_keeps_full_v4_b_plus_one() -> None:
    payload = _random_two_group_payload(990978)
    chunks = [_chunk("m", 0, payload)]
    expected = _full_v4(chunks, budget=3)
    actual = witness_pruned_grid_young_from_chunks(chunks, budget=3)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"]
    assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"]
    assert actual["receipt"]["exact_heap_peak"] == 4


def test_random_signed_scale_multigroup_matches_full_v4_for_hundreds_of_cases() -> None:
    for offset in range(200):
        payload = _random_two_group_payload(990978 + offset)
        chunks = [_chunk("m", 0, payload)]
        expected = _full_v4(chunks, budget=3)
        actual = witness_pruned_grid_young_from_chunks(chunks, budget=3)
        assert actual["selected_ids"] == expected["selected_ids"], offset
        assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"], offset
        assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"], offset


def test_finalize_is_idempotent_and_seals_state() -> None:
    payload = _single_pair_inputs([-3.0, -2.0])
    state = WitnessPrunedGridYoungTopB(budget=1)
    state.add_chunk(**_chunk("m", 0, payload))
    first = state.finalize()
    second = state.finalize()
    assert first["selected_ids"] == second["selected_ids"]
    assert first["receipt"] == second["receipt"]
    with pytest.raises(ValueError, match="after finalize"):
        state.add_chunk(**_chunk("m", 2, _single_pair_inputs([-1.0])))


def test_tensorized_bounds_match_scalar_reference() -> None:
    payload = _single_pair_inputs([-2.5, -1.5], scale=-1.0)
    bounds, stats = _chunk_bounds_tensorized(module_name="m", row_start=5, strict_safe=True, **payload)
    for local_row, bound in enumerate(bounds):
        expected = _row_bound(
            module_name="m",
            row=5 + local_row,
            local_row=local_row,
            strict_safe=True,
            **payload,
        )
        assert bound.lower_bound == pytest.approx(expected.lower_bound)
        assert (bound.witness.id if bound.witness else None) == (expected.witness.id if expected.witness else None)
    assert stats["lower_bound_partition_count"] > 0
    assert stats["lower_bound_scalar_objectives"] == 3 * stats["lower_bound_partition_count"]


def test_unpruned_rows_are_sent_to_one_dense_subset_call(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _single_pair_inputs([-10.0, -9.0, -1.0])
    calls: list[int] = []
    real = v5.batched_grid_young_w3_g128_row_chunk_oracle_rmq

    def wrapped(**kwargs):
        calls.append(int(kwargs["codes"].shape[0]))
        return real(**kwargs)

    monkeypatch.setattr(v5, "batched_grid_young_w3_g128_row_chunk_oracle_rmq", wrapped)
    result = witness_pruned_grid_young_from_chunks([_chunk("m", 0, payload)], budget=1)
    assert result["receipt"]["rows_exact"] == 2
    assert calls == [2]


def test_production_bound_source_has_no_scalar_supplier_sort_or_tolist() -> None:
    source = inspect.getsource(_chunk_bounds_tensorized)
    assert ".tolist(" not in source
    assert ".item(" not in source
    assert source.count(".cpu(") == 1
    assert "sorted(" not in source
    top2_source = inspect.getsource(_top2_suppliers_for_objective)
    assert ".sort(" not in top2_source
    assert "sorted(" not in top2_source
