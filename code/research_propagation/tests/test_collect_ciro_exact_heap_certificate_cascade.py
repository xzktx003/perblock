from __future__ import annotations

import inspect
import math
import random

import pytest
import torch

import research_propagation.collect_ciro_exact_heap_certificate_cascade as v7
from research_propagation.collect_ciro_exact_heap_certificate_cascade import (
    PRUNE_GUARD_ATOL,
    ExactHeapCertificateCascadeTopB,
    _cheap_a1_bounds_tensorized,
    _tight_a3_bounds_tensorized,
    exact_heap_certificate_cascade_from_chunks,
)
from research_propagation.collect_ciro_grid_young_rmq import GROUP_SIZE, batched_grid_young_w3_g128_row_chunk_oracle_rmq
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


def _single_pair_inputs(scores: list[float], *, scale: float = 1.0) -> dict:
    rows = len(scores)
    codes = torch.zeros((rows, GROUP_SIZE), dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    scales = torch.full((rows, 1), scale, dtype=torch.float16)
    zeros = torch.zeros((rows, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, rows, GROUP_SIZE, dtype=torch.float64)
    for row, score in enumerate(scores):
        fold_terms[:, row, 0] = score
    fold_energies = torch.zeros(2, rows, GROUP_SIZE, dtype=torch.float64)
    return {
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "fold_terms": fold_terms,
        "fold_energies": fold_energies,
        "betas": (0.0, 0.0),
    }


def _self_exclusion_counterexample_payload() -> dict:
    codes = torch.zeros((1, GROUP_SIZE), dtype=torch.long)
    codes[0, 0] = 5
    scales = torch.full((1, 1), 0.001, dtype=torch.float16)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    fold_terms = torch.zeros(2, 1, GROUP_SIZE, dtype=torch.float64)
    fold_energies = torch.zeros(2, 1, GROUP_SIZE, dtype=torch.float64)
    return {
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "fold_terms": fold_terms,
        "fold_energies": fold_energies,
        "betas": (0.0, 0.0),
    }


def _random_two_group_payload(seed: int, *, rows: int = 6) -> dict:
    generator = torch.Generator().manual_seed(seed)
    groups = 2
    codes = torch.randint(0, 8, (rows, groups * GROUP_SIZE), generator=generator, dtype=torch.long)
    for row in range(rows):
        for group in range(groups):
            start = group * GROUP_SIZE
            codes[row, start] = 3
            codes[row, start + 1] = 4
    scale_value = -1.0 if seed % 2 else 1.0
    scales = torch.full((rows, groups), scale_value, dtype=torch.float16)
    zeros = torch.zeros((rows, groups), dtype=torch.long)
    fold_terms = torch.randn((2, rows, groups * GROUP_SIZE), generator=generator, dtype=torch.float64) * 0.25
    fold_energies = torch.rand((2, rows, groups * GROUP_SIZE), generator=generator, dtype=torch.float64) * 0.1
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


def test_cheap_and_tight_bounds_are_lower_than_full_v4_rows() -> None:
    payload = _random_two_group_payload(1234, rows=5)
    exact = batched_grid_young_w3_g128_row_chunk_oracle_rmq(module_name="m", row_start=0, strict_safe=True, **payload)
    cheap = _cheap_a1_bounds_tensorized(strict_safe=True, **payload)
    tight = _tight_a3_bounds_tensorized(strict_safe=True, **payload)
    exact_by_row = {root.row: root.robust_cost for root in exact["row_roots"]}
    assert len(exact_by_row) == 5
    for row, robust in exact_by_row.items():
        assert bool(cheap.has_self_excluded_legal[row])
        assert bool(tight.has_self_excluded_legal[row])
        assert float(cheap.lower[row]) <= robust + 1.0e-9
        assert float(tight.lower[row]) <= robust + 1.0e-9
    assert int(cheap.objectives) <= int(tight.objectives)
    assert int(cheap.endpoint_reductions) <= int(tight.endpoint_reductions)


def test_heap_underfill_uses_warmstart_exact_and_no_bounds() -> None:
    payload = _single_pair_inputs([-2.0])
    state = ExactHeapCertificateCascadeTopB(budget=1)
    state.add_chunk(**_chunk("m", 0, payload))
    assert state.warmstart_exact_rows == 1
    assert state.cheap_evaluated_rows == 0
    assert state.tight_evaluated_rows == 0
    with pytest.raises(ValueError, match=r"B\+1 certificate"):
        state.finalize()


def test_equal_and_near_guard_margins_do_not_prune() -> None:
    first = _single_pair_inputs([-1.0, -1.0])
    second = _single_pair_inputs([-1.0, -1.0 + PRUNE_GUARD_ATOL / 4.0])
    result = exact_heap_certificate_cascade_from_chunks([_chunk("m", 0, first), _chunk("m", 2, second)], budget=1)
    receipt = result["receipt"]
    assert receipt["warmstart_exact_rows"] == 2
    assert receipt["cheap_evaluated_rows"] == 2
    assert receipt["rows_pruned"] == 0
    assert receipt["stage3_exact_rows"] == 2
    assert receipt["min_guard_adjusted_pruned_margin"] is None


def test_multichunk_exact_ids_match_full_v4_with_cheap_prune() -> None:
    first = _single_pair_inputs([-10.0, -9.0])
    second = _single_pair_inputs([-8.0, -1.0, -0.5])
    chunks = [_chunk("m", 0, first), _chunk("m", 2, second)]
    actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=1)
    expected = _full_v4(chunks, budget=1)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"]
    assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"]
    assert actual["receipt"]["cheap_pruned_rows"] >= 1
    assert actual["receipt"]["tight_pruned_rows"] == 0
    assert actual["receipt"]["max_persistent_root_records"] <= 2
    assert actual["receipt"]["materialized_pairs"] == 0
    assert actual["receipt"]["materialized_pair_tensors"] == 0
    assert actual["receipt"]["materialized_models"] == 0
    assert actual["receipt"]["quality_certificate"] is False


def test_stage2_tight_can_prune_when_cheap_cannot() -> None:
    first = _single_pair_inputs([-1.0, -0.9])
    second = _single_pair_inputs([-0.95])
    second["fold_energies"][:, 0, 0] = 1000.0
    second["betas"] = (1.0, 1.0)
    chunks = [_chunk("m", 0, first), _chunk("m", 2, second)]
    actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=1)
    expected = _full_v4(chunks, budget=1)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["cheap_pruned_rows"] == 0
    assert actual["receipt"]["tight_pruned_rows"] == 1
    assert actual["receipt"]["stage3_exact_rows"] == 0


def test_random_signed_scale_multigroup_multichunk_matches_full_v4_for_200_correctness_cases() -> None:
    for offset in range(200):
        payload = _random_two_group_payload(990978 + offset, rows=7)
        chunks = [
            _chunk("m", 0, _slice_payload(payload, 0, 2)),
            _chunk("m", 2, _slice_payload(payload, 2, 5)),
            _chunk("m", 5, _slice_payload(payload, 5, 7)),
        ]
        expected = _full_v4(chunks, budget=3)
        actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=3)
        assert actual["selected_ids"] == expected["selected_ids"], offset
        assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"], offset
        assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"], offset


def test_seed990978_v5_numeric_counterexample_matches_full_v4() -> None:
    payload = _random_two_group_payload(990978, rows=4)
    chunks = [_chunk("m", 0, payload)]
    expected = _full_v4(chunks, budget=3)
    actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=3)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"]
    assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"]
    assert actual["receipt"]["warmstart_exact_rows"] == 4
    assert actual["receipt"]["cheap_evaluated_rows"] == 0


def test_no_structural_legal_row_accounted_not_called_pruned_or_no_legal_claim() -> None:
    first = _single_pair_inputs([-3.0, -2.0])
    no_legal = _single_pair_inputs([0.0])
    no_legal["codes"].zero_()
    chunks = [_chunk("m", 0, first), _chunk("m", 2, no_legal)]
    actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=1)
    assert actual["receipt"]["rows_no_structural_legal"] == 1
    assert actual["receipt"]["rows_no_self_excluded_legal"] == 1
    assert actual["receipt"]["rows_pruned"] == 0
    assert actual["receipt"]["stage3_exact_rows"] == 0
    assert actual["receipt"]["rows_exact"] == 2


def test_single_endpoint_same_bucket_self_exclusion_regression_after_heap_full() -> None:
    first = _single_pair_inputs([-3.0, -2.0])
    counter = _self_exclusion_counterexample_payload()
    exact = batched_grid_young_w3_g128_row_chunk_oracle_rmq(module_name="m", row_start=2, strict_safe=True, **counter)
    assert exact["row_roots"] == []
    chunks = [_chunk("m", 0, first), _chunk("m", 2, counter)]
    actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=1)
    expected = _full_v4(chunks, budget=1)
    assert actual["selected_ids"] == expected["selected_ids"]
    assert actual["receipt"]["threshold_B"] == expected["receipt"]["threshold_B"]
    assert actual["receipt"]["threshold_B_plus_1"] == expected["receipt"]["threshold_B_plus_1"]
    assert actual["receipt"]["rows_no_self_excluded_legal"] == 1
    assert actual["receipt"]["rows_no_structural_legal"] == 1
    assert actual["receipt"]["rows_pruned"] == 0
    assert actual["receipt"]["stage3_exact_rows"] == 0


def test_interval_module_alias_state_sealing_and_strict_safe_only() -> None:
    payload = _single_pair_inputs([-3.0, -2.0])
    state = ExactHeapCertificateCascadeTopB(budget=1)
    with pytest.raises(ValueError, match="row_start"):
        state.add_chunk(**_chunk("m", -1, payload))
    with pytest.raises(ValueError, match="strict_safe"):
        state.add_chunk(**_chunk("m", 0, payload), strict_safe=False)
    state.add_chunk(**_chunk("m", 0, payload, physical_id=7))
    with pytest.raises(ValueError, match="physical module id"):
        state.add_chunk(**_chunk("alias", 2, payload, physical_id=7))
    with pytest.raises(ValueError, match="logical module"):
        state.add_chunk(**_chunk("m", 2, payload, physical_id=8))
    with pytest.raises(ValueError, match="overlapping"):
        state.add_chunk(**_chunk("m", 1, payload, physical_id=7))
    first = state.finalize()
    second = state.finalize()
    assert first["receipt"] == second["receipt"]
    with pytest.raises(ValueError, match="after finalize"):
        state.add_chunk(**_chunk("m", 2, payload, physical_id=7))


def test_unpruned_rows_are_sent_to_one_dense_subset_exact_call(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _single_pair_inputs([-3.0, -2.0])
    second = _single_pair_inputs([-2.5, -2.25])
    calls: list[int] = []
    real = v7.batched_grid_young_w3_g128_row_chunk_oracle_rmq

    def wrapped(**kwargs):
        calls.append(int(kwargs["codes"].shape[0]))
        return real(**kwargs)

    monkeypatch.setattr(v7, "batched_grid_young_w3_g128_row_chunk_oracle_rmq", wrapped)
    exact_heap_certificate_cascade_from_chunks([_chunk("m", 0, first), _chunk("m", 2, second)], budget=1)
    assert calls == [2, 2]


def test_signed_scale_single_pair_and_stage_accounting() -> None:
    rng = random.Random(17)
    payload = _single_pair_inputs([rng.uniform(-5.0, -0.1) for _ in range(5)], scale=-1.0)
    chunks = [_chunk("neg", 0, _slice_payload(payload, 0, 2)), _chunk("neg", 2, _slice_payload(payload, 2, 5))]
    actual = exact_heap_certificate_cascade_from_chunks(chunks, budget=1)
    expected = _full_v4(chunks, budget=1)
    receipt = actual["receipt"]
    assert actual["selected_ids"] == expected["selected_ids"]
    assert receipt["warmstart_exact_rows"] == 2
    assert receipt["cheap_evaluated_rows"] == 3
    assert receipt["cheap_pruned_rows"] + receipt["cheap_survivor_rows"] == 3
    assert receipt["tight_pruned_rows"] + receipt["tight_survivor_rows"] == receipt["tight_evaluated_rows"]
    assert receipt["rows_pruned"] == receipt["cheap_pruned_rows"] + receipt["tight_pruned_rows"]
    assert receipt["rows_exact"] == receipt["warmstart_exact_rows"] + receipt["stage3_exact_rows"]
    assert receipt["persistent_root_record_bound"] == 2
    assert receipt["max_persistent_root_records"] <= 2
    assert receipt["witness_heap"] is False


def test_direct_full_v4_underfill_and_v7_underfill_are_explicit() -> None:
    payload = _single_pair_inputs([-2.0])
    chunks = [_chunk("m", 0, payload)]
    with pytest.raises(ValueError):
        _full_v4(chunks, budget=2)
    with pytest.raises(ValueError):
        exact_heap_certificate_cascade_from_chunks(chunks, budget=2)


def test_bound_stage_source_contract_has_no_hot_loop_host_sync_or_scalar_materialization() -> None:
    for fn in (_cheap_a1_bounds_tensorized, _tight_a3_bounds_tensorized):
        source = inspect.getsource(fn)
        assert ".item(" not in source
        assert ".tolist(" not in source
        assert ".cpu(" not in source
        loop_source = source[source.index("for ") :]
        assert ".detach(" not in loop_source
    pack_source = inspect.getsource(v7._pack_bound_rows_for_host)
    assert pack_source.count(".cpu(") == 1
    assert ".detach().cpu()" in pack_source


def test_stage_pack_transfers_once_per_stage_after_heap_full(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _single_pair_inputs([-3.0, -2.0])
    second = _single_pair_inputs([-2.5, -2.25])
    calls = 0
    real_pack = v7._pack_bound_rows_for_host

    def wrapped(bounds):
        nonlocal calls
        calls += 1
        return real_pack(bounds)

    monkeypatch.setattr(v7, "_pack_bound_rows_for_host", wrapped)
    exact_heap_certificate_cascade_from_chunks([_chunk("m", 0, first), _chunk("m", 2, second)], budget=1)
    assert calls == 2
