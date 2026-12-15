import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.code_pressure_sketch import (
    build_dense_subset_oracle_control_bundle,
    build_hash_event_bundles,
    build_random_legal_control_bundle,
    build_residual_only_control_bundle,
    build_task_only_control_bundle,
    bundle_coverage_audit,
    dense_delta_from_events,
    residual_directed_events,
    residual_directed_topk_events,
    response_inner_product,
    response_inner_product_vectorized,
    score_bundle,
    sparse_linear_response,
)


def test_residual_directed_events_are_legal_and_respect_w3_boundaries():
    codes = torch.tensor([[0, 1, 6, 7]], dtype=torch.int64)
    scales = torch.ones((1, 1))
    zeros = torch.zeros((1, 1))
    # fp below code 0 would prefer an illegal -1; fp above code 7 would prefer
    # an illegal +1.  Legal interior moves are retained.
    fp_weight = torch.tensor([[-2.0, 3.0, 4.0, 10.0]])

    events = residual_directed_events(codes, scales, zeros, fp_weight, group_size=4, hash_seed=7)

    by_column = {event.column: event for event in events}
    assert 0 not in by_column
    assert 3 not in by_column
    assert by_column[1].delta_code == 1
    assert by_column[2].delta_code == -1
    for event in events:
        edited = int(codes[event.row, event.column]) + event.delta_code
        assert 0 <= edited <= 7
        assert event.diagonal_reconstruction_gain > 0


def test_packed_w3_boundaries_roundtrip_before_event_enumeration():
    codes = (torch.arange(64).reshape(2, 32) % 8).to(torch.int64)
    packed = pack_weight_codes(codes)
    unpacked = unpack_weight_codes(packed)
    assert torch.equal(unpacked, codes)

    events = residual_directed_events(
        unpacked,
        torch.ones((1, 2)),
        torch.zeros((1, 2)),
        unpacked.float() + 1.0,
        group_size=32,
        hash_seed=11,
    )

    assert all(0 <= codes[event.row, event.column] + event.delta_code <= 7 for event in events)
    assert all(event.delta_code == 1 for event in events)
    assert {event.column for event in events}.isdisjoint({7, 15, 23, 31})


def test_sparse_response_inner_product_matches_dense_delta_equivalence():
    codes = torch.full((2, 4), 4, dtype=torch.int64)
    events = residual_directed_events(
        codes,
        torch.tensor([[0.5], [0.25]]),
        torch.zeros((2, 1)),
        torch.tensor([[3.0, 1.0, 3.0, 1.0], [1.0, 3.0, 1.0, 3.0]]),
        group_size=4,
        hash_seed=3,
    )
    bundle = build_hash_event_bundles(events, sketch_count=1, event_budget=4, row_group_budget=4, hash_seed=5)[0]
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, 1.5]])
    g = torch.tensor([[0.25, -0.5], [1.0, 0.75]])

    dense_delta = dense_delta_from_events(bundle.events, shape=codes.shape)
    dense_response = x @ dense_delta.t()
    sparse_response = sparse_linear_response(x, bundle.events, out_features=2)

    torch.testing.assert_close(sparse_response, dense_response)
    assert response_inner_product(x, g, bundle.events) == pytest.approx(float((g * dense_response).sum()))
    assert response_inner_product_vectorized(x, g, bundle.events, event_chunk_size=2) == pytest.approx(
        float((g * dense_response).sum())
    )
    scored = score_bundle(x, g, bundle)
    assert scored.task_gain == pytest.approx(-float((g * dense_response).sum()))
    assert scored.edited_codes == len(bundle.events)


def test_deterministic_weighted_hash_bundles_are_stable_and_not_residual_only():
    codes = torch.full((1, 16), 4, dtype=torch.int64)
    fp_weight = torch.arange(16, dtype=torch.float32).reshape(1, 16) * -0.25
    events = residual_directed_events(
        codes,
        torch.ones((1, 4)),
        torch.zeros((1, 4)),
        fp_weight,
        group_size=4,
        hash_seed=13,
    )
    residual = build_residual_only_control_bundle(events, event_budget=4, row_group_budget=4, hash_seed=13)
    first = build_hash_event_bundles(events, sketch_count=2, event_budget=4, row_group_budget=4, hash_seed=13)
    second = build_hash_event_bundles(events, sketch_count=2, event_budget=4, row_group_budget=4, hash_seed=13)

    assert [[event.column for event in bundle.events] for bundle in first] == [
        [event.column for event in bundle.events] for bundle in second
    ]
    assert [event.column for event in first[0].events] != [event.column for event in residual.events]
    audit = bundle_coverage_audit(events, first)
    assert audit["sketch_count"] == 2
    assert audit["coverage_ratio"] > 0
    assert audit["deterministic_hash"].startswith("blake2b")


def test_control_bundles_share_budget_and_have_expected_ranking():
    codes = torch.full((1, 8), 4, dtype=torch.int64)
    events = residual_directed_events(
        codes,
        torch.ones((1, 2)),
        torch.zeros((1, 2)),
        torch.zeros((1, 8)),
        group_size=4,
        hash_seed=19,
    )
    x = torch.eye(8)
    # Residual-directed moves are -1 here; make columns 2 and 5 task-positive.
    g = torch.zeros((8, 1))
    g[2, 0] = 10.0
    g[5, 0] = 8.0

    residual = build_residual_only_control_bundle(events, event_budget=2, row_group_budget=2, hash_seed=19)
    random_legal = build_random_legal_control_bundle(events, event_budget=2, row_group_budget=2, hash_seed=19)
    task_only = build_task_only_control_bundle(x, g, events, event_budget=2, row_group_budget=2, hash_seed=19)
    oracle = build_dense_subset_oracle_control_bundle(x, g, events, event_budget=2, row_group_budget=2, hash_seed=19)

    assert all(bundle.edited_codes == 2 for bundle in (residual, random_legal, task_only, oracle))
    assert [event.column for event in task_only.events] == [2, 5]
    assert set(event.column for event in oracle.events) == {2, 5}


def test_vectorized_topk_matches_full_enumeration_prefix_on_small_tensor():
    codes = torch.full((3, 8), 4, dtype=torch.int64)
    fp_weight = torch.arange(24, dtype=torch.float32).reshape(3, 8) * -0.1
    kwargs = dict(
        scales=torch.ones((3, 2)),
        zeros=torch.zeros((3, 2)),
        fp_weight=fp_weight,
        group_size=4,
        hash_seed=23,
    )
    full = residual_directed_events(codes, **kwargs)
    top = residual_directed_topk_events(codes, max_events=5, row_chunk_size=2, overselect_per_chunk=8, **kwargs)

    full_coords = [(event.row, event.column, event.delta_code) for event in full[:5]]
    top_coords = [(event.row, event.column, event.delta_code) for event in top]
    assert top_coords == full_coords
    assert len(top) == 5
