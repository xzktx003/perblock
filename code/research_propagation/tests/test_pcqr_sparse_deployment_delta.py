from __future__ import annotations

import dataclasses

import pytest
import torch

from research_propagation.pcqr_sparse_deployment_delta import (
    affected_group_keys,
    build_sparse_deployment_delta,
    sparse_delta_certificate_hash,
    sparse_output_tangent,
    validate_sparse_deployment_delta,
)
from research_propagation.pcqr_v11_global_transaction import materialize_route_certificate
from research_propagation.run_pcqr_v11_block28_pilot import (
    _route_from_streaming_statistics,
    _synthetic_state,
)


def _case():
    state = _synthetic_state(0)
    route, _accumulator = _route_from_streaming_statistics("synthetic.module", state)
    assert route.routable
    return state, route


def test_sparse_delta_matches_dense_materialization_and_output_tangent() -> None:
    state, route = _case()
    certificate = build_sparse_deployment_delta(state, route)

    assert certificate.full_candidate_weight_tensors == 0
    assert certificate.materialization_calls == 0
    assert certificate.candidate_checkpoint_bytes == 0
    assert certificate.affected_groups == affected_group_keys(
        route.selected_code_indices,
        route.selected_scale_group_indices,
        in_features=certificate.in_features,
        groups=state.current.scales.shape[1],
        group_size=certificate.group_size,
    )
    assert certificate.affected_group_count < state.current.scales.numel()
    assert certificate.sparse_delta_value_bytes < certificate.dense_candidate_weight_bytes_avoided
    validate_sparse_deployment_delta(certificate, state=state, route=route)

    # Dense candidate construction is an independent test oracle only; it is
    # not called by the sparse builder or production tangent path.
    dense_trial = materialize_route_certificate(state, route)
    dense_delta = dense_trial.hard_weight.double() - state.current.hard_weight.double()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260916)
    x = torch.randn((2, 3, certificate.in_features), generator=generator, dtype=torch.float64)
    sparse = sparse_output_tangent(x, certificate)
    dense = x @ dense_delta.t()
    assert torch.allclose(sparse, dense, rtol=0.0, atol=1e-12)


def test_sparse_builder_handles_code_and_scale_overlap_in_one_group() -> None:
    state, route = _case()
    certificate = build_sparse_deployment_delta(state, route)
    expected = set(
        affected_group_keys(
            route.selected_code_indices,
            route.selected_scale_group_indices,
            in_features=certificate.in_features,
            groups=state.current.scales.shape[1],
            group_size=certificate.group_size,
        )
    )
    assert set(certificate.affected_groups) == expected
    assert len(certificate.group_records) == len(expected)
    assert all(len(record.delta_values_hex) == certificate.group_size for record in certificate.group_records)


def test_resigned_delta_payload_and_cost_tampering_fail() -> None:
    state, route = _case()
    certificate = build_sparse_deployment_delta(state, route)
    first = certificate.group_records[0]
    changed_values = list(first.delta_values_hex)
    changed_values[0] = float(123.0).hex()
    changed_record = dataclasses.replace(first, delta_values_hex=tuple(changed_values), record_hash="")
    from research_propagation.pcqr_sparse_deployment_delta import sparse_group_hash

    changed_record = dataclasses.replace(changed_record, record_hash=sparse_group_hash(changed_record))
    attacked = dataclasses.replace(
        certificate,
        group_records=(changed_record, *certificate.group_records[1:]),
        certificate_hash="",
    )
    attacked = dataclasses.replace(attacked, certificate_hash=sparse_delta_certificate_hash(attacked))
    with pytest.raises(ValueError, match="differs"):
        validate_sparse_deployment_delta(attacked, state=state, route=route)

    cost_attack = dataclasses.replace(
        certificate,
        full_candidate_weight_tensors=1,
        certificate_hash="",
    )
    cost_attack = dataclasses.replace(
        cost_attack,
        certificate_hash=sparse_delta_certificate_hash(cost_attack),
    )
    with pytest.raises(ValueError, match="materialization"):
        validate_sparse_deployment_delta(cost_attack, state=state, route=route)


def test_geometry_helper_rejects_invalid_layout() -> None:
    with pytest.raises(ValueError, match="geometry"):
        affected_group_keys((0,), (), in_features=10, groups=3, group_size=4)
