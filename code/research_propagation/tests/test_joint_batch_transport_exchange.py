from __future__ import annotations

from research_propagation.joint_batch_transport_exchange import solve_scalarized_batch_exchange
from research_propagation.root_lattice_code_transport import TransportCandidate


def _candidate(name: str, row: int) -> TransportCandidate:
    module = "model.layers.0.self_attn.v_proj"
    return TransportCandidate(
        id=name,
        coord_a=(module, row, 0, row * 2),
        coord_b=(module, row, 0, row * 2 + 1),
        direction_a=1,
        direction_b=-1,
        conflict_keys=(f"row:{module}:{row}",),
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


def test_joint_batch_finds_compensating_set_not_decomposable_into_safe_singletons() -> None:
    candidates = [_candidate("b0", 0), _candidate("b1", 1), _candidate("a0", 0), _candidate("a1", 1)]
    anchor = {"b0": (0.0, 0.0), "b1": (0.0, 0.0), "a0": (-3.0, 1.0), "a1": (1.0, -3.0)}
    reached = {"b0": (0.0, 0.0), "b1": (0.0, 0.0), "a0": (-3.0, 1.0), "a1": (1.0, -3.0)}
    result = solve_scalarized_batch_exchange(
        candidates,
        base_ids=("b0", "b1"),
        anchor_scores_by_id=anchor,
        reached_scores_by_id=reached,
        weights=((1.0, 1.0, 1.0, 1.0),),
        max_additions=2,
    )
    assert result is not None
    assert result.added_ids == ("a0", "a1")
    assert result.four_delta == (-2.0, -2.0, -2.0, -2.0)
    assert result.safe_matching_size == 0
    assert result.aggregate_compensation_required is True
