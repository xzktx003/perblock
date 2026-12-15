import math

import pytest
import torch

from research_propagation.evaluate_acquisition_prediction import reject_test_fields
from research_propagation.probe_anchor_referenced_finite_events import (
    AFEC_HORIZONS,
    AFEC_METHOD,
    afec_block_summary_rows,
    afec_rows_for_projected_horizon,
    afec_score_for_selected_horizon,
    all_projection_alphas_zero,
    anchor_reference_response,
    build_afec_summary_payload,
    choose_afec_horizon_by_reconstruction,
    cumulative_afec_horizon_lrs,
    make_afec_row,
    score_afec_blocks,
    validate_qdq_projection,
)


def test_cumulative_lr_supports_horizon_zero():
    lrs = cumulative_afec_horizon_lrs(AFEC_HORIZONS, steps=50, peak_lr=0.02, eta_min_ratio=0.05)
    assert list(lrs) == [0, 1, 8, 25, 50]
    assert lrs[0] == pytest.approx(0.0)
    assert 0.0 < lrs[1] < lrs[8] < lrs[25] < lrs[50]


def test_anchor_reference_and_total_gain_formula():
    anchor_record = {
        "anchor_output": torch.tensor([[2.0, -1.0]]),
        "gradient": torch.tensor([[3.0, 4.0]]),
    }
    reference = anchor_reference_response(anchor_record, device=torch.device("cpu"))
    assert reference == pytest.approx(-2.0)
    row = make_afec_row(
        block=3,
        fold=1,
        horizon=0,
        reconstruction_loss=0.5,
        candidate_response=5.0,
        anchor_reference=reference,
        h0_reconstruction_loss=0.5,
        h0_candidate_response=5.0,
        qdq_projection_count=0,
    )
    assert row["score"] == pytest.approx(7.0)
    assert row["total_anchor_gain"] == pytest.approx(7.0)
    assert row["event_increment"] == pytest.approx(0.0)


def test_horizon_zero_can_be_selected_and_scored_by_min_fold_total_gain():
    rows = []
    for fold, total_gain in [(0, 2.0), (1, 1.5)]:
        rows.append(make_afec_row(
            block=0,
            fold=fold,
            horizon=0,
            reconstruction_loss=1.0,
            candidate_response=total_gain,
            anchor_reference=0.0,
            h0_reconstruction_loss=1.0,
            h0_candidate_response=total_gain,
            qdq_projection_count=0,
        ))
    for horizon in (1, 8, 25, 50):
        for fold in (0, 1):
            rows.append(make_afec_row(
                block=0,
                fold=fold,
                horizon=horizon,
                reconstruction_loss=2.0 + horizon,
                candidate_response=99.0,
                anchor_reference=0.0,
                h0_reconstruction_loss=1.0,
                h0_candidate_response=2.0,
                qdq_projection_count=7,
            ))
    selected = choose_afec_horizon_by_reconstruction(rows)
    assert selected == 0
    assert afec_score_for_selected_horizon(rows, selected) == pytest.approx(1.5)


def test_reconstruction_worse_than_h0_invalidates_selected_horizon():
    rows = [
        make_afec_row(block=0, fold=0, horizon=0, reconstruction_loss=1.0, candidate_response=1.0, anchor_reference=0.0, h0_reconstruction_loss=1.0, h0_candidate_response=1.0, qdq_projection_count=0),
        make_afec_row(block=0, fold=1, horizon=0, reconstruction_loss=1.0, candidate_response=1.0, anchor_reference=0.0, h0_reconstruction_loss=1.0, h0_candidate_response=1.0, qdq_projection_count=0),
        make_afec_row(block=0, fold=0, horizon=8, reconstruction_loss=1.0, candidate_response=10.0, anchor_reference=0.0, h0_reconstruction_loss=1.0, h0_candidate_response=1.0, qdq_projection_count=7),
        make_afec_row(block=0, fold=1, horizon=8, reconstruction_loss=1.01, candidate_response=10.0, anchor_reference=0.0, h0_reconstruction_loss=1.0, h0_candidate_response=1.0, qdq_projection_count=7),
    ]
    assert afec_score_for_selected_horizon(rows, 8) == -math.inf


def test_zero_state_reuses_h0_rows_without_calling_forward():
    h0_rows = [
        make_afec_row(block=4, fold=0, horizon=0, reconstruction_loss=1.0, candidate_response=3.0, anchor_reference=1.0, h0_reconstruction_loss=1.0, h0_candidate_response=3.0, qdq_projection_count=0),
        make_afec_row(block=4, fold=1, horizon=0, reconstruction_loss=2.0, candidate_response=5.0, anchor_reference=4.0, h0_reconstruction_loss=2.0, h0_candidate_response=5.0, qdq_projection_count=0),
    ]
    assert all_projection_alphas_zero([{"alpha": 0.0, "projected_ratio": 0.0}, {"alpha": 0, "projected_ratio": 0.0}])

    def forbidden_forward(*_args, **_kwargs):
        raise AssertionError("zero projection must not run virtual forward")

    source_contexts = [[{"unused": 0}], [{"unused": 1}]]
    anchor_contexts = [[{"unused": 0}], [{"unused": 1}]]
    baselines = [
        {"reconstruction_loss": 1.0, "candidate_response": 3.0, "anchor_reference_response": 1.0},
        {"reconstruction_loss": 2.0, "candidate_response": 5.0, "anchor_reference_response": 4.0},
    ]
    reused, counts = afec_rows_for_projected_horizon(
        torch.nn.Identity(),
        source_contexts,
        anchor_contexts,
        block_index=0,
        horizon=25,
        qdq_rows=[{"alpha": 0.0, "projected_ratio": 0.0} for _ in range(7)],
        h0_rows=h0_rows,
        baselines=baselines,
        device=torch.device("cpu"),
        measure_fn=forbidden_forward,
    )
    assert [row["horizon"] for row in reused] == [25, 25]
    assert all(row["reused_h0"] for row in reused)
    assert [row["score"] for row in reused] == pytest.approx([2.0, 1.0])
    assert [row["event_increment"] for row in reused] == pytest.approx([0.0, 0.0])
    assert counts["virtual_source_forward"] == 0
    assert counts["virtual_anchor_forward"] == 0
    assert counts["zero_projection_skipped_fold_evaluations"] == 2


def test_event_increment_is_distinct_from_total_gain():
    row = make_afec_row(
        block=1,
        fold=0,
        horizon=8,
        reconstruction_loss=0.9,
        candidate_response=11.0,
        anchor_reference=7.0,
        h0_reconstruction_loss=1.0,
        h0_candidate_response=10.0,
        qdq_projection_count=7,
    )
    assert row["score"] == pytest.approx(4.0)
    assert row["total_anchor_gain"] == pytest.approx(4.0)
    assert row["event_increment"] == pytest.approx(1.0)
    assert row["score"] != pytest.approx(row["event_increment"])


def test_projection_validation_rejects_nonfinite_or_oversized_ratios():
    validate_qdq_projection([{"alpha": 0.2, "projected_ratio": 0.1}])
    with pytest.raises(RuntimeError, match="no per-layer"):
        validate_qdq_projection([])
    with pytest.raises(ValueError, match="must be finite"):
        validate_qdq_projection([{"alpha": 0.0, "projected_ratio": float("nan")}])
    with pytest.raises(RuntimeError, match="exceeds"):
        validate_qdq_projection([{"alpha": 0.0, "projected_ratio": 0.10001}])
    with pytest.raises(KeyError, match="contain alpha"):
        validate_qdq_projection([{"projected_ratio": 0.0}])
    with pytest.raises(KeyError, match="contain alpha"):
        all_projection_alphas_zero([{"projected_ratio": 0.0}])


def test_score_afec_blocks_uses_positive_total_gain_then_riub_fallback():
    block_rows = {
        0: [
            make_afec_row(block=0, fold=fold, horizon=horizon, reconstruction_loss=1.0 + horizon, candidate_response=2.0 + fold, anchor_reference=0.5, h0_reconstruction_loss=1.0, h0_candidate_response=2.0 + fold, qdq_projection_count=0 if horizon == 0 else 7)
            for horizon in AFEC_HORIZONS
            for fold in (0, 1)
        ],
        1: [
            make_afec_row(block=1, fold=fold, horizon=horizon, reconstruction_loss=1.0, candidate_response=-1.0, anchor_reference=0.0, h0_reconstruction_loss=1.0, h0_candidate_response=-1.0, qdq_projection_count=0 if horizon == 0 else 7)
            for horizon in AFEC_HORIZONS
            for fold in (0, 1)
        ],
    }
    result = score_afec_blocks(block_rows, [1], count=2)
    assert result["per_block"][0]["selected_horizon"] == 0
    assert result["per_block"][0]["score"] == pytest.approx(1.5)
    assert result["selected_blocks"] == [0, 1]
    assert result["afec_blocks"] == [0]
    assert result["riub_fallback_count"] == 1


def test_afec_schema_is_evaluator_compatible_and_method_v2():
    selected = {"selected_blocks": [0, 1], "afec_blocks": [0], "fallback_blocks": [1], "riub_fallback_count": 1}
    rows = afec_block_summary_rows(
        {0: {"selected_horizon": 0, "score": 1.25}, 1: {"selected_horizon": 8, "score": -math.inf}},
        [2.0, 3.0],
        {0: 0.25, 1: 0.5},
        {0: 0.5, 1: 0.707},
    )
    payload = build_afec_summary_payload(
        selected=selected,
        rows=rows,
        elapsed_seconds=12.0,
        configuration={"selected_count": 2, "horizons": list(AFEC_HORIZONS)},
        audit_extra={"counts": {"virtual_source_forward": 4}, "construction_input_sha256": "abc"},
    )
    reject_test_fields(payload)
    assert payload["method"] == AFEC_METHOD
    assert payload["configuration"]["selected_count"] == 2
    assert payload["configuration"]["horizons"][0] == 0
    assert payload["selected_blocks"] == [0, 1]
    assert payload["selection"]["afec_blocks"] == [0]
    assert payload["selection"]["riub_fallback_count"] == 1
    assert payload["audit"]["optimizer_updates_executed"] == 0
    assert payload["audit"]["model_checkpoint_written"] is False
    assert payload["validation_or_test_input"] is None
    assert rows[1]["acquisition_score"] == pytest.approx(-1.0e30)
