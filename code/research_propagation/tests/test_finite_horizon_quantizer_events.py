import math

import pytest
import torch

import research_propagation.probe_finite_horizon_quantizer_events as fhqe
from research_propagation.evaluate_acquisition_prediction import reject_test_fields
from research_propagation.evaluate_finite_horizon_quantizer_events import audit as audit_fhqe
from research_propagation.probe_finite_horizon_quantizer_events import (
    HORIZONS,
    accumulate_linear_imatrix_from_contexts,
    align_qdq_weight_and_importance,
    build_evaluator_summary_payload,
    choose_horizon_by_reconstruction,
    conservative_event_score,
    cosine_lr_schedule,
    cumulative_horizon_lrs,
    measure_fold,
    project_wrapped_block_qdq,
    reconstruction_for_source_fold,
    consumer_for_anchor_fold,
    require_finite,
    score_block_events,
    select_blocks_with_riub_fallback,
    sign_consistency_fraction,
    stable_sign_direction,
)


def test_cosine_lr_cumulative_horizons_are_monotone_and_real_schedule():
    schedule = cosine_lr_schedule(50, peak_lr=0.02, eta_min_ratio=0.05)
    assert len(schedule) == 50
    assert schedule[0] == pytest.approx(0.02)
    assert schedule[-1] > 0.001
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0.001)
    torch_lrs = []
    for _ in range(50):
        torch_lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert schedule == pytest.approx(torch_lrs)
    cumulative = cumulative_horizon_lrs(HORIZONS, steps=50, peak_lr=0.02, eta_min_ratio=0.05)
    assert list(cumulative) == [1, 8, 25, 50]
    assert cumulative[1] == pytest.approx(schedule[0])
    assert cumulative[1] < cumulative[8] < cumulative[25] < cumulative[50]
    assert cumulative[50] == pytest.approx(sum(schedule))


def test_stable_sign_direction_requires_two_fold_sign_agreement():
    a = torch.tensor([2.0, -3.0, 0.0, 4.0, -5.0])
    b = torch.tensor([1.0, -0.5, 7.0, -2.0, 0.0])
    direction = stable_sign_direction(a, b)
    torch.testing.assert_close(direction, torch.tensor([-1.0, 1.0, 0.0, 0.0, 0.0]))
    assert sign_consistency_fraction(a, b) == pytest.approx(2 / 5)
    with pytest.raises(ValueError, match="matching shape"):
        stable_sign_direction(torch.ones(2), torch.ones(3))


def test_choose_horizon_uses_mean_reconstruction_loss_with_stable_tie_break():
    rows = []
    for horizon, losses in [(1, [3.0, 3.0]), (8, [2.0, 4.0]), (25, [1.0, 1.5]), (50, [1.0, 1.5])]:
        for fold, loss in enumerate(losses):
            rows.append({"horizon": horizon, "fold": fold, "reconstruction_loss": loss, "delta_reconstruction": 0.0, "delta_consumer": 0.0})
    assert choose_horizon_by_reconstruction(rows) == 25


def test_conservative_event_score_requires_nonnegative_reconstruction_gain():
    rows = [
        {"horizon": 8, "fold": 0, "delta_reconstruction": 0.1, "delta_consumer": 2.0},
        {"horizon": 8, "fold": 1, "delta_reconstruction": 0.0, "delta_consumer": 1.5},
    ]
    assert conservative_event_score(rows, 8) == pytest.approx(1.5)
    bad = rows + [{"horizon": 25, "fold": 0, "delta_reconstruction": -0.01, "delta_consumer": 99.0}]
    assert conservative_event_score(bad, 25) == -math.inf


def test_select_blocks_with_riub_fallback_records_fallbacks():
    scores = {0: 3.0, 1: -0.01, 2: 1.0, 3: 2.0}
    result = select_blocks_with_riub_fallback(scores, [1, 4, 5, 0], count=4)
    assert result["selected_blocks"] == [0, 3, 2, 1]
    assert result["fallback_blocks"] == [1]
    assert result["fallback_count"] == 1
    with pytest.raises(ValueError, match="fill"):
        select_blocks_with_riub_fallback({0: float("-inf")}, [], count=1)


def test_align_qdq_weight_uses_padded_shape():
    layer = torch.nn.Linear(3, 2, bias=False)
    layer.group_size = 4
    value = torch.zeros(2, 4)
    weight, importance, transposed = align_qdq_weight_and_importance(layer, value, torch.ones(3))
    assert tuple(weight.shape) == (2, 4)
    assert transposed is False
    torch.testing.assert_close(importance, torch.tensor([1.0, 1.0, 1.0, 0.0]))


def test_project_wrapped_block_qdq_does_not_apply_alpha_twice(monkeypatch):
    class FakeWrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.orig_layer = torch.nn.Linear(3, 2, bias=False)
            self.orig_layer.bits = 3
            self.orig_layer.group_size = 4
            self.params = {
                "value": torch.nn.Parameter(torch.ones(2, 4)),
                "max_scale": torch.nn.Parameter(torch.ones(2, 4) * 2),
            }
            self.init_scale = 1.0

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fake = FakeWrapped()

    calls = {}

    def fake_project(_weight, rounding, scale, **_kwargs):
        calls["shape"] = tuple(_weight.shape)
        with torch.no_grad():
            rounding.mul_(0.5)
            scale.copy_(1.0 + 0.5 * (scale - 1.0))
        return fhqe.project_symmetric_qdq_displacement_budget.__annotations__.get("return", object)

    class Result:
        def __init__(self):
            self.alpha = 0.5
            self.candidate_ratio = 0.2
            self.projected_ratio = 0.1
            self.sampled_weights = 8
            self.projected = True

    def fake_project_result(_weight, rounding, scale, **_kwargs):
        fake_project(_weight, rounding, scale, **_kwargs)
        return Result()

    monkeypatch.setattr(fhqe, "project_symmetric_qdq_displacement_budget", fake_project_result)
    block = Block()
    diagnostics = project_wrapped_block_qdq(block)
    assert calls["shape"] == (2, 4)
    torch.testing.assert_close(block.fake.params["value"], torch.ones(2, 4) * 0.5)
    torch.testing.assert_close(block.fake.params["max_scale"], torch.ones(2, 4) * 1.5)
    assert diagnostics[0]["projected_ratio"] == pytest.approx(0.1)


def test_measure_fold_separates_source_reconstruction_and_anchor_consumer_context():
    class ScaleBlock(torch.nn.Module):
        def forward(self, x):
            return x * 2

    block = ScaleBlock()
    source_record = {"args": (torch.tensor([[1.0]]),), "kwargs": {}, "source_output": torch.tensor([[2.0]])}
    anchor_record = {"args": (torch.tensor([[3.0]]),), "kwargs": {}, "gradient": torch.tensor([[1.0]])}
    result = measure_fold(block, source_record, anchor_record, device=torch.device("cpu"), create_graph=False)
    assert result["reconstruction_loss"] == pytest.approx(0.0)
    assert result["consumer_response"] == pytest.approx(-6.0)


def test_reconstruction_uses_huber_not_mse_and_virtual_path_has_no_graph():
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x

    record = {"args": (torch.tensor([[3.0]]),), "kwargs": {}, "source_output": torch.tensor([[0.0]])}
    train = reconstruction_for_source_fold(Identity(), record, device=torch.device("cpu"), create_graph=True)
    virtual = reconstruction_for_source_fold(Identity(), record, device=torch.device("cpu"), create_graph=False)
    assert train["reconstruction_loss"] == pytest.approx(2.5)
    assert train["reconstruction_tensor"].requires_grad is False  # input has no grad in this tiny fixture
    assert "reconstruction_tensor" not in virtual
    assert virtual["reconstruction_loss"] == pytest.approx(2.5)
    assert virtual["reconstruction_loss"] != pytest.approx(9.0)


def test_consumer_anchor_measurement_uses_no_grad_and_require_finite():
    class Scale(torch.nn.Module):
        def forward(self, x):
            assert torch.is_grad_enabled() is False
            return x * 2

    anchor_record = {"args": (torch.tensor([[2.0]]),), "kwargs": {}, "gradient": torch.tensor([[3.0]])}
    assert consumer_for_anchor_fold(Scale(), anchor_record, device=torch.device("cpu")) == pytest.approx(-12.0)
    with pytest.raises(ValueError, match="must be finite"):
        require_finite(float("nan"), name="bad")


def test_score_block_events_combines_horizon_score_and_fallback():
    block_rows = {
        0: [
            {"horizon": 1, "fold": 0, "reconstruction_loss": 2.0, "delta_reconstruction": 0.1, "delta_consumer": 1.0},
            {"horizon": 1, "fold": 1, "reconstruction_loss": 2.0, "delta_reconstruction": 0.2, "delta_consumer": 0.5},
            {"horizon": 8, "fold": 0, "reconstruction_loss": 3.0, "delta_reconstruction": 0.2, "delta_consumer": 9.0},
            {"horizon": 8, "fold": 1, "reconstruction_loss": 3.0, "delta_reconstruction": 0.2, "delta_consumer": 9.0},
            {"horizon": 25, "fold": 0, "reconstruction_loss": 4.0, "delta_reconstruction": 0.2, "delta_consumer": 9.0},
            {"horizon": 25, "fold": 1, "reconstruction_loss": 4.0, "delta_reconstruction": 0.2, "delta_consumer": 9.0},
            {"horizon": 50, "fold": 0, "reconstruction_loss": 5.0, "delta_reconstruction": 0.2, "delta_consumer": 9.0},
            {"horizon": 50, "fold": 1, "reconstruction_loss": 5.0, "delta_reconstruction": 0.2, "delta_consumer": 9.0},
        ],
        1: [
            {"horizon": h, "fold": f, "reconstruction_loss": 1.0, "delta_reconstruction": -1.0, "delta_consumer": 10.0}
            for h in HORIZONS for f in (0, 1)
        ],
    }
    result = score_block_events(block_rows, [1, 2], count=2)
    assert result["per_block"][0]["selected_horizon"] == 1
    assert result["per_block"][0]["score"] == pytest.approx(0.5)
    assert result["selected_blocks"] == [0, 1]
    assert result["fallback_count"] == 1


def test_accumulate_linear_imatrix_uses_both_source_folds_before_wrap():
    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.linear(x)

    block = TinyBlock()
    fold0 = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]]])
    fold1 = torch.tensor([[[2.0, 0.0, 1.0]]])
    records = [{"args": (fold0,), "kwargs": {}}, {"args": (fold1,), "kwargs": {}}]
    imatrix = accumulate_linear_imatrix_from_contexts(block, records, device=torch.device("cpu"))
    expected = torch.tensor([1.0**2 + 0.0**2 + 2.0**2, 2.0**2 + 1.0**2 + 0.0**2, 3.0**2 + 0.0**2 + 1.0**2])
    torch.testing.assert_close(imatrix["linear"], expected)
    assert hasattr(block.linear, "imatrix")
    torch.testing.assert_close(block.linear.imatrix.cpu(), expected)


def test_evaluator_schema_payload_has_allowed_fields_and_required_scores():
    selected = {"selected_blocks": [0, 1], "fhqe_blocks": [0], "fallback_blocks": [1], "riub_fallback_count": 1}
    rows = [
        {"block": 0, "acquisition_score": 1.0, "repair_upper_bound_mean": 2.0, "reconstruction_norm_mean": 3.0},
        {"block": 1, "acquisition_score": fhqe.INVALID_SCORE_SENTINEL, "repair_upper_bound_mean": 1.0, "reconstruction_norm_mean": 4.0},
    ]
    payload = build_evaluator_summary_payload(selected=selected, rows=rows, elapsed_seconds=1.0, configuration={"selected_count": 2})
    reject_test_fields(payload)
    assert payload["method"] == "FHQE-stable-first-passage-v1"
    assert payload["configuration"]["selected_count"] == 2
    assert payload["selected_blocks"] == [0, 1]
    assert payload["selection"]["riub_fallback_count"] == 1
    assert payload["audit"]["optimizer_updates_executed"] == 0
    assert payload["audit"]["model_checkpoint_written"] is False
    oracle = {"blocks": [{"block": 0, "gain": 1.0}, {"block": 1, "gain": 0.0}]}
    full = {"candidate_generation_cost": {"block_wall_seconds": [{"elapsed_seconds": 2.0}, {"elapsed_seconds": 2.0}]}}
    v37 = {"cost": {"probe_seconds": 10.0, "candidate_generation_seconds": 10.0}}
    audited = audit_fhqe(payload, oracle, full, v37, budget=2)
    assert audited["selection"]["riub_fallback_count"] == 1
