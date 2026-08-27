from __future__ import annotations

import pytest
import torch

import research_propagation.select_counterfactual_blocks as selection
from research_propagation.select_counterfactual_blocks import _decoder_layers
from research_propagation.select_counterfactual_blocks import normalize_candidate_block_indices


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])


def test_decoder_layers_resolves_common_causal_lm_layout() -> None:
    model = TinyModel()
    assert _decoder_layers(model) is model.model.layers


class TwoBlockModel(torch.nn.Module):
    def __init__(self, values: tuple[float, float]) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1, bias=False) for _ in values]
        )
        with torch.no_grad():
            for layer, value in zip(self.model.layers, values, strict=True):
                layer.weight.fill_(value)


@pytest.fixture
def interacting_nll(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_mean_nll(
        model: torch.nn.Module,
        segments: list[torch.Tensor],
        device: torch.device,
    ) -> float:
        del segments, device
        values = [float(layer.weight.item()) for layer in _decoder_layers(model)]
        first, second = values
        return 10.0 - first - second + 3.0 * first * second

    monkeypatch.setattr(selection, "mean_nll", fake_mean_nll)


@pytest.mark.parametrize(
    ("mode", "expected_blocks", "expected_order"),
    [
        ("conditional_forward", [0], [0, 1]),
        ("conditional_reverse", [1], [1, 0]),
    ],
)
def test_conditional_selection_rejects_harmful_interaction(
    interacting_nll: None,
    mode: str,
    expected_blocks: list[int],
    expected_order: list[int],
) -> None:
    anchor = TwoBlockModel((0.0, 0.0))
    candidate = TwoBlockModel((1.0, 1.0))

    summary = selection.select_blocks(
        anchor,
        candidate,
        [],
        device=torch.device("cpu"),
        min_nll_improvement=1e-5,
        selection_mode=mode,
    )

    assert summary["accepted_blocks"] == expected_blocks
    assert summary["evaluation_order"] == expected_order
    assert summary["initial_nll"] == pytest.approx(10.0)
    assert summary["final_nll"] == pytest.approx(9.0)


def test_independent_merge_exposes_non_additive_block_scores(
    interacting_nll: None,
) -> None:
    anchor = TwoBlockModel((0.0, 0.0))
    candidate = TwoBlockModel((1.0, 1.0))

    summary = selection.select_blocks(
        anchor,
        candidate,
        [],
        device=torch.device("cpu"),
        min_nll_improvement=1e-5,
        selection_mode="independent_merge",
    )

    assert summary["accepted_blocks"] == [0, 1]
    assert summary["initial_nll"] == pytest.approx(10.0)
    assert summary["final_nll"] == pytest.approx(11.0)
    assert summary["relative_ppl_improvement"] < 0.0


def test_select_blocks_rejects_unknown_mode(interacting_nll: None) -> None:
    with pytest.raises(ValueError, match="unsupported selection mode"):
        selection.select_blocks(
            TwoBlockModel((0.0, 0.0)),
            TwoBlockModel((1.0, 1.0)),
            [],
            device=torch.device("cpu"),
            min_nll_improvement=1e-5,
            selection_mode="unknown",
        )


def test_conditional_selection_honors_candidate_shortlist(
    interacting_nll: None,
) -> None:
    summary = selection.select_blocks(
        TwoBlockModel((0.0, 0.0)),
        TwoBlockModel((1.0, 1.0)),
        [],
        device=torch.device("cpu"),
        min_nll_improvement=1e-5,
        selection_mode="conditional_forward",
        candidate_block_indices=[1],
    )

    assert summary["evaluation_order"] == [1]
    assert summary["accepted_blocks"] == [1]


def test_candidate_shortlist_validation() -> None:
    assert normalize_candidate_block_indices([], 3) == []
    assert normalize_candidate_block_indices([2, 0], 3) == [0, 2]
    with pytest.raises(ValueError, match="unique"):
        normalize_candidate_block_indices([1, 1], 3)
    with pytest.raises(ValueError, match="out of range"):
        normalize_candidate_block_indices([3], 3)


def test_counterfactual_risk_accepts_pareto_safe_improvement() -> None:
    decision = selection.accept_counterfactual_risk(
        current={
            "mean_nll": 2.0,
            "mean_margin_violation": 0.6,
            "confident_flips": 20,
        },
        proposed={
            "mean_nll": 1.9,
            "mean_margin_violation": 0.59,
            "confident_flips": 19,
        },
        min_nll_improvement=1e-5,
        max_margin_violation_regression=0.0,
        max_confident_flip_increase=0,
    )

    assert decision["accepted"] is True
    assert all(decision["checks"].values())


def test_counterfactual_risk_rejects_teacher_margin_regression() -> None:
    decision = selection.accept_counterfactual_risk(
        current={
            "mean_nll": 2.0,
            "mean_margin_violation": 0.6,
            "confident_flips": 20,
        },
        proposed={
            "mean_nll": 1.9,
            "mean_margin_violation": 0.6001,
            "confident_flips": 19,
        },
        min_nll_improvement=1e-5,
        max_margin_violation_regression=0.0,
        max_confident_flip_increase=0,
    )

    assert decision["accepted"] is False
    assert decision["checks"]["teacher_margin"] is False


def test_counterfactual_risk_rejects_additional_confident_flip() -> None:
    decision = selection.accept_counterfactual_risk(
        current={
            "mean_nll": 2.0,
            "mean_margin_violation": 0.6,
            "confident_flips": 20,
        },
        proposed={
            "mean_nll": 1.9,
            "mean_margin_violation": 0.59,
            "confident_flips": 21,
        },
        min_nll_improvement=1e-5,
        max_margin_violation_regression=0.0,
        max_confident_flip_increase=0,
    )

    assert decision["accepted"] is False
    assert decision["checks"]["confident_flips"] is False


def test_counterfactual_risk_preserves_nll_only_compatibility() -> None:
    decision = selection.accept_counterfactual_risk(
        current={"mean_nll": 2.0},
        proposed={"mean_nll": 1.9},
        min_nll_improvement=1e-5,
        max_margin_violation_regression=0.0,
        max_confident_flip_increase=0,
    )

    assert decision["accepted"] is True
    assert decision["checks"] == {"nll": True}
