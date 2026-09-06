from __future__ import annotations

import torch

from research_propagation.select_interaction_risk_blocks import (
    discrete_pair_interaction,
    parse_args,
    predict_subset_risk,
    search_quadratic_subsets,
    stratified_prediction_sample,
    substituted_blocks,
)
from research_propagation.select_counterfactual_blocks import _decoder_layers


def test_cli_can_skip_intermediate_checkpoint(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "select_interaction_risk_blocks.py",
            "--anchor",
            "anchor",
            "--candidate",
            "candidate",
            "--teacher",
            "teacher",
            "--output-dir",
            "unused",
            "--selection-output",
            "selection.json",
            "--skip-save-model",
        ],
    )

    assert parse_args().skip_save_model is True


def _risk(nll: float, margin: float = 0.2, flips: int = 3) -> dict[str, float | int]:
    return {
        "mean_nll": nll,
        "mean_margin_violation": margin,
        "confident_flips": flips,
    }


def test_discrete_interaction_finds_a_pair_of_harmful_singletons_that_is_beneficial() -> None:
    baseline = _risk(2.0)
    left = _risk(2.1)
    right = _risk(2.1)
    pair = _risk(1.8)
    interaction = discrete_pair_interaction(pair, left, right, baseline)

    assert abs(interaction["mean_nll"] + 0.4) < 1e-12
    singleton_deltas = {
        0: {"mean_nll": 0.1, "mean_margin_violation": 0.0, "confident_flips": 0.0},
        1: {"mean_nll": 0.1, "mean_margin_violation": 0.0, "confident_flips": 0.0},
    }
    interactions = {(0, 1): interaction}
    predicted = predict_subset_risk(
        [0, 1], baseline, singleton_deltas, interactions
    )
    assert abs(predicted["mean_nll"] - 1.8) < 1e-12

    candidates = search_quadratic_subsets(
        [0, 1],
        baseline,
        singleton_deltas,
        interactions,
        max_set_size=2,
        beam_width=2,
        min_nll_improvement=1e-5,
        max_margin_violation_regression=0.0,
        max_confident_flip_increase=0,
    )
    assert candidates[0]["blocks"] == [0, 1]


class TinyModel(torch.nn.Module):
    def __init__(self, values: tuple[float, ...]) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1, bias=False) for _ in values]
        )
        with torch.no_grad():
            for layer, value in zip(self.model.layers, values, strict=True):
                layer.weight.fill_(value)


def test_substitution_context_restores_the_exact_anchor_modules() -> None:
    anchor = TinyModel((0.0, 0.0, 0.0))
    candidate = TinyModel((1.0, 2.0, 3.0))
    original_ids = [id(layer) for layer in _decoder_layers(anchor)]

    with substituted_blocks(anchor, candidate, [0, 2], torch.device("cpu")):
        assert [float(layer.weight.item()) for layer in _decoder_layers(anchor)] == [
            1.0,
            0.0,
            3.0,
        ]

    assert [id(layer) for layer in _decoder_layers(anchor)] == original_ids
    assert [float(layer.weight.item()) for layer in _decoder_layers(anchor)] == [
        0.0,
        0.0,
        0.0,
    ]


def test_exact_budget_is_stratified_across_set_cardinalities() -> None:
    predictions = [
        {"blocks": list(range(size)), "predicted_risk": {"mean_nll": float(rank)}}
        for rank in range(4)
        for size in range(1, 5)
    ]

    selected = stratified_prediction_sample(predictions, budget=10)

    sizes = [len(item["blocks"]) for item in selected]
    assert sizes == [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
