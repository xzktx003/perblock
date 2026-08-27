from __future__ import annotations

import pytest
import torch

import research_propagation.screen_counterfactual_blocks as screening
from research_propagation.select_counterfactual_blocks import _decoder_layers


class ThreeBlockModel(torch.nn.Module):
    def __init__(self, values: tuple[float, float, float]) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1, bias=False) for _ in values]
        )
        with torch.no_grad():
            for layer, value in zip(self.model.layers, values, strict=True):
                layer.weight.fill_(value)


def test_independent_screen_restores_anchor_and_keeps_only_pareto_safe_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_risk(
        model: torch.nn.Module,
        segments: list[torch.Tensor],
        teacher_targets: list[tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
        **_: float,
    ) -> dict[str, float | int]:
        del segments, teacher_targets, device
        values = [float(layer.weight.item()) for layer in _decoder_layers(model)]
        active = [index for index, value in enumerate(values) if value > 0.5]
        if not active:
            return {"mean_nll": 2.0, "mean_margin_violation": 0.5, "confident_flips": 10}
        index = active[0]
        risks = {
            0: {"mean_nll": 1.9, "mean_margin_violation": 0.49, "confident_flips": 9},
            1: {"mean_nll": 1.8, "mean_margin_violation": 0.51, "confident_flips": 9},
            2: {"mean_nll": 2.1, "mean_margin_violation": 0.48, "confident_flips": 8},
        }
        return risks[index]

    monkeypatch.setattr(screening, "mean_nll_teacher_risk", fake_risk)
    anchor = ThreeBlockModel((0.0, 0.0, 0.0))
    candidate = ThreeBlockModel((1.0, 1.0, 1.0))
    summary = screening.screen_blocks_pareto(
        anchor,
        candidate,
        [],
        [],
        device=torch.device("cpu"),
        min_nll_improvement=1e-5,
        max_margin_violation_regression=0.0,
        max_confident_flip_increase=0,
        temperature=0.65,
        margin_cap=4.0,
        fragile_threshold=1.0,
    )

    assert summary["screened_blocks"] == [0]
    assert [float(layer.weight.item()) for layer in _decoder_layers(anchor)] == [0.0, 0.0, 0.0]
