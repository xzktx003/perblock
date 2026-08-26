from __future__ import annotations

import pytest
import torch

from research_propagation.evaluate_six_tasks import (
    TASKS,
    _jsonable,
    _select_primary_metric,
)


def test_required_task_protocol_is_exact() -> None:
    assert TASKS == (
        "arc_challenge",
        "arc_easy",
        "hellaswag",
        "lambada_openai",
        "piqa",
        "winogrande",
    )


def test_primary_metric_prefers_normalized_arc_accuracy() -> None:
    metrics = {"acc,none": 0.4, "acc_norm,none": 0.5}
    assert _select_primary_metric("arc_challenge", metrics) == "acc_norm,none"


def test_primary_metric_rejects_non_accuracy_outputs() -> None:
    with pytest.raises(RuntimeError, match="No required accuracy metric"):
        _select_primary_metric("piqa", {"perplexity,none": 12.0})


def test_jsonable_converts_scalar_tensors_recursively() -> None:
    assert _jsonable({"score": torch.tensor(0.5), "items": (torch.tensor(2),)}) == {
        "score": 0.5,
        "items": [2],
    }
