from __future__ import annotations

import sys

import pytest

from research_propagation.evaluate_ppl import parse_args


def test_validation_split_is_explicitly_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ppl.py",
            "--model",
            "checkpoint",
            "--output",
            "result.json",
            "--split",
            "validation",
        ],
    )

    args = parse_args()

    assert args.split == "validation"
    assert args.dataset == "wikitext2"


def test_unknown_split_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ppl.py",
            "--model",
            "checkpoint",
            "--output",
            "result.json",
            "--split",
            "train",
        ],
    )

    with pytest.raises(SystemExit):
        parse_args()


def test_c4_arrow_and_budget_are_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ppl.py",
            "--model",
            "checkpoint",
            "--output",
            "result.json",
            "--dataset",
            "c4",
            "--split",
            "validation",
            "--c4-arrow",
            "c4-validation.arrow",
            "--max-samples",
            "32",
        ],
    )

    args = parse_args()

    assert args.dataset == "c4"
    assert args.c4_arrow.name == "c4-validation.arrow"
    assert args.max_samples == 32
