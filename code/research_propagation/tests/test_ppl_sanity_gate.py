from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_propagation.ppl_sanity_gate import build_gate


def _write_ppl(path: Path, perplexity: float, *, dataset: str = "wikitext:test") -> None:
    path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "seqlen": 2048,
                "segments": 8,
                "perplexity": perplexity,
            }
        ),
        encoding="utf-8",
    )


def test_rejects_catastrophic_candidate_before_expensive_evaluation(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.json"
    _write_ppl(candidate, 6201.4)

    gate = build_gate(candidate, max_ppl=100.0)

    assert gate["passed"] is False
    assert gate["decision"] == "stop_before_expensive_evaluation"


def test_optional_reference_gate_records_relative_regression(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.json"
    reference = tmp_path / "reference.json"
    _write_ppl(candidate, 7.5)
    _write_ppl(reference, 7.6)

    gate = build_gate(
        candidate,
        max_ppl=100.0,
        reference_path=reference,
        max_relative_regression=0.0,
    )

    assert gate["passed"] is True
    assert gate["checks"] == {
        "absolute_ppl": True,
        "relative_to_reference": True,
    }


def test_rejects_non_2048_artifact(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps({"dataset": "wikitext:test", "seqlen": 1024, "segments": 8, "perplexity": 8.0}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="seqlen=2048"):
        build_gate(candidate, max_ppl=100.0)
