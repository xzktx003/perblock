from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_propagation.safe_select_quantized_model import (
    Gates,
    build_decision,
    load_metrics,
)


def _checkpoint(
    root: Path,
    name: str,
    *,
    ppl: float,
    top1: float,
    fragile: float,
    flips: float,
    violation: float,
) -> Path:
    path = root / name
    path.mkdir()
    (path / "ppl_wikitext2_validation_2048.json").write_text(
        json.dumps(
            {
                "dataset": "wikitext-2-raw-v1:validation",
                "seqlen": 2048,
                "perplexity": ppl,
            }
        ),
        encoding="utf-8",
    )
    (path / "teacher_alignment_validation_16x2048.json").write_text(
        json.dumps(
            {
                "dataset": "wikitext-2-raw-v1:validation",
                "seqlen": 2048,
                "top1_agreement": top1,
                "fragile_top1_agreement": fragile,
                "confident_flip_rate": flips,
                "mean_margin_violation": violation,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_strict_gate_selects_candidate_only_when_every_metric_is_safe(tmp_path) -> None:
    anchor = _checkpoint(
        tmp_path,
        "anchor",
        ppl=10.0,
        top1=0.90,
        fragile=0.60,
        flips=0.02,
        violation=0.25,
    )
    candidate = _checkpoint(
        tmp_path,
        "candidate",
        ppl=9.8,
        top1=0.91,
        fragile=0.61,
        flips=0.019,
        violation=0.24,
    )
    decision = build_decision(anchor, [candidate], Gates())
    assert decision["selected"]["kind"] == "candidate"
    assert decision["selected"]["path"] == str(candidate.resolve())
    assert decision["protocol"]["test_metrics_used_for_selection"] is False


def test_any_failed_gate_forces_repository_fallback(tmp_path) -> None:
    anchor = _checkpoint(
        tmp_path,
        "anchor",
        ppl=10.0,
        top1=0.90,
        fragile=0.60,
        flips=0.02,
        violation=0.25,
    )
    candidate = _checkpoint(
        tmp_path,
        "candidate",
        ppl=9.5,
        top1=0.91,
        fragile=0.59,
        flips=0.019,
        violation=0.24,
    )
    decision = build_decision(anchor, [candidate], Gates())
    result = decision["candidates"][str(candidate.resolve())]
    assert result["failed_checks"] == ["fragile_top1_agreement"]
    assert decision["selected"]["kind"] == "repository_anchor"
    assert decision["selected"]["path"] == str(anchor.resolve())


def test_eligible_candidates_are_ranked_by_margin_fidelity(tmp_path) -> None:
    anchor = _checkpoint(
        tmp_path,
        "anchor",
        ppl=10.0,
        top1=0.90,
        fragile=0.60,
        flips=0.02,
        violation=0.25,
    )
    lower_ppl = _checkpoint(
        tmp_path,
        "lower_ppl",
        ppl=9.0,
        top1=0.91,
        fragile=0.61,
        flips=0.019,
        violation=0.24,
    )
    lower_violation = _checkpoint(
        tmp_path,
        "lower_violation",
        ppl=9.5,
        top1=0.91,
        fragile=0.61,
        flips=0.019,
        violation=0.23,
    )
    decision = build_decision(anchor, [lower_ppl, lower_violation], Gates())
    assert decision["selected"]["path"] == str(lower_violation.resolve())


def test_loader_rejects_test_split_to_prevent_selection_leakage(tmp_path) -> None:
    checkpoint = _checkpoint(
        tmp_path,
        "candidate",
        ppl=10.0,
        top1=0.90,
        fragile=0.60,
        flips=0.02,
        violation=0.25,
    )
    ppl_path = checkpoint / "ppl_wikitext2_validation_2048.json"
    payload = json.loads(ppl_path.read_text(encoding="utf-8"))
    payload["dataset"] = "wikitext-2-raw-v1:test"
    ppl_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="requires a validation PPL"):
        load_metrics(checkpoint)


def test_missing_artifact_is_a_hard_failure(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="missing required validation artifact"):
        load_metrics(tmp_path / "missing")


def test_external_repository_fallback_replaces_rejected_incumbent(tmp_path) -> None:
    incumbent = _checkpoint(
        tmp_path,
        "incumbent",
        ppl=10.0,
        top1=0.90,
        fragile=0.60,
        flips=0.02,
        violation=0.25,
    )
    candidate = _checkpoint(
        tmp_path,
        "candidate",
        ppl=10.1,
        top1=0.91,
        fragile=0.61,
        flips=0.019,
        violation=0.24,
    )
    repository_fallback = tmp_path / "repository_fallback"
    repository_fallback.mkdir()
    decision = build_decision(
        incumbent,
        [candidate],
        Gates(max_ppl_relative_regression=0.002),
        repository_fallback,
    )
    assert decision["selected"]["path"] == str(repository_fallback.resolve())
    assert decision["protocol"]["fallback_path"] == str(
        repository_fallback.resolve()
    )
