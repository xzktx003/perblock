from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.probe_source_repair_counterfactual import (  # noqa: E402
    RESULTS_ROOT,
    aggregate_repair_gains,
    build_audit,
    ensure_results_output_path,
    validate_repair_audit,
)
from research_propagation.probe_tcap_suffix_counterfactual import _parse_block_indices  # noqa: E402


def _row(gain: float, *, anchor: float = 10.0) -> dict[str, float]:
    return {
        "anchor_nll": anchor,
        "counterfactual_nll": anchor - gain,
        "nll_gain": gain,
    }


def test_repair_gain_ranking_uses_exact_mean_gain_and_block_tie_break() -> None:
    summary, selected = aggregate_repair_gains(
        {
            3: [_row(0.5), _row(0.5)],
            1: [_row(0.5), _row(0.5)],
            2: [_row(0.7), _row(0.1)],
            4: [_row(-0.2), _row(-0.2)],
        },
        selected_count=3,
    )

    scores = {row["block"]: row["ranking_score"] for row in summary}
    assert scores[1] == pytest.approx(0.5)
    assert scores[2] == pytest.approx(0.4)
    assert selected == [1, 3, 2]


def test_repair_gain_ranking_keeps_top_k_even_when_negative() -> None:
    _, selected = aggregate_repair_gains(
        {
            0: [_row(-0.3)],
            1: [_row(-0.1)],
            2: [_row(-0.2)],
        },
        selected_count=2,
    )

    assert selected == [1, 2]


def test_block_subset_parser_is_reused_for_sorted_unique_subsets() -> None:
    assert _parse_block_indices(None, 5) == [0, 1, 2, 3, 4]
    assert _parse_block_indices("1,3", 5) == [1, 3]
    with pytest.raises(ValueError, match="ascending"):
        _parse_block_indices("3,1", 5)
    with pytest.raises(ValueError, match="outside"):
        _parse_block_indices("5", 5)


def test_audit_serializes_candidate_free_fp_repair_contract() -> None:
    audit = build_audit(block_count=4, segments=2)
    payload = {
        "validation_or_test_input": None,
        "audit": audit,
    }

    validate_repair_audit(payload)
    assert audit["task_dataset"] == "wikitext"
    assert audit["task_split"] == "train"
    assert audit["quantizer_update"] is False
    assert audit["candidate_checkpoint_written"] is False
    assert audit["candidate_tensor_packing"] is False
    assert audit["empirical_fp_repair_proxy"] is True
    assert audit["mathematical_upper_bound"] is False
    assert audit["reachable_w3_benefit_guarantee"] is False
    assert audit["anchor_suffix_replays"] == 8


def test_audit_validation_rejects_validation_quantizer_checkpoint_and_bound_claims() -> None:
    valid_payload = {
        "validation_or_test_input": None,
        "audit": build_audit(block_count=1, segments=1),
    }

    for key in (
        "validation_or_test_used",
        "quantizer_update",
        "candidate_checkpoint_written",
        "model_checkpoint_written",
        "candidate_tensor_packing",
        "packed_candidate_tensors_written",
        "mathematical_upper_bound",
        "reachable_w3_benefit_guarantee",
    ):
        invalid = {
            "validation_or_test_input": None,
            "audit": dict(valid_payload["audit"], **{key: True}),
        }
        with pytest.raises(ValueError, match=key):
            validate_repair_audit(invalid)

    invalid_input = dict(valid_payload, validation_or_test_input="wikitext-test")
    with pytest.raises(ValueError, match="validation/test"):
        validate_repair_audit(invalid_input)


def test_output_path_must_be_under_results_and_refuse_overwrite(tmp_path: Path) -> None:
    valid = RESULTS_ROOT / f"unit_probe_source_repair_counterfactual_{tmp_path.name}.json"
    assert ensure_results_output_path(valid) == valid.resolve()

    outside = tmp_path / "result.json"
    with pytest.raises(ValueError, match="--output must be under"):
        ensure_results_output_path(outside)

    under_results_existing = RESULTS_ROOT / f"unit_existing_probe_source_repair_{tmp_path.name}.json"
    under_results_existing.parent.mkdir(parents=True, exist_ok=True)
    assert not under_results_existing.exists()
    under_results_existing.write_text("{}", encoding="utf-8")
    try:
        with pytest.raises(FileExistsError):
            ensure_results_output_path(under_results_existing)
    finally:
        under_results_existing.unlink()
