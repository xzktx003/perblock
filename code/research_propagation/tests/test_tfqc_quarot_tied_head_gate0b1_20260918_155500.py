from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tfqc_quarot_tied_head_gate0b1_20260918_155500 import (  # noqa: E402
    EXPECTED_SEQLEN,
    EXPECTED_SEGMENTS,
    EXPECTED_TOKENS,
    evaluate_pair_results,
    tie_output_to_input_embedding,
)


class FakeWeight:
    def __init__(self, shape: tuple[int, ...], dtype: str = "bfloat16") -> None:
        self.shape = shape
        self.dtype = dtype


class FakeModule:
    def __init__(self, weight: FakeWeight) -> None:
        self.weight = weight


class FakeModel:
    def __init__(self) -> None:
        self.input_embedding = FakeModule(FakeWeight((16, 8)))
        self.output_head = FakeModule(FakeWeight((16, 8)))
        self.config = type("Config", (), {"tie_word_embeddings": False})()

    def get_input_embeddings(self) -> FakeModule:
        return self.input_embedding

    def get_output_embeddings(self) -> FakeModule:
        return self.output_head


def _ppl_result(perplexity: float, physical_gpu: str) -> dict[str, object]:
    mean_nll = math.log(perplexity)
    return {
        "dataset": "wikitext-2-raw-v1:validation",
        "seqlen": EXPECTED_SEQLEN,
        "segments": EXPECTED_SEGMENTS,
        "tokens": EXPECTED_TOKENS,
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": physical_gpu,
        "segment_results": [
            {
                "segment": index,
                "tokens": EXPECTED_SEQLEN - 1,
                "nll_sum": mean_nll * (EXPECTED_SEQLEN - 1),
                "input_sha256": f"{index:064x}",
            }
            for index in range(EXPECTED_SEGMENTS)
        ],
    }


def _tied_result(perplexity: float) -> dict[str, object]:
    result = _ppl_result(perplexity, "1")
    result["tie_metadata"] = {
        "head_was_distinct_from_embedding": True,
        "head_is_embedding_parameter": True,
        "head_shares_embedding_storage": True,
        "config_tie_word_embeddings_before": False,
        "config_tie_word_embeddings_after": True,
    }
    return result


def test_tie_output_head_aliases_input_embedding() -> None:
    model = FakeModel()
    metadata = tie_output_to_input_embedding(model)

    assert metadata["head_was_distinct_from_embedding"] is True
    assert metadata["head_is_embedding_parameter"] is True
    assert metadata["head_shares_embedding_storage"] is True
    assert model.output_head.weight is model.input_embedding.weight
    assert model.config.tie_word_embeddings is True


def test_tie_rejects_incompatible_embedding_shapes() -> None:
    model = FakeModel()
    model.output_head.weight = FakeWeight((8, 16))

    with pytest.raises(ValueError, match="same shape"):
        tie_output_to_input_embedding(model)


def test_gate_passes_when_tied_ppl_is_within_one_percent_of_both_controls() -> None:
    result = evaluate_pair_results(
        _ppl_result(7.8055, "0"),
        _ppl_result(7.8255, "0"),
        _tied_result(7.84),
    )

    assert result["passed"] is True
    assert result["checks"]["same_token_windows"] is True
    assert result["checks"]["head_embedding_alias_verified"] is True


def test_gate_fails_when_tied_ppl_exceeds_either_quality_threshold() -> None:
    result = evaluate_pair_results(
        _ppl_result(7.8055, "0"),
        _ppl_result(7.8255, "0"),
        _tied_result(7.91),
    )

    assert result["passed"] is False
    assert result["checks"]["within_limit_vs_original"] is False
    assert result["checks"]["within_limit_vs_untied_quarot"] is False


def test_gate_fails_on_token_window_mismatch_or_unverified_tie() -> None:
    reference = _ppl_result(7.8055, "0")
    untied = _ppl_result(7.8255, "0")
    tied = _tied_result(7.84)
    tied["segment_results"][3]["input_sha256"] = "f" * 64  # type: ignore[index]
    tied["tie_metadata"]["head_shares_embedding_storage"] = False  # type: ignore[index]

    result = evaluate_pair_results(reference, untied, tied)

    assert result["passed"] is False
    assert result["checks"]["same_token_windows"] is False
    assert result["checks"]["head_embedding_alias_verified"] is False
