from __future__ import annotations

import math

from research_propagation.evaluate_tfqc_quarot_ppl_gate0a2 import evaluate_pair_results


def _result(perplexity: float, *, dataset: str = "wikitext-2-raw-v1:validation") -> dict:
    return {
        "model": "model",
        "dataset": dataset,
        "seqlen": 2048,
        "segments": 8,
        "tokens": 8 * 2047,
        "mean_nll": math.log(perplexity),
        "perplexity": perplexity,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": "0",
        "segment_results": [
            {
                "segment": index,
                "tokens": 2047,
                "nll_sum": math.log(perplexity) * 2047,
                "input_sha256": f"{index:064x}",
            }
            for index in range(8)
        ],
    }


def test_gate_passes_for_paired_screen_within_ppl_budget() -> None:
    result = evaluate_pair_results(_result(10.0), _result(10.09))

    assert result["passed"]
    assert result["checks"]["same_token_windows"]
    assert result["metrics"]["relative_ppl_change_percent"] < 1.0


def test_gate_fails_if_token_windows_differ() -> None:
    candidate = _result(10.0)
    candidate["segment_results"][3]["input_sha256"] = "f" * 64

    result = evaluate_pair_results(_result(10.0), candidate)

    assert not result["passed"]
    assert not result["checks"]["same_token_windows"]


def test_gate_fails_if_quality_exceeds_registered_limit() -> None:
    result = evaluate_pair_results(_result(10.0), _result(10.11))

    assert not result["passed"]
    assert not result["checks"]["ppl_increase_within_limit"]


def test_gate_fails_on_wrong_split() -> None:
    result = evaluate_pair_results(
        _result(10.0),
        _result(10.0, dataset="wikitext-2-raw-v1:test"),
    )

    assert not result["passed"]
    assert not result["candidate_checks"]["dataset"]
