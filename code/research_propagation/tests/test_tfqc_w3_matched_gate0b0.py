from __future__ import annotations

import math

from research_propagation.evaluate_tfqc_w3_matched_gate0b0 import evaluate_matched_pair


def _ppl_result(perplexity: float) -> dict:
    return {
        "dataset": "wikitext-2-raw-v1:validation",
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


def _audit(bpw: float) -> dict:
    return {
        "assumptions": {
            "weight_bits": 3,
            "group_size": 128,
            "scale_bits_per_group": 16,
            "zero_bits_per_group": 0,
            "unquantized_parameter_bits": 16,
        },
        "packed_checkpoint": {"effective_average_bits": bpw},
    }


def _config() -> dict:
    return {"bits": 3, "group_size": 128, "sym": True}


def _evaluate(
    anchor_ppl: dict,
    candidate_ppl: dict,
    anchor_bpw: float = 4.3918,
    candidate_bpw: float = 4.40,
    candidate_config: dict | None = None,
) -> dict:
    return evaluate_matched_pair(
        anchor_ppl,
        candidate_ppl,
        _audit(anchor_bpw),
        _audit(candidate_bpw),
        _config(),
        candidate_config or _config(),
    )


def test_gate_passes_with_matched_w3_and_quality() -> None:
    result = _evaluate(_ppl_result(10.0), _ppl_result(10.09))

    assert result["passed"]
    assert result["checks"]["same_validation_token_windows"]
    assert result["metrics"]["absolute_effective_bpw_gap"] < 0.05


def test_gate_fails_when_effective_bpw_is_not_matched() -> None:
    result = _evaluate(_ppl_result(10.0), _ppl_result(10.0), candidate_bpw=4.50)

    assert not result["passed"]
    assert not result["checks"]["effective_bpw_within_limit"]


def test_gate_fails_when_candidate_quality_exceeds_guardrail() -> None:
    result = _evaluate(_ppl_result(10.0), _ppl_result(10.11))

    assert not result["passed"]
    assert not result["checks"]["candidate_ppl_within_limit"]


def test_gate_fails_when_token_windows_differ() -> None:
    candidate = _ppl_result(10.0)
    candidate["segment_results"][0]["input_sha256"] = "f" * 64

    result = _evaluate(_ppl_result(10.0), candidate)

    assert not result["passed"]
    assert not result["checks"]["same_validation_token_windows"]


def test_gate_fails_if_candidate_is_not_symmetric_w3g128() -> None:
    result = _evaluate(
        _ppl_result(10.0),
        _ppl_result(10.0),
        candidate_config={"bits": 4, "group_size": 128, "sym": True},
    )

    assert not result["passed"]
    assert not result["checks"]["candidate_quantization_metadata"]
