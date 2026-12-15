from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_tfqc_global_perm_qwen3_8b_gate0c2_20260918_184451 import (  # noqa: E402
    evaluate_bf16_screen,
)


def _ppl(value: float, *, changed_hash: bool = False) -> dict[str, object]:
    return {
        "dataset": "wikitext-2-raw-v1:validation",
        "seqlen": 2048,
        "segments": 8,
        "tokens": 16376,
        "perplexity": value,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": "1",
        "segment_results": [
            {
                "segment": index,
                "tokens": 2047,
                "input_sha256": ("f" * 64 if changed_hash and index == 0 else f"{index:064x}"),
            }
            for index in range(8)
        ],
    }


def test_bf16_screen_passes_for_aligned_near_equal_perplexities() -> None:
    result = evaluate_bf16_screen(
        _ppl(7.8),
        _ppl(7.805),
        {"max_absolute_error": 0.5, "mean_absolute_error": 0.05},
    )

    assert result["passed"] is True
    assert result["checks"]["same_validation_tokens"] is True


def test_bf16_screen_fails_for_ppl_regression_or_prompt_error() -> None:
    result = evaluate_bf16_screen(
        _ppl(7.8),
        _ppl(7.82),
        {"max_absolute_error": 1.2, "mean_absolute_error": 0.11},
    )

    assert result["passed"] is False
    assert result["checks"]["candidate_bf16_ppl_within_limit"] is False
    assert result["checks"]["prompt_logit_max_error_within_limit"] is False
    assert result["checks"]["prompt_logit_mean_error_within_limit"] is False


def test_bf16_screen_fails_for_different_token_hashes() -> None:
    result = evaluate_bf16_screen(
        _ppl(7.8),
        _ppl(7.8, changed_hash=True),
        {"max_absolute_error": 0.5, "mean_absolute_error": 0.05},
    )

    assert result["passed"] is False
    assert result["checks"]["same_validation_tokens"] is False


def test_bf16_screen_accepts_the_selected_alternate_physical_gpu() -> None:
    baseline = _ppl(7.8)
    candidate = _ppl(7.805)
    baseline["physical_gpu"] = "0"
    candidate["physical_gpu"] = "0"

    result = evaluate_bf16_screen(
        baseline,
        candidate,
        {"max_absolute_error": 0.5, "mean_absolute_error": 0.05},
        expected_physical_gpu="0",
    )

    assert result["passed"] is True
    assert result["thresholds"]["expected_physical_gpu"] == "0"
