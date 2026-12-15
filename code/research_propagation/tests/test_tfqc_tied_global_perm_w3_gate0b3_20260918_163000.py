from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tfqc_tied_global_perm_w3_gate0b3_20260918_163000 import (  # noqa: E402
    EXPECTED_SEQLEN,
    EXPECTED_SEGMENTS,
    EXPECTED_TOKENS,
    evaluate_w3_pair,
)


def _ppl(ppl: float) -> dict[str, object]:
    mean_nll = math.log(ppl)
    return {
        "dataset": "wikitext-2-raw-v1:validation",
        "seqlen": EXPECTED_SEQLEN,
        "segments": EXPECTED_SEGMENTS,
        "tokens": EXPECTED_TOKENS,
        "mean_nll": mean_nll,
        "perplexity": ppl,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": "1",
        "segment_results": [
            {
                "segment": i,
                "tokens": EXPECTED_SEQLEN - 1,
                "nll_sum": mean_nll * (EXPECTED_SEQLEN - 1),
                "input_sha256": f"{i:064x}",
            }
            for i in range(EXPECTED_SEGMENTS)
        ],
    }


def _audit(bpw: float) -> dict[str, object]:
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


def _config() -> dict[str, object]:
    return {"bits": 3, "group_size": 128, "sym": True}


def _export_manifest() -> dict[str, object]:
    return {
        "auto_round_commit": "09a92c5e6476730163182744aff3da129b9e2773",
        "roundtrip_config_tied": True,
        "roundtrip_same_parameter": True,
        "roundtrip_same_storage": True,
        "serialized_embedding_head_tensor_key_count": 1,
    }


def _evaluate(candidate_ppl: float = 9.25) -> dict[str, object]:
    return evaluate_w3_pair(
        _ppl(9.31),
        _ppl(candidate_ppl),
        _ppl(9.30),
        _audit(4.3918),
        _audit(4.3920),
        _audit(4.3917),
        _config(),
        _config(),
        _config(),
        _export_manifest(),
        {"passed": True},
    )


def test_gate_passes_only_for_matched_bits_and_improving_candidate() -> None:
    result = _evaluate(candidate_ppl=9.25)

    assert result["passed"] is True
    assert result["checks"]["paired_effective_bpw_within_limit"] is True
    assert result["checks"]["candidate_improves_paired_w3_control"] is True


def test_gate_fails_if_candidate_does_not_improve_paired_control() -> None:
    result = _evaluate(candidate_ppl=9.31)

    assert result["passed"] is False
    assert result["checks"]["candidate_improves_paired_w3_control"] is False


def test_gate_fails_for_unmatched_packed_bitwidth() -> None:
    base = _evaluate()
    assert base["passed"] is True

    result = evaluate_w3_pair(
        _ppl(9.31),
        _ppl(9.25),
        _ppl(9.30),
        _audit(4.3918),
        _audit(4.50),
        _audit(4.3917),
        _config(),
        _config(),
        _config(),
        _export_manifest(),
        {"passed": True},
    )

    assert result["passed"] is False
    assert result["checks"]["paired_effective_bpw_within_limit"] is False


def test_gate_fails_when_export_breaks_tie_or_token_hashes_differ() -> None:
    export = _export_manifest()
    export["roundtrip_same_storage"] = False
    candidate = _ppl(9.25)
    candidate["segment_results"][0]["input_sha256"] = "f" * 64  # type: ignore[index]

    result = evaluate_w3_pair(
        _ppl(9.31),
        candidate,
        _ppl(9.30),
        _audit(4.3918),
        _audit(4.3920),
        _audit(4.3917),
        _config(),
        _config(),
        _config(),
        export,
        {"passed": True},
    )

    assert result["passed"] is False
    assert result["checks"]["export_roundtrip_preserves_tied_storage"] is False
    assert result["checks"]["same_validation_token_windows"] is False
