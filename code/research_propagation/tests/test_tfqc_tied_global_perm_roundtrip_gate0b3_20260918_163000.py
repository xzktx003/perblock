from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tfqc_tied_global_perm_roundtrip_gate0b3_20260918_163000 import (  # noqa: E402
    EXPECTED_SEQLEN,
    EXPECTED_SEGMENTS,
    EXPECTED_TOKENS,
    evaluate_roundtrip,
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
                "segment": index,
                "tokens": EXPECTED_SEQLEN - 1,
                "nll_sum": mean_nll * (EXPECTED_SEQLEN - 1),
                "input_sha256": f"{index:064x}",
            }
            for index in range(EXPECTED_SEGMENTS)
        ],
    }


def _manifest() -> dict[str, object]:
    return {
        "permutation_order_sha256": (
            "17c61ec08454df5f059f471187fc66a0e72657b349501e0bddabed0b82d98e3f"
        ),
        "serialized_config_tie_word_embeddings": True,
        "serialized_embedding_head_tensor_key_count": 1,
        "roundtrip_config_tied": True,
        "roundtrip_same_parameter": True,
        "roundtrip_same_storage": True,
    }


def test_roundtrip_gate_passes_with_shared_storage_and_matched_ppl() -> None:
    result = evaluate_roundtrip(_ppl(7.805), _ppl(7.806), _manifest())

    assert result["passed"] is True
    assert result["checks"]["serialized_embedding_head_tie"] is True


def test_roundtrip_gate_fails_if_alias_or_quality_breaks() -> None:
    manifest = _manifest()
    manifest["roundtrip_same_storage"] = False

    result = evaluate_roundtrip(_ppl(7.805), _ppl(7.9), manifest)

    assert result["passed"] is False
    assert result["checks"]["serialized_embedding_head_tie"] is False
    assert result["checks"]["within_ppl_limit"] is False
