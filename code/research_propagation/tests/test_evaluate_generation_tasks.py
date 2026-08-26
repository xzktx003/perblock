from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from research_propagation.evaluate_generation_tasks import (
    _load_or_initialize,
    _select_primary_metric,
)


def _args(**overrides):
    payload = {
        "model": "checkpoint",
        "model_key": "model",
        "loader": "transformers",
        "gptq_backend": "torch",
        "dtype": "bfloat16",
        "batch_size": 4,
        "apply_chat_template": False,
        "limit": None,
    }
    payload.update(overrides)
    return SimpleNamespace(**payload)


def test_gsm8k_prefers_flexible_extract_metric() -> None:
    metrics = {
        "exact_match,strict-match": 0.4,
        "exact_match,flexible-extract": 0.5,
    }
    assert _select_primary_metric("gsm8k_cot", metrics) == (
        "exact_match,flexible-extract"
    )


def test_resume_rejects_protocol_change(tmp_path) -> None:
    output = tmp_path / "result.json"
    payload = _load_or_initialize(_args(), output)
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="resume metadata mismatch for limit"):
        _load_or_initialize(_args(limit=10.0), output)


def test_new_payload_records_no_limit_as_full_benchmark(tmp_path) -> None:
    payload = _load_or_initialize(_args(), tmp_path / "missing.json")
    assert payload["limit"] is None
    assert payload["tasks"] == ["gsm8k_cot"]
