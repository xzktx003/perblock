#!/usr/bin/env python3
"""Tests for guarded resumption of cached Qwen3.5 EvalScope suites."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from resume_evalscope_qwen35_cached_suite import (  # noqa: E402
    EXPECTED_DATASETS,
    EXPECTED_MODELS,
    validate_partial_cache,
)


def test_resume_scope_excludes_mathqa_and_only_targets_incomplete_w3g128_methods() -> None:
    assert "math_qa" not in EXPECTED_DATASETS
    assert set(EXPECTED_MODELS) == {"qwen35_autoround_retry1", "qwen35_qdq_retry1"}


def test_partial_cache_accepts_unicode_separators_within_valid_jsonl_records(tmp_path: Path) -> None:
    cache = tmp_path / "partial.jsonl"
    cache.write_text(
        '{"index":0,"model":"checkpoint","prediction":"before\u2028after"}\n',
        encoding="utf-8",
    )

    assert validate_partial_cache(cache, 4, "checkpoint")["rows"] == 1


def test_partial_cache_rejects_duplicate_indexes(tmp_path: Path) -> None:
    cache = tmp_path / "partial.jsonl"
    cache.write_text('{"index":0}\n{"index":0}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="duplicate"):
        validate_partial_cache(cache, 4)


def test_partial_cache_rejects_out_of_range_indexes(tmp_path: Path) -> None:
    cache = tmp_path / "partial.jsonl"
    cache.write_text('{"index":4}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="indexes"):
        validate_partial_cache(cache, 4)
