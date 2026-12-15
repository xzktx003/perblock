#!/usr/bin/env python3
"""Regression tests for guarded Qwen3.5 EvalScope cache publication."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_evalscope_qwen35_dataset_cache import EXPECTED_FILES, combine_rows, expected_files, read_jsonl
from run_evalscope_qwen35_dataset_merge_chain import child_pythonpath, repair_trailing_jsonl


def test_dataset_sample_counts_match_expected_evalscope_splits() -> None:
    assert expected_files("gpqa_diamond") == {"gpqa_diamond_default.jsonl": 198}
    assert expected_files("piqa") == {"piqa_default.jsonl": 1838}
    assert sum(expected_files("math_500").values()) == 500
    assert len(EXPECTED_FILES["math_500"]) == 5


def test_merge_requires_exact_full_sample_coverage() -> None:
    rows = [{"index": index} for index in range(198)]
    assert [row["index"] for row in combine_rows([], rows, 198)] == list(range(198))


def test_merge_rejects_incomplete_coverage() -> None:
    rows = [{"index": index} for index in range(197)]
    with pytest.raises(RuntimeError, match="incomplete"):
        combine_rows([], rows, 198)


def test_merge_rejects_overlapping_sample_ids() -> None:
    source = [{"index": index} for index in range(198)]
    with pytest.raises(RuntimeError, match="already cached"):
        combine_rows([{"index": 0}], source, 198)


def test_merge_rejects_duplicate_ids_in_source() -> None:
    source = [{"index": index} for index in range(198)]
    with pytest.raises(RuntimeError, match="Duplicate"):
        combine_rows([], source + [source[0]], 198)


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"])
def test_jsonl_parser_keeps_unicode_line_separators_inside_records(tmp_path: Path, separator: str) -> None:
    cache = tmp_path / "predictions.jsonl"
    cache.write_text('{"index":0,"prediction":"before' + separator + 'after"}\n', encoding="utf-8")

    assert read_jsonl(cache) == [{"index": 0, "prediction": f"before{separator}after"}]


def test_resume_repairs_only_an_incomplete_final_jsonl_record(tmp_path: Path) -> None:
    cache = tmp_path / "predictions.jsonl"
    cache.write_bytes(b'{"index":0,"prediction":"ok"}\n{"index":1,"prediction":')

    evidence = repair_trailing_jsonl(cache, range(3))

    assert evidence["repaired"] is True
    assert evidence["rows"] == 1
    assert Path(evidence["backup"]).read_bytes().endswith(b'{"index":1,"prediction":')
    assert cache.read_text(encoding="utf-8") == '{"index":0,"prediction":"ok"}\n'


def test_resume_does_not_repair_a_malformed_nonfinal_record(tmp_path: Path) -> None:
    cache = tmp_path / "predictions.jsonl"
    cache.write_bytes(b'{"index":0,}\n{"index":1}\n')

    with pytest.raises(RuntimeError, match="non-trailing"):
        repair_trailing_jsonl(cache, range(3))


def test_merge_chain_preserves_existing_pythonpath_entries(tmp_path: Path) -> None:
    assert child_pythonpath(tmp_path, "/existing/auto-round") == (
        f"{tmp_path / 'code'}{os.pathsep}/existing/auto-round"
    )
